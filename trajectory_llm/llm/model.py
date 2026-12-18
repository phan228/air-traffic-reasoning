"""Frozen trajectory encoder + TrajProjector + LLM (Llama-3.1-8B-Instruct) with LoRA.

The encoder runs once before training (`encode_scenes`): it is frozen and in eval mode, so the
learnable token of every aircraft is fixed and can be cached. TrajLLM then projects those tokens
and writes them over the embeddings of the slot tokens, one per aircraft, before the LLM.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from encoder.model import TrajEncoder, TrajProjector


def load_encoder(path, device) -> tuple[TrajEncoder, np.ndarray]:
    """-> frozen encoder in eval mode, (2, 3) min-max range it was trained with."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    enc = TrajEncoder(**st["config"])
    enc.load_state_dict(st["model"])
    enc.eval().requires_grad_(False).to(device)
    return enc, np.array([st["norm"]["min"], st["norm"]["max"]], np.float32)


@torch.no_grad()
def encode_scenes(enc, norm, obs, rows: dict[str, tuple[int, int]], device) -> dict[str, torch.Tensor]:
    """obs: (M, 21, 3) traj_obs.npy in NM, NM, ft. rows: scene_id -> (row0, n_ac).
    -> scene_id -> (n_ac, D) learnable tokens on the CPU, in AC1..ACN order."""
    out = {}
    for sid, (r0, n) in rows.items():
        x = (np.asarray(obs[r0:r0 + n], np.float32) - norm[0]) / (norm[1] - norm[0])
        agent, _, _ = enc.encode(torch.from_numpy(x)[None].to(device))
        out[sid] = agent[0].float().cpu()
    return out


class TrajLLM(nn.Module):
    def __init__(self, llm, d_enc: int, traj_id: int):
        """llm: causal LM (PEFT-wrapped for LoRA). The projector's LayerNorm scale starts at the RMS of
        the word embedding elements, so slot embeddings start at the size of word embeddings."""
        super().__init__()
        self.llm, self.traj_id = llm, traj_id
        w = llm.get_input_embeddings().weight
        self.projector = TrajProjector(d_enc, w.shape[1], init_scale=w.float().pow(2).mean().sqrt().item())

    def embed(self, input_ids, agent):
        emb = self.llm.get_input_embeddings()(input_ids)
        slot = input_ids == self.traj_id
        assert slot.sum() == len(agent), f"{int(slot.sum())} slots for {len(agent)} aircraft"
        return emb.masked_scatter(slot[..., None], self.projector(agent).to(emb.dtype))   # row-major order

    def answer_logits(self, input_ids, attention_mask, agent, labels):
        """Logits only at the positions that predict an answer token -> (logits (K, vocab) float, targets (K,)).
        The LM head runs on the answer positions alone: with long prompts, full-sequence logits (T × 128k
        vocabulary) take more memory than the rest of the step."""
        base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        h = base.model(inputs_embeds=self.embed(input_ids, agent), attention_mask=attention_mask).last_hidden_state
        y = labels[:, 1:]
        keep = y != -100
        return base.lm_head(h[:, :-1][keep]).float(), y[keep]

    def forward(self, input_ids, attention_mask, agent, labels=None):
        """With labels: the mean cross-entropy over answer tokens (the same loss as the full-logits LM loss)."""
        if labels is None:
            return self.llm(inputs_embeds=self.embed(input_ids, agent), attention_mask=attention_mask)
        logits, y = self.answer_logits(input_ids, attention_mask, agent, labels)
        return SimpleNamespace(loss=nn.functional.cross_entropy(logits, y), logits=logits)

    @torch.no_grad()
    def generate(self, input_ids, agent, **kw):
        """One unpadded prompt (1, T). Returns only the new tokens."""
        return self.llm.generate(inputs_embeds=self.embed(input_ids, agent),
                                 attention_mask=torch.ones_like(input_ids), use_cache=True, **kw)
