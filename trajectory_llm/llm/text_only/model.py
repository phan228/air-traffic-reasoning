"""Llama-3.1-8B-Instruct + LoRA on the scene text alone: the ablation of the trajectory encoder.

The prompts are the ones of llm.data.load_teacher (same system message, scene text and geometry
block) without the slot token after each aircraft tag. So the model gets exactly the text that the
encoder runs get next to their slots, and nothing else.

TextLLM keeps TrajLLM's interface (every method takes `agent`), so llm.data's TeacherQA and collate
and llm.train's evaluate and samples are used unchanged. Here `agent` is always an empty (0, 1)
tensor. This package imports llm/ and changes nothing in it.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from llm.data import load_teacher
from llm.model import TrajLLM


def load_text_teacher(teacher, dataset, slot, val_days=(), test_days=(), exclude_ids=(), geometry=False,
                      text="summary"):
    """llm.data.load_teacher with the slots taken out of the prompts.
    -> (QA dataset, train records, val records)."""
    if text not in ("raw", "summary"):
        raise ValueError(f"text-only prompts need the raw or summary text, not {text!r}")
    qa, train, val = load_teacher(teacher, dataset, slot, val_days, test_days, exclude_ids,
                                  geometry=geometry, text=text)
    cut = f"{slot} " if text == "summary" else f": {slot}"     # where prompts.scene_text puts the slot
    for r in train + val:
        r["user"] = r["user"].replace(cut, "")
        assert slot not in r["user"], r["id"]
    return qa, train, val


def no_agent(scene_ids) -> dict[str, torch.Tensor]:
    """The `agent` input of TeacherQA, collate and samples for prompts without slots."""
    return {sid: torch.zeros(0, 1) for sid in scene_ids}


class TextLLM(TrajLLM):
    """TrajLLM without the projector: the LLM gets the token embeddings only. answer_logits, forward and
    generate are TrajLLM's; embed checks that there is no slot and no encoder token."""

    def __init__(self, llm, traj_id: int):
        nn.Module.__init__(self)                       # not TrajLLM.__init__, which builds the projector
        self.llm, self.traj_id = llm, traj_id

    def embed(self, input_ids, agent):
        assert len(agent) == 0 and not (input_ids == self.traj_id).any(), "text-only prompts have no slots"
        return self.llm.get_input_embeddings()(input_ids)
