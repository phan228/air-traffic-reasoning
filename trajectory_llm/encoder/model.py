"""MAIFormer trajectory encoder. 2 min observed → 2 min future trajectory + current-state classification (climb/descent, accel/decel).

Tokens (same layout as ~/multiairport-dit/dit_model.py)
  Per aircraft, each of the 3 variables (x, y, z), a 21-point series, becomes one token via Linear(21→D), followed by
  one learnable token. One aircraft is K = 4 tokens: [x_i, y_i, z_i, L_i].
  The learnable token is a single parameter shared by all aircraft. L_i differs per aircraft because
  MMA writes that aircraft's variable-token information into it.

Block (MMA → AA → FFN)
  MMA  attention only among the K tokens of each aircraft. Aircraft are folded into the batch axis: (B·N, K, D).
       Same computation as a block-diagonal mask on (B, N·K, D), but memory scales with N instead of N².
  AA   only among learnable tokens (B, N, D). Information between aircraft passes only through here.
  FFN  all tokens
Batches group scenes with the same number of aircraft (SameNSampler in encoder/data.py). No padding, so AA has no mask.
AC numbers are random per scene, so the aircraft axis gets no positional embedding.

All outputs are read from the single learnable token (after the final LayerNorm). Each head is a single linear layer.
Since this is for pretraining, the information needed for prediction should sit linearly in the token itself, not in head nonlinearity.
  pos    Linear(D → 3)     current (t0) x, y, z, absolute and normalized
  traj   Linear(D → 20·3)  movement of the 20 future points from that position
         The future is pos + traj, both read from the token. There is no skip from the observed points,
         so the token has to hold where the aircraft is (pos, trained against the last observed point)
         and how it moves (traj, trained against the true movement). A position error then shifts the
         whole path instead of each point on its own: a single head for the 20 absolute points made the
         paths zigzag (turn accuracy 41 % vs 69 % at the same step, 2026-11-02).
         Both heads output in units of `delta_rms` (per-variable RMS of the 2 min displacement in the
         training set), and their losses are measured in the same units, so they stay on the scale of
         the classification losses whatever the input normalization. train.py starts the pos bias at
         the mean position.
  vert   Linear(D → 3)     descending / level / climbing
         (level if the last-30 s mean climb rate |vr| < 200 fpm, climbing / descending if > 500)
  speed  Linear(D → 3)     decelerating / constant / accelerating
         (change in mean ground speed, last 30 s vs the 30 s before: constant if |Δ| < 3 kt, accelerating / decelerating if > 8 kt)
  Values between the two thresholds are undecided (label -100) and excluded from the loss. Same criteria as the QA
  answers (facts.current_states).
  aux    Linear(D → 4)     optional (n_aux = 4): time to the runway (arrivals), time to leave the 60 NM area
         (departures), and the smallest separation to another aircraft now and over the next 2 min, relative
         to the 3 NM / 1,000 ft standard (encoder/data.py AUX). Regressed in aux_transform units, masked where
         a target does not apply. Added because linear probes found these weak in the token (2026-11-03).
multiairport-dit reads its outputs from the variable tokens, so it needed FinalMMA to carry over the last AA information.
Here outputs are read directly from the learnable token, so it is not needed.

The same learnable tokens (B, N, D) go to the LLM through TrajProjector. One LLM token per aircraft.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAIEncoder(nn.Module):
    """Masked multivariate attention → agent attention (among learnable tokens) → FFN."""

    def __init__(self, d_model, head, d_ff, dropout):
        super().__init__()
        self.inverted_attention = nn.MultiheadAttention(d_model, head, dropout=dropout, batch_first=True)
        self.agent_attention = nn.MultiheadAttention(d_model, head, dropout=dropout, batch_first=True)
        self.ffn_in = nn.Linear(d_model, d_ff)
        self.ffn_out = nn.Linear(d_ff, d_model)
        self.layerNorm1 = nn.LayerNorm(d_model)
        self.layerNorm2 = nn.LayerNorm(d_model)
        self.layerNorm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

    def forward(self, x, need_weights=False):
        """x (B, N, K, D); the last entry on axis 2 is the learnable token. Scenes in a batch share the same N."""
        B, N, K, D = x.shape

        # Masked multivariate attention: fold aircraft into the batch so each sees only its own K tokens
        h = self.layerNorm1(x).reshape(B * N, K, D)
        h, feature_attn = self.inverted_attention(h, h, h, need_weights=need_weights)
        x = x + self.dropout(h.reshape(B, N, K, D))

        # Agent attention: among learnable tokens only
        lt = x[:, :, -1]
        h = self.layerNorm2(lt)
        h, agent_attn = self.agent_attention(h, h, h, need_weights=need_weights)
        x = torch.cat([x[:, :, :-1], (lt + self.dropout(h)).unsqueeze(2)], dim=2)

        # Feed forward, all tokens
        x = x + self.dropout(self.ffn_out(self.gelu(self.ffn_in(self.layerNorm3(x)))))
        if need_weights:
            feature_attn = feature_attn.reshape(B, N, K, K)
        return x, agent_attn, feature_attn


class TrajEncoder(nn.Module):
    def __init__(self, obs_len=21, fut_len=20, n_var=3, d_model=64, head=4, d_ff=256, num_layers=3,
                 dropout=0.1, n_vert=3, n_speed=3, n_aux=0):
        super().__init__()
        self.n_var, self.d_model, self.fut_len = n_var, d_model, fut_len
        self.embedding = nn.Linear(obs_len, d_model)
        self.var_embed = nn.Parameter(torch.randn(n_var, d_model) * 0.02)       # since x, y, z share the Linear
        self.agent_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)   # learnable token (shared)
        self.layers = nn.ModuleList([MAIEncoder(d_model, head, d_ff, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.pos_head = nn.Linear(d_model, n_var)
        self.traj_head = nn.Linear(d_model, fut_len * n_var)
        self.vert_head = nn.Linear(d_model, n_vert)
        self.speed_head = nn.Linear(d_model, n_speed)
        self.aux_head = nn.Linear(d_model, n_aux) if n_aux else None          # off in older checkpoints
        self.register_buffer("delta_rms", torch.ones(n_var))                  # set from the training data

    def encode(self, obs, need_weights=False):
        """obs (B, N, L, V) normalized coordinates → learnable tokens (B, N, D), all tokens (B, N, V+1, D),
        per-layer (agent_attn, feature_attn)."""
        B, N, L, V = obs.shape
        var = self.embedding(obs.transpose(2, 3)) + self.var_embed                 # (B, N, V, D)
        x = torch.cat([var, self.agent_token.expand(B, N, 1, self.d_model)], dim=2)
        attns = []
        for layer in self.layers:
            x, a, f = layer(x, need_weights)
            attns.append((a, f))
        x = self.final_norm(x)
        return x[:, :, -1], x, attns

    def forward(self, obs, need_weights=False):
        B, N, L, V = obs.shape
        agent, tokens, attns = self.encode(obs, need_weights)
        pos = self.pos_head(agent) * self.delta_rms                                   # (B, N, V)
        delta = self.traj_head(agent).reshape(B, N, self.fut_len, V) * self.delta_rms
        out = {"fut": pos[:, :, None] + delta, "pos": pos, "delta": delta, "delta_rms": self.delta_rms,
               "vert_logits": self.vert_head(agent), "speed_logits": self.speed_head(agent),
               "agent": agent, "tokens": tokens, "attn": attns}
        if self.aux_head is not None:
            out["aux"] = self.aux_head(agent)                                         # (B, N, n_aux)
        return out


class TrajProjector(nn.Module):
    """Encoder learnable tokens (B, N, D) → LLM tokens (B, N, d_llm). One token per aircraft.

    Linear → LayerNorm. The LayerNorm scale matches the size of the LLM word embeddings
    (the Movie Gen approach: a text encoder is matched to the same dimension and scale by linear projection + LayerNorm).
    """

    def __init__(self, d_in=64, d_llm=4096, init_scale=None):
        super().__init__()
        self.proj = nn.Linear(d_in, d_llm)
        self.norm = nn.LayerNorm(d_llm)
        if init_scale is not None:          # e.g. the RMS of the LLM word-embedding elements. Matches the scale early in training
            nn.init.constant_(self.norm.weight, init_scale)

    def forward(self, agent):
        return self.norm(self.proj(agent))


def _ce(logits, target):
    """0 if the batch has only undecided labels (-100) (avoids NaN)."""
    t = target.reshape(-1)
    if not (t >= 0).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t, ignore_index=-100)


def compute_loss(out, batch, w_traj=1.0, w_vert=0.1, w_speed=0.1, w_pos=1.0, w_aux=0.0):
    """Future trajectory only on valid steps (steps after landing/leaving are removed by fut_mask). Classification uses CE.
    traj: predicted movement vs the true movement from the last observed point. pos: predicted vs the
    last observed point. Errors are in units of delta_rms (see TrajEncoder).
    aux: squared error per target where it applies (aux_mask), averaged over the targets (each target
    counts the same, however many aircraft it applies to)."""
    m = batch["fut_mask"]
    cur = batch["obs"][:, :, -1]                                                     # (B, N, V)
    err = ((out["delta"] - (batch["fut"] - cur[:, :, None])) / out["delta_rms"]).pow(2).sum(-1)   # (B, N, 20)
    l_traj = (err * m).sum() / m.sum().clamp(min=1)
    l_pos = ((out["pos"] - cur) / out["delta_rms"]).pow(2).sum(-1).mean()
    l_vert, l_speed = _ce(out["vert_logits"], batch["vert"]), _ce(out["speed_logits"], batch["speed"])
    total = w_traj * l_traj + w_pos * l_pos + w_vert * l_vert + w_speed * l_speed
    parts = {"traj": l_traj.item(), "pos": l_pos.item(), "vert": l_vert.item(), "speed": l_speed.item()}
    if w_aux and "aux" in out and "aux" in batch:
        am = batch["aux_mask"].float()                                               # (B, N, n_aux)
        se = (out["aux"] - batch["aux"]).pow(2) * am
        l_aux = (se.sum((0, 1)) / am.sum((0, 1)).clamp(min=1)).mean()
        total = total + w_aux * l_aux
        parts["aux"] = l_aux.item()
    return total, parts
