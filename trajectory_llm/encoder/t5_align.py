"""Align the trajectory encoder with language: a frozen flan-T5 must describe aircraft from their encoder tokens
alone (captioning, as LLaVA's stage 1 but with the encoder trained, not the LM), while the encoder keeps its
pretraining objectives.

  python -m encoder.t5_align --dataset data/datasets/enc_full_train_clean \
      --summaries data/datasets/enc_full_summaries/summaries.jsonl --scene-stride 6 --out checkpoints/enc_t5align_full
  python -m encoder.t5_align ... --freeze-encoder --out ...      # control: projector only, encoder frozen

Pipeline: scene trajectories (all aircraft together, normalized as llm/model.py does) -> TrajEncoder -> each
aircraft's learnable token (D) -> MLP projector (D -> d_t5 -> d_t5, GELU) -> soft tokens -> T5 encoder ->
T5 decoder writes the target. No text in the T5 input: everything comes from the tokens.

Targets (built from the data, no GPT):
  single (1 token)  the aircraft's summary line (qa.summarize_ac: now altitude, speed, track, vertical rate;
                    the last 2 minutes; position), plus " Lands in about M min SS s." for arrivals with a
                    landing label (labels.parquet land_in_s).
  pair (2 tokens)   relation of two aircraft of the scene, from the trajectories (pair_text): "4.2 NM apart at
                    3 o'clock, the second 1,200 ft above; closing; closest in the next 2 min: 2.1 NM in 1 min 12 s,
                    the second 800 ft above; loss of separation." Old short form:
                    1,200 ft above; closing; closest in the next 2 min: 2.1 NM." (distance and altitude
                    difference now, distance trend over the last 30 s, smallest distance over the true next
                    2 min where both are tracked). Pairs: mostly an aircraft and its nearest neighbor, some
                    random; --pair-share of all caption examples.
So the alignment covers relations between aircraft, not only single-aircraft states.

Pretraining objectives (--objectives weight, unless --freeze-encoder): the encoder's own loss on the same
scenes (encoder/model.py compute_loss with enc_aux's weights: future trajectory, current position,
vertical / speed state, auxiliary targets), so the encoder moves toward language without losing what it
already predicts.

Data: scenes of --dataset (with --summaries: the encoder pretraining days, summary lines from
encoder/build_summaries.py). The team QA val days (2026-08-12, 2026-08-25) and test days (2026-08-06,
2026-08-20) are never used, not even for model selection: --holdout of the remaining scenes (by scene, fixed
seed) select the best checkpoint. Trained: encoder (--enc-lr) and projector (--proj-lr); T5 stays frozen.

Saves <out>/best.pt in the encoder checkpoint format (model, config, norm: usable as llm.train --encoder),
<out>/t5_projector.pt and <out>/log.jsonl. Holdout metrics at each eval: caption loss, objective loss, and
from greedy captions the median absolute error of altitude, speed, track, landing time (singles) and of the
distance now and the closest distance (pairs).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, T5ForConditionalGeneration

from encoder.data import SceneDataset, collate
from encoder.model import TrajEncoder, compute_loss
from prompts import Dataset as QADataset

HELD_OUT_DAYS = {"2026-08-06", "2026-08-20", "2026-08-12", "2026-08-25"}     # team QA test + val days
NOW = re.compile(r"now ([\d,]+) ft, (\d+) kt, track (\d+)°")
LAND = re.compile(r"Lands in about (\d+) min (\d+) s")
APART = re.compile(r"([\d.]+) NM apart")
IN2 = re.compile(r"In 2 min: ([\d,]+) ft")
CLOSEST = re.compile(r"closest in the next 2 min: ([\d.]+) NM")
OBJ_WEIGHTS = dict(w_traj=1.0, w_pos=1.0, w_vert=0.1, w_speed=0.1, w_aux=0.1)  # enc_aux_d384_l4's weights


def mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60} min {s % 60:02d} s"


def values(text: str) -> dict:
    out = {}
    if m := NOW.search(text):
        out.update(alt=int(m[1].replace(",", "")), gs=int(m[2]), trk=int(m[3]))
    if m := LAND.search(text):
        out["land"] = int(m[1]) * 60 + int(m[2])
    if m := APART.search(text):
        out["d_now"] = float(m[1])
    if m := CLOSEST.search(text):
        out["d_min"] = float(m[1])
    if m := IN2.search(text):
        out["alt_2min"] = int(m[1].replace(",", ""))
    if "loss of separation" in text:
        out["los"] = "no loss of separation" not in text
    return out


def alt_diff(dz: float) -> str:
    dz = int(round(dz / 100) * 100)
    return "at about the same altitude" if dz == 0 else f"the second {abs(dz):,} ft {'above' if dz > 0 else 'below'}"


def pair_text(obs: np.ndarray, fut: np.ndarray, i: int, j: int) -> str:
    """Relation of aircraft j to aircraft i. obs (N, 21, 3), fut (N, 20, 3) in NM (x east, y north), NM, ft;
    fut NaN after landing / exit; 6 s steps. Now: distance, clock position of j seen from i's track, altitude
    difference, trend over the last 30 s. Next 2 min (true future, both tracked): closest distance, when, the
    altitude difference then, and whether they come within 3 NM and 1,000 ft (loss of separation)."""
    p, q = obs[i, -1], obs[j, -1]
    d = float(np.hypot(*(q[:2] - p[:2])))
    d30 = float(np.hypot(*(obs[j, -6, :2] - obs[i, -6, :2])))
    trk = np.degrees(np.arctan2(*(p[:2] - obs[i, -3, :2])))                     # i's track (from north)
    clock = int(round(((np.degrees(np.arctan2(*(q[:2] - p[:2]))) - trk) % 360) / 30)) % 12 or 12
    trend = "closing" if d - d30 < -0.2 else "separating" if d - d30 > 0.2 else "holding distance"
    out = f"{d:.1f} NM apart at {clock} o'clock, {alt_diff(q[2] - p[2])}; {trend}"
    ok = np.flatnonzero(~np.isnan(fut[i, :, 0]) & ~np.isnan(fut[j, :, 0]))
    if len(ok) >= 5:
        h = np.hypot(*(fut[j, ok, :2] - fut[i, ok, :2]).T)
        v = fut[j, ok, 2] - fut[i, ok, 2]
        k = int(h.argmin())
        los = bool((np.maximum(h / 3, np.abs(v) / 1000) < 1).any())
        out += (f"; closest in the next 2 min: {h[k]:.1f} NM in {mmss((ok[k] + 1) * 6)}, {alt_diff(v[k])}; "
                f"{'loss of separation' if los else 'no loss of separation'}")
    return out + "."


def single_text(line: str, obs: np.ndarray, fut: np.ndarray, i: int, land_s) -> str:
    """The summary line, the landing time (arrivals with a label), the altitude in 2 min (true future)."""
    out = line
    if land_s is not None:
        out += f" Lands in about {mmss(land_s)}."
    if not np.isnan(fut[i, -1, 2]):
        out += f" In 2 min: {int(round(fut[i, -1, 2] / 100) * 100):,} ft."
    return out


class Projector(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="checkpoints/enc_aux_d384_l4/best.pt")
    ap.add_argument("--dataset", default="data/datasets/aug_train")
    ap.add_argument("--summaries", help="summaries.jsonl of encoder/build_summaries.py, for a --dataset whose scenes "
                                        "have no summary (the encoder pretraining data)")
    ap.add_argument("--scene-stride", type=int, default=1, help="use every k-th scene (sorted by scene_id)")
    ap.add_argument("--t5", default="google/flan-t5-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--freeze-encoder", action="store_true", help="control: train the projector only")
    ap.add_argument("--pair-share", type=float, default=0.4, help="share of pair captions among caption examples")
    ap.add_argument("--objectives", type=float, default=0.5, help="weight of the encoder's pretraining loss (0: off); "
                                                                  "the caption loss has weight 1")
    ap.add_argument("--t5-decoder-lr", type=float, default=1e-4,
                    help="train the T5 decoder (blocks, final norm, LM head; not the shared embeddings) at this lr, "
                         "0: frozen. A frozen T5 does not learn the caption format from one soft token (2026-11-12: "
                         "holdout caption loss 2.74 and generic English after 1,000 steps), so the format would be "
                         "pushed into the encoder; with the decoder trained, the encoder's gradient is about content")
    ap.add_argument("--enc-hold-steps", type=int, default=1000,
                    help="the encoder is not updated for these first steps (projector first), then warms up")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--scenes-per-step", type=int, default=4)
    ap.add_argument("--enc-lr", type=float, default=1e-4)
    ap.add_argument("--proj-lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.05, help="share of the scenes for model selection")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-n", type=int, default=300, help="holdout captions generated at each eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device, out = torch.device(a.device), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    use_obj = a.objectives > 0 and not a.freeze_encoder

    ds = QADataset(a.dataset)
    fut_all = np.load(Path(a.dataset) / "traj_fut.npy", mmap_mode="r")
    land = pd.read_parquet(Path(a.dataset) / "labels.parquet", columns=["scene_id", "ac", "land_in_s"])
    land = {(s, int(k)): v for s, k, v in land.itertuples(index=False) if v == v}
    if a.summaries:
        for line in open(a.summaries):
            r = json.loads(line)
            if r["scene_id"] in ds.scenes:
                ds.scenes[r["scene_id"]]["summary"] = r["summary"]
    scene_index = {sid: k for k, sid in enumerate(ds.scenes)}         # row order of scenes.jsonl (SceneDataset)
    scenes = sorted((s for s in ds.scenes.values() if s["date"] not in HELD_OUT_DAYS and s.get("summary")),
                    key=lambda s: s["scene_id"])[::a.scene_stride]
    perm = rng.permutation(len(scenes))
    n_hold = int(len(scenes) * a.holdout)
    hold, train = [scenes[i] for i in perm[:n_hold]], [scenes[i] for i in perm[n_hold:]]

    st = torch.load(a.encoder, map_location="cpu", weights_only=False)
    norm = np.array([st["norm"]["min"], st["norm"]["max"]], np.float32)
    sd = SceneDataset(a.dataset, norm, aux=True) if use_obj else None
    enc = TrajEncoder(**st["config"])
    enc.load_state_dict(st["model"])
    enc.to(device).train(not a.freeze_encoder).requires_grad_(not a.freeze_encoder)
    tok = AutoTokenizer.from_pretrained(a.t5)
    t5 = T5ForConditionalGeneration.from_pretrained(a.t5).to(device).eval().requires_grad_(False)
    dec = [p for n, p in t5.named_parameters() if n.startswith(("decoder.block", "decoder.final_layer_norm", "lm_head"))]
    if a.t5_decoder_lr > 0:
        for p in dec:
            p.requires_grad_(True)
    proj = Projector(st["config"]["d_model"], t5.config.d_model).to(device)
    trainable = list(proj.parameters()) + ([] if a.freeze_encoder else list(enc.parameters())) \
        + (dec if a.t5_decoder_lr > 0 else [])
    groups = [{"params": list(proj.parameters()), "lr": a.proj_lr}]
    if a.t5_decoder_lr > 0:
        groups.append({"params": dec, "lr": a.t5_decoder_lr})
    lambdas_hold = [False] * len(groups)          # the encoder group (last) waits --enc-hold-steps
    if not a.freeze_encoder:
        groups.append({"params": list(enc.parameters()), "lr": a.enc_lr})
        lambdas_hold.append(True)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / a.scenes_per_step)
    total = a.max_steps or a.epochs * steps_per_epoch
    warm = max(1, total // 50)

    def cosine(s, start=0):                    # linear warmup over `warm` steps from `start`, cosine to 10 %
        s -= start
        if s < 0:
            return 0.0
        return (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - start - warm)))
    hold_steps = min(a.enc_hold_steps, total // 4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [(lambda s: cosine(s, hold_steps)) if h else cosine for h in lambdas_hold])
    print(f"{a.dataset} · {len({s['date'] for s in scenes})} days · every {a.scene_stride}. scene · "
          f"scenes: train {len(train):,} / holdout {len(hold):,} (team QA val + test days never used) · "
          f"{sum(s['n_ac'] for s in train):,} train aircraft · pair share {a.pair_share} · {total:,} steps · "
          f"encoder {'frozen' if a.freeze_encoder else f'trained (lr {a.enc_lr})'}"
          f"{f' + pretraining objectives x{a.objectives}' if use_obj else ''} · T5 {a.t5}: "
          f"{f'decoder trained (lr {a.t5_decoder_lr}), encoder frozen' if a.t5_decoder_lr > 0 else 'frozen'}", flush=True)

    def examples(s, r):
        """-> singles [(i, text)], pairs [(i, j, text)] of a scene."""
        n = s["n_ac"]
        o, f = ds.traj(s), np.asarray(fut_all[s["row0"]: s["row0"] + n])
        singles = [(i, single_text(line, o, f, i, land.get((s["scene_id"], m["ac"]))))
                   for i, (m, line) in enumerate(zip(s["aircraft"], s["summary"]))]
        pairs = []
        if n >= 2 and a.pair_share > 0:
            dist = np.hypot(*(o[:, None, -1, :2] - o[None, :, -1, :2]).transpose(2, 0, 1))
            np.fill_diagonal(dist, np.inf)
            for _ in range(max(1, round(a.pair_share / (1 - a.pair_share) * n))):
                i = int(r.integers(n))
                j = int(dist[i].argmin()) if r.random() < 0.7 else int((i + 1 + r.integers(n - 1)) % n)
                pairs.append((i, j, pair_text(o, f, i, j)))
        return singles, pairs

    def encode(s):
        """-> (aircraft tokens (N, D), objective loss or None) for one scene. Always in fp32: under bf16
        autocast the encoder breaks (its speed-state loss goes from 0.01 to 5.4, checked 2026-11-12)."""
        with torch.autocast(device.type, enabled=False):
            if use_obj:
                b = {k: v.to(device) for k, v in collate([sd[scene_index[s["scene_id"]]]]).items()}
                o = enc(b["obs"])
                return o["agent"][0], compute_loss(o, b, **OBJ_WEIGHTS)[0]
            x = (ds.traj(s).astype(np.float32) - norm[0]) / (norm[1] - norm[0])
            return enc.encode(torch.from_numpy(x)[None].to(device))[0][0], None

    def t5_loss(emb, texts):
        lab = tok(texts, padding=True, return_tensors="pt").input_ids.to(device)
        lab[lab == tok.pad_token_id] = -100
        return t5(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=device), labels=lab).loss

    def losses(batch, r):
        """-> caption loss (singles and pairs, weighted by count), objective loss."""
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            s_emb, s_txt, p_emb, p_txt, objs = [], [], [], [], []
            for s in batch:
                agent, lo = encode(s)
                if lo is not None:
                    objs.append(lo)
                with torch.autocast(device.type, enabled=False):
                    e = proj(agent.float())
                singles, pairs = examples(s, r)
                s_emb.append(e[[i for i, _ in singles]][:, None]), s_txt.extend(t for _, t in singles)
                if pairs:
                    p_emb.append(torch.stack([e[[i for i, _, _ in pairs]], e[[j for _, j, _ in pairs]]], 1))
                    p_txt.extend(t for _, _, t in pairs)
            ls = t5_loss(torch.cat(s_emb), s_txt)
            cap = ls
            if p_txt:
                lp = t5_loss(torch.cat(p_emb), p_txt)
                cap = (ls * len(s_txt) + lp * len(p_txt)) / (len(s_txt) + len(p_txt))
            obj = torch.stack(objs).mean() if objs else torch.zeros((), device=device)
        return cap, obj

    @torch.no_grad()
    def evaluate():
        enc.eval(), proj.eval()
        r = np.random.default_rng(1)                       # the same holdout pairs at every eval
        cl, ol = zip(*[(c.item(), o.item()) for c, o in
                       (losses(hold[i:i + a.scenes_per_step], r) for i in range(0, min(len(hold), 200), a.scenes_per_step))])
        err = {k: [] for k in ("alt", "gs", "trk", "land", "alt_2min", "d_now", "d_min", "los")}
        n, shown, r = 0, [], np.random.default_rng(2)
        for s in hold:
            if n >= a.eval_n:
                break
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                e = proj(encode(s)[0].float())
                singles, pairs = examples(s, r)
                jobs = [(e[[i]][:, None], [t for _, t in singles][k:k + 1]) for k, (i, _) in enumerate(singles[:4])]
                jobs += [(torch.stack([e[[i]], e[[j]]], 1), [t]) for i, j, t in pairs[:2]]
                for emb, (gold,) in jobs:
                    y = t5.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=device),
                                    max_new_tokens=96, do_sample=False)
                    pred = tok.decode(y[0], skip_special_tokens=True)
                    g, p = values(gold), values(pred)
                    for k in err:
                        if k in g and k in p:
                            d = abs(p[k] - g[k])          # los: 1 = wrong (median over pairs -> use mean below)
                            err[k].append(min(d, 360 - d) if k == "trk" else d)
                    if len(shown) < 4 and (len(shown) < 2 or emb.shape[1] == 2):
                        shown.append((gold, pred))
                    n += 1
        enc.train(not a.freeze_encoder), proj.train()
        stat = {k: round(float(np.mean(v) if k == "los" else np.median(v)), 2) if v else None for k, v in err.items()}
        return float(np.mean(cl)), float(np.mean(ol)), stat, shown

    best, step, t0 = float("inf"), 0, time.time()
    log = open(out / "log.jsonl", "a")
    v, vo, err, _ = evaluate()                                  # before training: the encoder's starting point
    log.write(json.dumps({"step": 0, "holdout_caption_loss": v, "holdout_objective_loss": vo}) + "\n")
    print(f"eval step 0 · holdout caption {v:.4f} · objectives {vo:.4f} (the starting encoder)", flush=True)
    proj.train()
    while step < total:
        order = rng.permutation(len(train))
        for i in range(0, len(order), a.scenes_per_step):
            cap, obj = losses([train[j] for j in order[i:i + a.scenes_per_step]], rng)
            (cap + a.objectives * obj if use_obj else cap).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(f"step {step:6d}/{total} · caption {cap.item():.4f} · objectives {obj.item():.4f} · "
                      f"{time.time() - t0:.0f} s", flush=True)
            if step % a.eval_every == 0 or step == total:
                v, vo, err, shown = evaluate()
                rec = {"step": step, "holdout_caption_loss": v, "holdout_objective_loss": vo, "median_abs_err": err,
                       "seconds": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n"), log.flush()
                print(f"eval step {step} · holdout caption {v:.4f} · objectives {vo:.4f} · median abs err {err}", flush=True)
                for g, p in shown:
                    print(f"    gold: {g[:110]}\n    pred: {p[:110]}", flush=True)
                if v < best:
                    best = v
                    torch.save({"model": enc.state_dict(), "config": st["config"], "norm": st["norm"],
                                "t5_align": {"from": a.encoder, "t5": a.t5, "step": step, "holdout_caption_loss": v,
                                             "holdout_objective_loss": vo, "median_abs_err": err,
                                             "frozen_encoder": a.freeze_encoder, "args": vars(a)}},
                               out / "best.pt")
                    torch.save(proj.state_dict(), out / "t5_projector.pt")
            if step >= total:
                break
    print(f"done · best holdout caption loss {best:.4f} · {time.time() - t0:.0f} s → {out}", flush=True)


if __name__ == "__main__":
    main()
