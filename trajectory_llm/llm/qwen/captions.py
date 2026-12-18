"""Trajectory captions: short QA whose answer can only come from the encoder slots (LLaVA's stage-1 captions,
here mixed into the teacher QA training, llm/qwen/train_mix.py).

The prompt is the encoder format (tag + slot per aircraft of the whole scene, no summary text), so the values
are not in the prompt. A share geo_share of the captions also gets the nearest-aircraft geometry block, as the
--geometry teacher QA prompts do: it holds only distances, altitude differences and clock positions, never the
absolute altitude, speed, position or landing time a caption asks for, so it gives no shortcut, and the model
learns to read the slots also when the geometry text is there (not only in prompts without it). Two kinds,
one aircraft each, train days only:

  state  "Describe AC3 briefly."      -> "AC3: now 5,075 ft, 263 kt, track 257°, climbing 1,200 fpm; past 2 min:
                                          ...; 7.8 NM northeast of JFK."  (the dataset's summary line of AC3,
                                          computed from the observed track: what the encoder sees)
  land   "When will AC3 land?"        -> "AC3 will land in about 3 min 10 s."  (arrivals with a landing label,
                                          labels.parquet land_in_s; the phrasing of the teacher's D2 answers)

The system message is the teacher QA one with the "concise" style line instead of "explain", so a caption
asks for a short answer. Questions rotate over a few phrasings. Scenes are drawn without repeats (each
train-day scene once before any repeats), one random aircraft each. Deterministic for a given seed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geometry.neighbors import LAG, as_printed, insert_block, neighbor_block  # noqa: E402
from prompts import INSTRUCTION, STYLE, TRAJ_TOKEN  # noqa: E402

STATE_Q = ["Describe AC{k} briefly.", "What is AC{k} doing right now?", "Summarize AC{k}'s current state.",
           "Give a short status of AC{k}."]
LAND_Q = ["When will AC{k} land?", "How long until AC{k} touches down?", "When is AC{k} expected to land?"]
LAND_SHARE = 0.3          # share of land captions when the aircraft has a landing label


def mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60} min {s % 60:02d} s"


def build_captions(ds, dataset: str, slot: str, n: int, skip_days=(), seed: int = 0,
                   geo_share: float = 0.0, text: str = "encoder") -> list[dict]:
    """n caption records (the llm/data.py record format) from scenes whose date is not in skip_days;
    geo_share of them with the geometry block (as llm.data.load_teacher(geometry=True) adds it).
    text: the scene format of the run ("encoder", or "summary"/"raw" with the slot after each tag), so a
    caption prompt has the run's form. With "summary" the state answer is also in the prompt (copyable);
    the land answer is not."""
    rng = np.random.default_rng(seed)
    land = pd.read_parquet(Path(dataset) / "labels.parquet", columns=["scene_id", "ac", "land_in_s"])
    land = {(s, int(a)): v for s, a, v in land.itertuples(index=False) if v == v}
    system = f"{INSTRUCTION}\n{ds.context}\n{STYLE['concise']}"
    scenes = [s for s in ds.scenes.values() if s["date"] not in skip_days]
    # spread over scenes: each scene once (in a random order) before any scene repeats, so the captions
    # cover the train days evenly; the aircraft is random within the scene
    order = np.concatenate([rng.permutation(len(scenes)) for _ in range(-(-n // len(scenes)))])[:n]
    recs = []
    for i in range(n):
        s = scenes[order[i]]
        j = int(rng.integers(s["n_ac"]))
        k = s["aircraft"][j]["ac"]
        t = land.get((s["scene_id"], k))
        if t is not None and rng.random() < LAND_SHARE:
            q, a, kind = LAND_Q[rng.integers(len(LAND_Q))], f"AC{k} will land in about {mmss(t)}.", "CAP-land"
        else:
            q, a, kind = STATE_Q[rng.integers(len(STATE_Q))], f"AC{k}: {s['summary'][j]}", "CAP-state"
        user = f"{ds.scene_text(s, text, slots=True)}\n\nQuestion: {q.format(k=k)}"
        if rng.random() < geo_share:
            pts = as_printed(ds.traj(s)[:, -1 - LAG:])
            user = insert_block(user, neighbor_block([m["ac"] for m in s["aircraft"]], pts))
            kind += "-geo"
        recs.append({"id": f"cap{i:06d}_{s['scene_id']}_{k}", "scene_id": s["scene_id"], "type": kind,
                     "bucket": "caption", "system": system, "user": user.replace(TRAJ_TOKEN, slot), "answer": a})
    return recs
