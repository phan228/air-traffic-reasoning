"""dataset → model input. The three formats share the same QA and airspace context and differ only in the scene representation.

  raw      per-AC table of the 21 observed points (t, x, y, alt)
  summary  per-AC one-line observation summary (the sentence build_dataset wrote from observed facts)
  encoder  per-AC "<traj>" placeholder. `traj` (N, 21, 3) goes into the encoder, and the projector outputs
           replace the placeholders in turn. Placeholder order = traj row order = AC1..ACN

In every format the AC label "AC3 (JFK arrival, runway 13L)" comes right before the scene representation.
This label is what links AC3 in the question to its representation.

    python prompts.py data/datasets/smoke --fmt all --n 1
    python prompts.py data/datasets/smoke --fmt raw --every 2 --export raw.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import GRID_S, OBS_STEPS

FORMATS = ("raw", "summary", "encoder")
TRAJ_TOKEN = "<traj>"
INSTRUCTION = ("You are an air traffic analyst. You are given the last 2 minutes of every aircraft "
               "within 60 NM of the New York airports (JFK, LGA, EWR). Times are seconds relative "
               "to now (t = 0). Answer the question using only this information.")
RAW_COLUMNS = "Columns: t (s), x and y (NM), alt (ft)."
# When training on a mix of rule-based and teacher answers, appended to the end of the system prompt to mark the answer style
STYLE = {"concise": "Answer concisely.",
         "explain": "Answer the question, then briefly explain your answer using the observed tracks."}


def airspace_text(sp: dict) -> str:
    apts = ", ".join(f"{k} ({x:.1f}, {y:.1f})" for k, (x, y) in sp["airports"].items())
    rwys = "; ".join(f"{r['airport']} {r['runway']} threshold ({r['x']:.1f}, {r['y']:.1f}) "
                     f"landing course {r['landing_course']:03d}°" for r in sp["runways"])
    return f"Coordinates: {sp['frame']}. Airports: {apts}. Runways: {rwys}."


def tag(m: dict) -> str:
    if m["side"] == "arr":
        return f"AC{m['ac']} ({m['airport']} arrival, runway {m['runway']})"
    return f"AC{m['ac']} ({m['airport']} departure)"


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path / "scenes.jsonl") as f:
            self.scenes = {s["scene_id"]: s for s in map(json.loads, f)}
        self.obs = np.load(self.path / "traj_obs.npy", mmap_mode="r")
        with open(self.path / "airspace.json") as f:
            self.context = airspace_text(json.load(f))

    def qa(self):
        """QA one line at a time. Large datasets are not loaded into memory at once."""
        with open(self.path / "qa.jsonl") as f:
            for line in f:
                yield json.loads(line)

    def traj(self, s: dict) -> np.ndarray:
        return np.asarray(self.obs[s["row0"]: s["row0"] + s["n_ac"]])

    def scene_text(self, s: dict, fmt: str, every: int = 1, slots: bool = False) -> str:
        """slots=True (raw, summary): one TRAJ_TOKEN right after each aircraft tag, as in the encoder format,
        for a model that gets the text and the encoder tokens. Removing it gives the plain text back."""
        if fmt == "summary":
            sl = f"{TRAJ_TOKEN} " if slots else ""
            return "\n".join(f"{tag(m)}: {sl}{line}" for m, line in zip(s["aircraft"], s["summary"]))
        if fmt == "encoder":
            return "\n".join(f"{tag(m)}: {TRAJ_TOKEN}" for m in s["aircraft"])
        if fmt != "raw":
            raise ValueError(fmt)
        idx = np.arange(OBS_STEPS, -1, -every)[::-1]               # t = 0 is always kept
        ts = (idx - OBS_STEPS) * GRID_S
        blocks = []
        for m, x in zip(s["aircraft"], self.traj(s)[:, idx]):
            rows = "\n".join(f"{t} {p[0]:.2f} {p[1]:.2f} {p[2]:.0f}" for t, p in zip(ts, x))
            blocks.append(f"{tag(m)}{': ' + TRAJ_TOKEN if slots else ''}\nt x y alt\n{rows}")
        return RAW_COLUMNS + "\n\n" + "\n\n".join(blocks)

    def render(self, q: dict, fmt: str, every: int = 1) -> dict:
        s = self.scenes[q["scene_id"]]
        out = {"id": q["qa_id"], "type": q["type"], "scene_id": q["scene_id"],
               "system": f"{INSTRUCTION}\n{self.context}",
               "user": f"{self.scene_text(s, fmt, every)}\n\nQuestion: {q['question']}",
               "answer": q["answer"]}
        if fmt == "encoder":
            out["traj_rows"] = [s["row0"], s["n_ac"]]              # traj_obs.npy[row0: row0 + n_ac]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--fmt", default="all", choices=(*FORMATS, "all"))
    ap.add_argument("--every", type=int, default=1, help="raw: keep one point every this many (1 = 6 s)")
    ap.add_argument("--n", type=int, default=1, help="number of examples to print")
    ap.add_argument("--type", help="only this QA type")
    ap.add_argument("--export", help="write the rendered jsonl to this path (one --fmt only)")
    a = ap.parse_args()
    ds = Dataset(a.dataset)
    fmts = FORMATS if a.fmt == "all" else (a.fmt,)

    if a.export:
        if len(fmts) != 1:
            ap.error("--export requires exactly one --fmt")
        n = 0
        with open(a.export, "w") as f:
            for q in ds.qa():
                if a.type and q["type"] != a.type:
                    continue
                f.write(json.dumps(ds.render(q, fmts[0], a.every), ensure_ascii=False) + "\n")
                n += 1
        print(f"{n:,} items → {a.export}")
        return

    shown = 0
    for q in ds.qa():
        if a.type and q["type"] != a.type:
            continue
        for fmt in fmts:
            r = ds.render(q, fmt, a.every)
            print(f"===== {fmt}  ({r['id']}, user {len(r['user']):,} chars) =====")
            print(f"[system]\n{r['system']}\n\n[user]\n{r['user']}\n\n[answer]\n{r['answer']}\n")
        shown += 1
        if shown >= a.n:
            break


if __name__ == "__main__":
    main()
