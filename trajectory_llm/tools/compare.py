"""Compare scored runs side by side on the questions they share.

  python -m evaluation.compare runs/summary_model.jsonl runs/encoder_model.jsonl

Reads the per-question files written by extract.py. Prints one column per run: macro over types,
the 6 bucket scores, observed/future, and every type. With two runs it adds the difference (second
minus first) and a 95% bootstrap interval: questions are resampled within each type, 2,000 times,
and the same resampled questions are used for both runs (a paired comparison).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path) -> dict[str, dict]:
    return {it["qa_id"]: it for it in map(json.loads, open(path))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="per-question .jsonl files from extract.py")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    runs = [load(p) for p in a.runs]
    names = [Path(p).stem for p in a.runs]
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    if any(len(r) != len(ids) for r in runs):
        print(f"note: scoring the {len(ids):,} questions common to all runs ({', '.join(str(len(r)) for r in runs)})")
    meta = {i: runs[0][i] for i in ids}
    types = sorted({m["type"] for m in meta.values()})
    by_type = {t: [i for i in ids if meta[i]["type"] == t] for t in types}
    score = np.array([[r[i]["score"] for i in ids] for r in runs])           # (runs, questions)
    col = {i: k for k, i in enumerate(ids)}

    groups = {"macro over types": types}
    for key, fn in (("bucket", lambda m: m["bucket"]), ("", lambda m: "future" if m["future"] else "observed")):
        for g in sorted({fn(meta[by_type[t][0]]) for t in types}):
            groups[f"{key + ' ' if key else ''}{g}"] = [t for t in types if fn(meta[by_type[t][0]]) == g]
    for t in types:
        groups[f"type {t} (n {len(by_type[t])})"] = [t]

    idx = {t: np.array([col[i] for i in by_type[t]]) for t in types}
    type_mean = {t: score[:, idx[t]].mean(1) for t in types}                 # (runs,)
    boot = {}
    if len(runs) == 2:
        rng = np.random.default_rng(a.seed)
        diff = score[1] - score[0]
        for t in types:
            d = diff[idx[t]]
            boot[t] = d[rng.integers(0, len(d), (a.boot, len(d)))].mean(1)  # (boot,)

    w = max(len(n) for n in names + ["difference"]) + 2
    print(f"{'':28s}" + "".join(f"{n:>{w}s}" for n in names) + (f"{'difference':>{w}s}   95% interval" if boot else ""))
    for g, ts in groups.items():
        vals = np.mean([type_mean[t] for t in ts], 0)
        line = f"{g:28s}" + "".join(f"{v:>{w}.3f}" for v in vals)
        if boot:
            b = np.mean([boot[t] for t in ts], 0)
            lo, hi = np.percentile(b, [2.5, 97.5])
            mark = " *" if lo > 0 or hi < 0 else ""
            line += f"{vals[1] - vals[0]:>+{w}.3f}   [{lo:+.3f}, {hi:+.3f}]{mark}"
        print(line)
    if boot:
        print("* the 95% interval does not include 0")


if __name__ == "__main__":
    main()
