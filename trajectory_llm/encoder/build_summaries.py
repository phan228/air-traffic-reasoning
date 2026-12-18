"""Summary line of every aircraft (qa.summarize_ac: the summary baseline's per-aircraft text, computed from the
observed track only) for the scenes of an encoder pretraining dataset, for language alignment (encoder/t5_align.py).

  python -m encoder.build_summaries --data data/datasets/enc_full_train_clean --out data/datasets/enc_full_summaries

The team's QA val days (2026-08-12, 2026-08-25) and test days (2026-08-06, 2026-08-20) are skipped (--skip-days).
A scene's day index is the number after "_" in its scene_id (as scenes.get_scene names it); the aircraft count
and order are checked against the dataset. Output: <out>/summaries.jsonl, one {"scene_id", "summary": [...]}
per scene in AC1..ACN order, and <out>/manifest.json. Existing datasets are not changed.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TEAM_HELD_OUT = ["2026-08-06", "2026-08-20", "2026-08-12", "2026-08-25"]


def one_day(args):
    date, scenes = args
    import build_dataset as B
    from qa import Ctx, summarize_ac
    day = B.load_day(date)
    out, bad = [], 0
    for s in scenes:
        c = Ctx(day, int(s["scene_id"].split("_")[1]))
        if c.sc["scene_id"] != s["scene_id"] or list(c.ao.ac) != [m["ac"] for m in s["aircraft"]]:
            bad += 1
            continue
        out.append({"scene_id": s["scene_id"], "summary": [summarize_ac(r) for r in c.ao.itertuples()]})
    return date, out, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/datasets/enc_full_train_clean")
    ap.add_argument("--out", default="data/datasets/enc_full_summaries")
    ap.add_argument("--skip-days", nargs="*", default=TEAM_HELD_OUT)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--every", type=int, default=1, help="only every k-th scene in scene_id order (the scenes "
                                                           "encoder/t5_align.py --scene-stride k would use)")
    a = ap.parse_args()
    keep = []
    for line in open(Path(a.data) / "scenes.jsonl"):
        s = json.loads(line)
        if s["date"] not in a.skip_days:
            keep.append(s)
    by_day = defaultdict(list)
    for s in sorted(keep, key=lambda s: s["scene_id"])[::a.every]:
        by_day[s["date"]].append(s)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, n, n_bad, n_ac = time.time(), 0, 0, 0
    with open(out / "summaries.jsonl", "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for k, (date, rows, bad) in enumerate(ex.map(one_day, sorted(by_day.items())), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            n, n_bad, n_ac = n + len(rows), n_bad + bad, n_ac + sum(len(r["summary"]) for r in rows)
            if k % 20 == 0:
                print(f"{k}/{len(by_day)} days · {n:,} scenes · {n_ac:,} aircraft · mismatched {n_bad} · "
                      f"{time.time() - t0:.0f} s", flush=True)
    json.dump({"data": a.data, "skip_days": a.skip_days, "every": a.every, "days": len(by_day), "scenes": n, "aircraft": n_ac,
               "mismatched_scenes_dropped": n_bad}, open(out / "manifest.json", "w"), indent=1)
    print(f"done · {len(by_day)} days · {n:,} scenes · {n_ac:,} aircraft · mismatched {n_bad} · "
          f"{time.time() - t0:.0f} s → {out}", flush=True)


if __name__ == "__main__":
    main()
