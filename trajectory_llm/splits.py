"""Date splits. Scenes on the same day share flights, so the split is by date.

test and val days are on different weekdays and spread evenly over the month. Using a whole week as test
would bias it toward that week's weather and runway configuration. Encoder pretraining also uses train dates only.

    python splits.py 2026-08 --workers 16          # data/datasets/aug_{train,val,test}
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd

SPLITS = {
    "2026-08": {
        "test": ["2026-08-04", "2026-08-13", "2026-08-22", "2026-08-30"],   # Tue Thu Sat Sun
        "val": ["2026-08-10", "2026-08-19", "2026-08-28"],                  # Mon Wed Fri
    },
}
# train: 10 per scene by group ratio; val and test: type-balanced (cap per type)
OPTIONS = {"train": ["--qa-per-scene", "10"], "val": ["--per-type", "100"], "test": ["--per-type", "400"]}
PREFIX = {"2026-08": "aug"}


def split_dates(month: str) -> dict[str, list[str]]:
    s = SPLITS[month]
    days = pd.date_range(f"{month}-01", pd.Timestamp(f"{month}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    held = set(s["test"]) | set(s["val"])
    return {"train": [d for d in days if d not in held], "val": s["val"], "test": s["test"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("month", choices=sorted(SPLITS))
    ap.add_argument("--only", choices=["train", "val", "test"], action="append")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for name, dates in split_dates(a.month).items():
        if a.only and name not in a.only:
            continue
        cmd = [sys.executable, "build_dataset.py", "--name", f"{PREFIX[a.month]}_{name}",
               "--workers", str(a.workers), *OPTIONS[name]] + [x for d in dates for x in ("--date", d)]
        print(f"== {name}: {len(dates)} days", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
