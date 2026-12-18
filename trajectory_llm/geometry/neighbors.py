"""Add the current geometry of every aircraft to the prompts: its nearest aircraft now (up to 5 within 15 NM).

  python -m geometry.neighbors --src aug_teacher_20k/internal_split_raw16k \
      --out aug_teacher_20k/internal_split_raw16k_geo

For every split file in --src (raw_*.jsonl and summary_*.jsonl) this writes a copy to --out with one
block added to the user message, right before "Question:". Nothing else changes: same ids, same
order, same system message, same question, same answer. The block is computed from the coordinate
tables of the raw file of the same split, so raw and summary prompts get the identical text, and the
encoder prompts of llm/ (llm/data.py, --geometry) use the same functions.

Neighbors: the 5 nearest aircraft within 15 NM, and always the nearest one even if it is farther. The
pair questions ask about pairs within 15 NM (qa.py near_pairs), so the cap loses none of them and cuts the
block by a third; the nearest one keeps "nearest neighbor" answerable in sparse scenes.

The block, one line per aircraft in AC order, nearest first, each neighbor as distance/altitude/clock:

  Nearest aircraft now: AC distance NM / altitude difference ft (+ above, - below) / clock position (12 = ahead)
  AC1: AC7 2.4/-1000/2; AC12 5.1/0/9; ...

  distance             horizontal, between the positions at t = 0, NM with one decimal
  altitude difference  the other aircraft minus this one, rounded to 100 ft; 0 when |difference| < 100 ft
                       (the QA answers call that "about the same altitude")
  clock position       bearing to the other aircraft relative to this aircraft's track, 12 = ahead, rounded
                       as in the E2-1 answers; the track is the direction of motion over the last 12 s
                       (facts.kinematics)
The compact form and the 15 NM cap keep the block short: median about 1,000 Llama tokens on the test
split, against 2,579 for 5 neighbors at any distance spelled out ("2,000 ft below, 12 o'clock").
Values are computed from the raw table as printed (x, y with 2 decimals, alt in whole feet), so every
input format gets the same numbers. Only the present is described; nothing from the future.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

K = 5                                   # neighbors per aircraft, at most
RANGE_NM = 15.0                         # beyond this only the nearest one is listed
LAG = 2                                 # track over the last 2 steps (12 s), as facts.kinematics
HEADER = ("Nearest aircraft now: AC distance NM / altitude difference ft (+ above, - below) / "
          "clock position (12 = ahead)")
BLOCK_RE = re.compile(r"^(AC(\d+)[^\n]*)\nt x y alt\n((?:-?\d+ -?[\d.]+ -?[\d.]+ -?\d+\n?)+)", re.M)


def as_printed(points: np.ndarray) -> np.ndarray:
    """(n, T, 3) x, y [NM], alt [ft] -> the values as the raw table prints them (prompts.py)."""
    p = np.asarray(points, np.float64)
    return np.stack([np.vectorize(lambda v: float(f"{v:.2f}"))(p[..., 0]),
                     np.vectorize(lambda v: float(f"{v:.2f}"))(p[..., 1]),
                     np.vectorize(lambda v: float(f"{v:.0f}"))(p[..., 2])], -1)


def alt_diff(dv: float) -> str:
    """Signed, rounded to 100 ft; 0 below 100 ft."""
    if abs(dv) < 100:
        return "0"
    return f"{'+' if dv > 0 else '-'}{int(round(abs(dv) / 100.0)) * 100}"


def neighbor_block(acs: list[int], points: np.ndarray, k: int = K, range_nm: float = RANGE_NM) -> str:
    """acs: AC numbers in scene order. points: (n, T, 3) observed x, y, alt as printed, last step = t 0."""
    now, prev = points[:, -1], points[:, -1 - LAG]
    trk = np.degrees(np.arctan2(now[:, 0] - prev[:, 0], now[:, 1] - prev[:, 1]))
    dx, dy = now[None, :, 0] - now[:, None, 0], now[None, :, 1] - now[:, None, 1]     # [i, j] = j - i
    dist = np.hypot(dx, dy)
    np.fill_diagonal(dist, np.inf)
    lines = [HEADER]
    for i, a in enumerate(acs):
        parts = []
        for rank, j in enumerate(np.argsort(dist[i], kind="stable")[:min(k, len(acs) - 1)]):
            if rank > 0 and dist[i, j] > range_nm:
                break
            rel =(np.degrees(np.arctan2(dx[i, j], dy[i, j])) - trk[i]) % 360
            clock = int(round(rel / 30)) % 12 or 12
            parts.append(f"AC{acs[j]} {dist[i, j]:.1f}/{alt_diff(now[j, 2] - now[i, 2])}/{clock}")
        lines.append(f"AC{a}: " + "; ".join(parts))
    return "\n".join(lines)


def block_from_raw(user: str) -> str:
    """Block for a raw-format user message (coordinate tables of every aircraft)."""
    acs, pts = [], []
    for m in BLOCK_RE.finditer(user):
        acs.append(int(m[2]))
        rows = [r.split() for r in m[3].strip().split("\n")]
        pts.append([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
    if not acs:
        raise ValueError("no coordinate tables in this message (is it a raw-format prompt?)")
    return neighbor_block(acs, np.array(pts))


def insert_block(user: str, block: str) -> str:
    head, question = user.rsplit("\n\nQuestion: ", 1)
    return f"{head}\n\n{block}\n\nQuestion: {question}"


def convert_split(raw_path: Path, files: list[Path], out_dir: Path):
    """Blocks from raw_path; add them to each file of the same split (raw_path itself included)."""
    blocks = {}
    with open(raw_path) as f:
        for line in f:
            r = json.loads(line)
            blocks[r["id"]] = block_from_raw(r["prompt"][-1]["content"])
    for path in files:
        n = 0
        with open(path) as f, open(out_dir / path.name, "w") as g:
            for line in f:
                r = json.loads(line)
                msg = r["prompt"][-1]
                assert msg["role"] == "user"
                msg["content"] = insert_block(msg["content"], blocks[r["id"]])
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        print(f"{path.name}: {n:,} prompts -> {out_dir / path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with raw_{split}.jsonl (and summary_{split}.jsonl)")
    ap.add_argument("--out", required=True, help="output folder (must not be --src)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if src.resolve() == out.resolve():
        raise SystemExit("--out must be a different folder")
    out.mkdir(parents=True, exist_ok=True)
    raws = sorted(src.glob("raw_*.jsonl"))
    if not raws:
        raise SystemExit(f"no raw_*.jsonl in {src}: the coordinates come from the raw files")
    for raw in raws:
        split = raw.stem[len("raw_"):]
        files = [raw] + [p for p in [src / f"summary_{split}.jsonl"] if p.exists()]
        convert_split(raw, files, out)


if __name__ == "__main__":
    main()
