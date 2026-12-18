"""Drop scenes that hold an aircraft with a physically impossible jump between two 6 s points.

ADS-B tracks have occasional receiver glitches, e.g. an arrival that descends smoothly to 175 ft and
whose last two points read -700 ft. A scene is dropped when any of its aircraft has, anywhere in the
observed or future window,
  an altitude change > 800 ft in 6 s (8,000 fpm; airliners stay well under 6,000 fpm), or
  a horizontal step > 1.2 NM in 6 s (720 kt ground speed).
The whole scene goes, not only that aircraft, so every kept scene still holds all aircraft in the airspace.
Negative altitudes alone are kept: the altitude is pressure altitude (1013.25 hPa), which reads a few
hundred feet below sea level near the runways on high-pressure days.

The output holds trajectories and scenes only (no QA), for encoder pretraining and validation.

    python -m encoder.clean data/datasets/enc_2026_train data/datasets/enc_2026_train_clean
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

MAX_DZ_FT, MAX_STEP_NM = 800.0, 1.2
CHUNK = 500_000


def glitch_rows(obs: np.ndarray, fut: np.ndarray) -> np.ndarray:
    """(M,) True for aircraft with a jump above the limits. obs (M, 21, 3), fut (M, 20, 3) NaN-tailed."""
    bad = []
    for k in range(0, len(obs), CHUNK):
        P = np.concatenate([obs[k:k + CHUNK], fut[k:k + CHUNK]], 1).astype(np.float64)
        D = np.diff(P, axis=1)
        with np.errstate(invalid="ignore"):
            bad.append((np.abs(D[..., 2]) > MAX_DZ_FT).any(1) | (np.hypot(D[..., 0], D[..., 1]) > MAX_STEP_NM).any(1))
    return np.concatenate(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)

    obs = np.load(src / "traj_obs.npy", mmap_mode="r")
    fut = np.load(src / "traj_fut.npy", mmap_mode="r")
    with open(src / "scenes.jsonl") as f:
        scenes = [json.loads(l) for l in f]
    bad = glitch_rows(obs, fut)

    keep, rows, row0 = [], [], 0
    for s in scenes:
        r = slice(s["row0"], s["row0"] + s["n_ac"])
        if bad[r].any():
            continue
        rows.append(np.arange(r.start, r.stop))
        keep.append({**s, "row0": row0})
        row0 += s["n_ac"]
    rows = np.concatenate(rows)

    np.save(dst / "traj_obs.npy", np.asarray(obs[rows]))
    np.save(dst / "traj_fut.npy", np.asarray(fut[rows]))
    with open(dst / "scenes.jsonl", "w") as f:
        for s in keep:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    ids = {s["scene_id"] for s in keep}
    labels = pd.read_parquet(src / "labels.parquet")
    labels[labels.scene_id.isin(ids)].to_parquet(dst / "labels.parquet", index=False)
    shutil.copy(src / "airspace.json", dst / "airspace.json")

    with open(src / "manifest.json") as f:
        manifest = json.load(f)
    manifest.update({
        "cleaned_from": str(src), "traj_only": True,
        "glitch_rule": {"max_dz_ft_per_6s": MAX_DZ_FT, "max_step_nm_per_6s": MAX_STEP_NM},
        "dropped_scenes": len(scenes) - len(keep), "glitch_aircraft": int(bad.sum()),
        "n_scenes": len(keep), "n_aircraft_rows": int(row0),
    })
    for k in ("n_qa", "qa_types", "bucket_share", "future_share"):
        manifest.pop(k, None)
    with open(dst / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"{src.name}: glitch aircraft {bad.sum():,} / {len(bad):,} · scenes kept {len(keep):,} / {len(scenes):,} "
          f"(dropped {len(scenes) - len(keep):,}, {1 - len(keep) / len(scenes):.1%}) · aircraft {row0:,} → {dst}")


if __name__ == "__main__":
    main()
