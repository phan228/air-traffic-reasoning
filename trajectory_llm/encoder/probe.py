"""Linear probes: how well the encoder's learnable token holds quantities the QA asks about.

  python -m encoder.probe --ckpt checkpoints/enc_pd_d384_l4/best.pt --data data/datasets/enc_2026_val_clean

Encodes every scene of --data (days held out from pretraining), then fits a ridge regression (or a
logistic regression for the turn state) from the frozen token to each target on the first days and
reports the error on the last day (--test-day), next to a no-information baseline (the train mean,
or the majority class). The token holds a quantity "linearly" when the probe error is small; the
LLM reads the token through a linear projector, so this is the form that matters.

Targets per aircraft, all from the data, none from the encoder's own heads:
  x, y, alt          current position (pos head target, as a reference)
  gs, track, vrate   ground speed, track and vertical rate over the last 30 s of the observation
  turn rate / state  track change over the last 30 s vs the 30 s before; state left / straight / right (±5°)
  time to runway     arrivals, s (labels.parquet land_in_s); probed as log(1 + t)
  time to exit       departures, s until leaving the 60 NM area (end_in_s); probed as log(1 + t)
  nearest now        horizontal distance to the nearest other aircraft now, NM
  nearest in 2 min   smallest horizontal distance to any other aircraft over the true next 2 min, NM
  sep now / 2 min    the auxiliary-head targets (encoder/data.py aux_labels): smallest separation relative to
                     3 NM / 1,000 ft, now and over the next 2 min, same-runway arrival pairs left out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from encoder.data import aux_labels
from llm.model import encode_scenes, load_encoder

STEP_S = 6
W = 5                                   # 5 steps = 30 s


def track_deg(dx, dy):
    return np.degrees(np.arctan2(dx, dy)) % 360


def wrap(d):
    return (d + 180) % 360 - 180


def targets(obs, fut, scenes, labels) -> pd.DataFrame:
    """One row per aircraft, in traj row order."""
    x, y, z = obs[:, -1, 0], obs[:, -1, 1], obs[:, -1, 2]
    d1 = obs[:, -1] - obs[:, -1 - W]                       # last 30 s
    d0 = obs[:, -1 - W] - obs[:, -1 - 2 * W]               # the 30 s before
    gs = np.hypot(d1[:, 0], d1[:, 1]) / (W * STEP_S) * 3600
    trk1, trk0 = track_deg(d1[:, 0], d1[:, 1]), track_deg(d0[:, 0], d0[:, 1])
    dtrk = wrap(trk1 - trk0)
    df = pd.DataFrame({"x": x, "y": y, "alt": z, "gs": gs, "trk": trk1, "vrate": d1[:, 2] / (W * STEP_S) * 60,
                       "turn_rate": dtrk / (W * STEP_S)})
    df["turn_state"] = np.select([dtrk < -5, dtrk > 5], [0, 2], 1)          # left / straight / right
    moving = gs > 60
    df.loc[~moving, ["trk", "turn_rate", "turn_state"]] = np.nan

    side = np.concatenate([[a["side"] for a in s["aircraft"]] for s in scenes])
    df["t_runway"] = np.where(side == "arr", labels["land_in_s"].to_numpy(), np.nan)
    df["t_exit"] = np.where(side == "dep", labels["end_in_s"].to_numpy(), np.nan)

    near_now, near_fut = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for s in scenes:
        r0, n = s["row0"], s["n_ac"]
        if n < 2:
            continue
        p = obs[r0:r0 + n, -1, :2]
        d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        near_now[r0:r0 + n] = d.min(1)
        f = fut[r0:r0 + n, :, :2]                                           # (n, 20, 2), NaN after the track ends
        dd = np.hypot(*(f[:, None] - f[None]).transpose(3, 0, 1, 2))        # (n, n, 20)
        dd[np.arange(n), np.arange(n)] = np.nan
        m = np.where(np.isnan(dd), np.inf, dd).min(axis=(1, 2))         # steps where both are still tracked
        near_fut[r0:r0 + n] = np.where(np.isfinite(m), m, np.nan)
    df["near_now"], df["near_2min"] = near_now, near_fut
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/enc_pd_d384_l4/best.pt")
    ap.add_argument("--data", default="data/datasets/enc_2026_val_clean")
    ap.add_argument("--test-day", default="2026-08-28")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="for encoding the scenes")
    ap.add_argument("--out", help="JSON file for the results")
    a = ap.parse_args()
    torch.set_num_threads(8)

    d = Path(a.data)
    obs = np.load(d / "traj_obs.npy").astype(np.float32)
    fut = np.load(d / "traj_fut.npy").astype(np.float32)
    scenes = [json.loads(line) for line in open(d / "scenes.jsonl")]
    labels = pd.read_parquet(d / "labels.parquet")
    df = targets(obs, fut, scenes, labels)
    aux = aux_labels(d)                                       # cached in <data>/aux_labels.npy
    df["sep_now"], df["sep_2min"] = aux[:, 2], aux[:, 3]
    day = np.concatenate([[s["date"]] * s["n_ac"] for s in scenes])
    test = day == a.test_day

    enc, norm = load_encoder(a.ckpt, a.device)
    tok = encode_scenes(enc, norm, obs, {s["scene_id"]: (s["row0"], s["n_ac"]) for s in scenes}, a.device)
    X = np.concatenate([tok[s["scene_id"]].numpy() for s in scenes])
    X = StandardScaler().fit(X[~test]).transform(X)

    rows = []

    def reg(name, yv, unit, fwd=lambda v: v, inv=lambda v: v, err=lambda p, t: np.abs(p - t)):
        ok = ~np.isnan(yv)
        tr, te = ok & ~test, ok & test
        m = Ridge(alpha=a.alpha).fit(X[tr], fwd(yv[tr]))
        p = inv(m.predict(X[te]))
        base = inv(np.full(te.sum(), fwd(yv[tr]).mean()))
        e, eb = err(p, yv[te]), err(base, yv[te])
        rows.append({"target": name, "unit": unit, "n_test": int(te.sum()), "median_err": float(np.median(e)),
                     "p90_err": float(np.percentile(e, 90)), "baseline_median_err": float(np.median(eb))})

    for k, unit in (("x", "NM"), ("y", "NM"), ("alt", "ft"), ("gs", "kt"), ("vrate", "fpm"), ("turn_rate", "deg/s"),
                    ("near_now", "NM"), ("near_2min", "NM")):
        reg(k, df[k].to_numpy(), unit)
    for k in ("sep_now", "sep_2min"):                         # probed as log(1 + s), like the head
        reg(k, df[k].to_numpy(), "x standard", fwd=np.log1p, inv=np.expm1)
    for k in ("t_runway", "t_exit"):
        reg(k, df[k].to_numpy(), "s", fwd=np.log1p, inv=np.expm1)
    # track: probe sin and cos, error in degrees
    t = df["trk"].to_numpy()
    ok = ~np.isnan(t)
    tr, te = ok & ~test, ok & test
    s_ = Ridge(alpha=a.alpha).fit(X[tr], np.sin(np.radians(t[tr]))).predict(X[te])
    c_ = Ridge(alpha=a.alpha).fit(X[tr], np.cos(np.radians(t[tr]))).predict(X[te])
    e = np.abs(wrap(np.degrees(np.arctan2(s_, c_)) - t[te]))
    mean_dir = np.degrees(np.arctan2(np.sin(np.radians(t[tr])).mean(), np.cos(np.radians(t[tr])).mean()))
    rows.append({"target": "track", "unit": "deg", "n_test": int(te.sum()), "median_err": float(np.median(e)),
                 "p90_err": float(np.percentile(e, 90)), "baseline_median_err": float(np.median(np.abs(wrap(mean_dir - t[te]))))})
    # turn state: logistic regression, accuracy and balanced accuracy
    ts = df["turn_state"].to_numpy()
    ok = ~np.isnan(ts)
    tr, te = ok & ~test, ok & test
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], ts[tr].astype(int))
    p = clf.predict(X[te])
    yt = ts[te].astype(int)
    bal = np.mean([np.mean(p[yt == c] == c) for c in np.unique(yt)])
    maj = np.bincount(ts[tr].astype(int)).argmax()
    rows.append({"target": "turn_state", "unit": "accuracy", "n_test": int(te.sum()), "accuracy": float(np.mean(p == yt)),
                 "balanced_accuracy": float(bal), "baseline_accuracy": float(np.mean(yt == maj)),
                 "class_share_test": {c: float(np.mean(yt == i)) for i, c in enumerate(("left", "straight", "right"))}})

    print(f"probe on {len(X):,} aircraft · test day {a.test_day} · {a.ckpt}")
    print(f"{'target':12s} {'unit':9s} {'n test':>7s} {'median err':>11s} {'p90 err':>9s} {'no-info median':>15s}")
    for r in rows:
        if r["target"] == "turn_state":
            print(f"{'turn_state':12s} {'accuracy':9s} {r['n_test']:>7,} {r['accuracy']:>11.3f} "
                  f"{'bal ' + format(r['balanced_accuracy'], '.3f'):>9s} {r['baseline_accuracy']:>15.3f}   {r['class_share_test']}")
        else:
            print(f"{r['target']:12s} {r['unit']:9s} {r['n_test']:>7,} {r['median_err']:>11.2f} {r['p90_err']:>9.2f} "
                  f"{r['baseline_median_err']:>15.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
