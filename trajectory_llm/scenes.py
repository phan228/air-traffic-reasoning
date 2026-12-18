"""tracks/ → traffic scenes at 30 s intervals. One bundle per local day.

A scene is the whole 60 NM airspace at t0. Only flights whose observed window [t0-120 s, t0] has all 21 points
are included. The future (t0, t0+120 s] of 20 points may end early at landing (threshold) or on leaving the
60 NM area. About 14 % of flights with a complete observation end within the future 2 min, and these are the
material for landing/leaving questions. After the end it is NaN, and `fut_len` is the number of remaining points.

Scene tensors are not all built in advance. One point appears repeatedly in the 8 scenes that overlap it, so
only one per-flight point array and the scene → flight lists are stored, and `get_scene` slices them
on demand (same approach as groups.get_group in multiairport-dit).

Outputs (data/scenes/YYYY-MM-DD/)
  points.npy       (R, F) float32. Points concatenated per flight, columns are FEATURES
  flights.parquet  flight metadata + start row r0 in points / start grid step k0 / point count n
  scenes.parquet   scene_id, t0, k, n_ac, m0 (start row in members)
  members.parquet  (scene_id, ac, fi) in scene order. ac is 1..N, shuffled per scene

    python scenes.py --date 2026-08-01
    python scenes.py --all
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import (EXCLUDE_DATES, FIRST_DATE, FLIGHTS_META, FUT_STEPS, GRID_S, LAST_DATE,
                    LOCAL_TZ, M_TO_FT, MS_TO_FPM, MS_TO_KT, OBS_STEPS, OUT_DIR, STRIDE_STEPS,
                    THRESHOLDS, TRACKS_DIR)
from geo import RWY_ENDS, centerline, project

FEATURES = ["x_nm", "y_nm", "alt_ft", "gs_kt", "trk_deg", "vr_fpm"]
TRACK_COLS = ["time", "flight_id", "callsign", "departure", "arrival",
              "lat", "lon", "baroaltitude", "velocity", "heading", "vertrate"]
SCENE_DIR = OUT_DIR / "scenes"


def epoch_s(t: pd.Series | pd.Timestamp):
    return (t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)


def t0_grid(date: str) -> np.ndarray:
    """t0 values [epoch s] for a local date. Every 30 s from local midnight. DST days have 23/25 hours."""
    lo = pd.Timestamp(date, tz=LOCAL_TZ)
    hi = lo + pd.offsets.Day(1)                     # calendar day (DST-aware)
    a, b = epoch_s(lo.tz_convert("UTC")), epoch_s(hi.tz_convert("UTC"))
    return np.arange(a, b, STRIDE_STEPS * GRID_S, dtype=np.int64)


def load_tracks(t_lo: int, t_hi: int) -> pd.DataFrame:
    """All points of flights that have a point in [t_lo, t_hi]. Not trimmed by time, since flight end times must be measured."""
    days = pd.date_range(pd.Timestamp(t_lo, unit="s", tz="UTC").floor("D"),
                         pd.Timestamp(t_hi, unit="s", tz="UTC").floor("D"), freq="D")
    files = [TRACKS_DIR / f"tracks_{d:%Y-%m-%d}.parquet" for d in days]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"track files missing: {missing}")
    # A flight crossing UTC midnight is split across two files. Read one extra day on each side and join them.
    extra = [TRACKS_DIR / f"tracks_{d:%Y-%m-%d}.parquet"
             for d in (days[0] - pd.Timedelta(days=1), days[-1] + pd.Timedelta(days=1))]
    df = pd.concat([pd.read_parquet(f, columns=TRACK_COLS) for f in files + extra if f.exists()],
                   ignore_index=True)
    df["t"] = epoch_s(df.time)
    span = df.groupby("flight_id").t.agg(["min", "max"])
    keep = span.index[(span["max"] >= t_lo) & (span["min"] <= t_hi)]
    df = df[df.flight_id.isin(keep)]
    return (df.drop_duplicates(["flight_id", "t"])
              .sort_values(["flight_id", "t"], kind="stable").reset_index(drop=True))


def build_flights(df: pd.DataFrame, base: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Point array and flight table. Each flight must have an unbroken 6 s grid."""
    x, y = project(df.lat.to_numpy(), df.lon.to_numpy())
    pts = np.column_stack([
        x, y,
        df.baroaltitude.to_numpy() * M_TO_FT,
        df.velocity.to_numpy() * MS_TO_KT,
        df.heading.to_numpy() % 360.0,
        df.vertrate.to_numpy() * MS_TO_FPM,
    ]).astype(np.float32)

    g = df.groupby("flight_id", sort=False)
    fl = g.agg(callsign=("callsign", "first"), departure=("departure", "first"),
               arrival=("arrival", "first"), t_first=("t", "min"), t_end=("t", "max"),
               n=("t", "size")).reset_index()
    fl["r0"] = np.r_[0, fl.n.cumsum().to_numpy()[:-1]]
    fl["k0"] = (fl.t_first - base) // GRID_S

    gaps = (fl.t_end - fl.t_first) // GRID_S + 1 != fl.n
    if gaps.any():
        raise ValueError(f"6 s grid is broken for {gaps.sum()} flights: {fl.flight_id[gaps].head().tolist()}")

    meta = pd.read_parquet(FLIGHTS_META, columns=["flight_id", "side", "airport", "runway",
                                                  "gateway", "stream"])
    thr = pd.read_csv(THRESHOLDS, usecols=["flight_id", "side", "ref", "time_s"])
    land = (thr[(thr.side == "arr") & (thr.ref == "thr")]
            .set_index("flight_id").time_s.rename("t_land"))
    fl = fl.merge(meta, on="flight_id", how="left").join(land, on="flight_id")
    if fl.side.isna().any():
        raise ValueError(f"missing from flights_meta: {fl.side.isna().sum()} flights")
    # For New York airports, meta.airport is definitive. The other end is an OpenSky estimate and may be empty.
    fl["other_airport"] = np.where(fl.side == "arr", fl.departure, fl.arrival)
    fl["runway_label"] = fl.runway
    fl["runway"] = runway_from_track(pts, fl)
    cols = ["flight_id", "callsign", "side", "airport", "other_airport", "runway", "runway_label",
            "gateway", "stream", "t_land", "t_end", "r0", "k0", "n"]
    return pts, fl[cols]


def runway_from_track(pts: np.ndarray, fl: pd.DataFrame) -> np.ndarray:
    """Re-derive the runway from track geometry. If it cannot be determined, keep the multiairport-dit label.

    That label sometimes tags flights that landed on KEWR 22L as 22R (of 1,408 arrivals on 8/1, 3/8 and 1/13,
    208 flights were 0.001 NM from the 22L centerline over the last 90 s, and 0.156 NM off the 22R centerline).
    Departures too: 37 flights labeled 22R lifted off along the 22L extended centerline. JFK and LGA agree.

    Arrivals: the runway whose extended centerline the last 90 s within 3 NM before the threshold lies on.
    Departures: the same for the first 30 s after takeoff. It counts only if closer than half the parallel-runway spacing.
    """
    out = fl.runway.to_numpy(dtype=object).copy()
    ends = {a: list(g.itertuples()) for a, g in RWY_ENDS.groupby("airport")}
    for i, r in enumerate(fl.itertuples()):
        p = pts[r.r0: r.r0 + r.n]
        p = p[-15:] if r.side == "arr" else p[:6]
        best, rwy = 0.075, None
        for e in ends.get(r.airport, []):
            along, cross = centerline(e, p[:, 0], p[:, 1])
            dtrk = np.abs((p[:, 4] - e.hdg + 180) % 360 - 180)
            m = (dtrk < 20) & ((along > -0.5) & (along < 3) if r.side == "arr" else along < 0)
            if m.sum() >= 3 and np.median(cross[m]) < best:
                best, rwy = np.median(cross[m]), e.rwy
        if rwy is not None:
            out[i] = rwy
    return out


def build_day(date: str) -> dict:
    t0s = t0_grid(date)
    base = int(t0s[0]) - OBS_STEPS * GRID_S
    df = load_tracks(base, int(t0s[-1]) + FUT_STEPS * GRID_S)
    pts, fl = build_flights(df, base)

    k_first = fl.k0.to_numpy()
    k_last = k_first + fl.n.to_numpy() - 1
    scenes, members, m0 = [], [], 0
    for t0 in t0s:
        k = (int(t0) - base) // GRID_S
        fi = np.flatnonzero((k_first <= k - OBS_STEPS) & (k_last >= k))
        fi = np.random.default_rng(int(t0)).permutation(fi)    # so AC numbers do not leak position or order
        sid = f"{date}_{len(scenes):04d}"
        scenes.append((sid, int(t0), k, len(fi), m0))
        members.append((sid, np.arange(1, len(fi) + 1), fi))
        m0 += len(fi)

    sc = pd.DataFrame(scenes, columns=["scene_id", "t0", "k", "n_ac", "m0"])
    sc.insert(2, "t0_utc", pd.to_datetime(sc.t0, unit="s", utc=True))
    mem = pd.DataFrame({
        "scene_id": np.concatenate([np.full(len(m[1]), m[0]) for m in members]),
        "ac": np.concatenate([m[1] for m in members]).astype(np.int16),
        "fi": np.concatenate([m[2] for m in members]).astype(np.int32),
    })
    return {"points": pts, "flights": fl, "scenes": sc, "members": mem}


def save_day(date: str, d: dict) -> Path:
    out = SCENE_DIR / date
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "points.npy", d["points"])
    for name in ("flights", "scenes", "members"):
        d[name].to_parquet(out / f"{name}.parquet", index=False)
    return out


@dataclass
class Day:
    date: str
    points: np.ndarray
    flights: pd.DataFrame
    scenes: pd.DataFrame
    members: pd.DataFrame


def load_day(date: str) -> Day:
    p = SCENE_DIR / date
    return Day(date, np.load(p / "points.npy", mmap_mode="r"),
               *(pd.read_parquet(p / f"{n}.parquet") for n in ("flights", "scenes", "members")))


def get_scene(day: Day, i: int) -> dict:
    """The i-th scene. obs (N, 21, F), fut (N, 20, F); steps after the future ends are NaN.

    Row order of `aircraft` is AC1..ACN. land_in_s / end_in_s are seconds relative to t0.
    runway, gateway, stream and land_in_s are for answer generation, not model input.
    """
    s = day.scenes.iloc[i]
    m = day.members.iloc[s.m0: s.m0 + s.n_ac]
    fl = day.flights.iloc[m.fi.to_numpy()].reset_index(drop=True)

    steps = np.arange(OBS_STEPS + FUT_STEPS + 1)
    r0, k0, n = fl.r0.to_numpy(), fl.k0.to_numpy(), fl.n.to_numpy()
    off = (s.k - OBS_STEPS - k0)[:, None] + steps                # position within the flight
    valid = off < n[:, None]
    X = np.asarray(day.points)[r0[:, None] + np.minimum(off, n[:, None] - 1)]
    X[~valid] = np.nan

    ac = fl.drop(columns=["r0", "k0", "n"])
    ac.insert(0, "ac", m.ac.to_numpy())
    ac["land_in_s"] = ac.t_land - s.t0
    ac["end_in_s"] = ac.t_end - s.t0
    ac["fut_len"] = valid[:, OBS_STEPS + 1:].sum(1)
    return {"scene_id": s.scene_id, "t0": int(s.t0), "t0_utc": s.t0_utc,
            "obs": X[:, :OBS_STEPS + 1], "fut": X[:, OBS_STEPS + 1:],
            "aircraft": ac.drop(columns=["t_land", "t_end"])}


def all_dates() -> list[str]:
    days = pd.date_range(FIRST_DATE, LAST_DATE).strftime("%Y-%m-%d")
    return [d for d in days if d not in EXCLUDE_DATES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", action="append", help="local date YYYY-MM-DD (repeatable)")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    dates = all_dates() if a.all else (a.date or [])
    for date in dates:
        try:
            d = build_day(date)
        except FileNotFoundError as e:
            print(f"{date}  skipped — {e}")
            continue
        out = save_day(date, d)
        n = d["scenes"].n_ac
        print(f"{date}  scene {len(n):,}  flights {len(d['flights']):,}  "
              f"N mean {n.mean():.1f} median {n.median():.0f} max {n.max()}  → {out}")


if __name__ == "__main__":
    main()
