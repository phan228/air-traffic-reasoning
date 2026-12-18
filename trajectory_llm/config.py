"""Data paths and scene window settings, kept in one place."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# --- Source data (multiairport-dit-merged: 2025-01-01 ~ 2026-08-31) -----
# The 2026 tracks and flight metadata are identical to ~/multiairport-dit, which the QA datasets
# (aug_*) were built from; merged adds 2025 for encoder pretraining.
SRC_DIR = Path(os.environ.get("TRACKS_SRC", "data/tracks_src"))  # processed ADS-B tracks (see README)
TRACKS_DIR = SRC_DIR / "tracks"                       # 6 s grid, daily files after post-processing and threshold trimming
FLIGHTS_META = SRC_DIR / "flights_meta.parquet"       # side, airport, runway, gateway, stream
THRESHOLDS = SRC_DIR / "threshold_crossings.csv"      # landing threshold crossing times
RUNWAYS = SRC_DIR / "runways.csv"                     # runway end coordinates and true headings

OUT_DIR = Path(__file__).resolve().parent / "data"

# --- geometry (same values as multiairport-dit/geo.py) -----------------
CENTER = (40.703335, -73.939981)                      # unit-sphere vector mean of the three airports' ARPs
RADIUS_NM = 60.0
AIRPORTS: dict[str, tuple[float, float]] = {
    "KJFK": (40.63992778, -73.77869167),
    "KLGA": (40.77724167, -73.87260556),
    "KEWR": (40.69247778, -74.16868611),
}

# --- scene window -------------------------------------------------------
GRID_S = 6
OBS_STEPS = 20        # 2 min observed. 21 points including t0
FUT_STEPS = 20        # 2 min future. 20 points starting after t0
STRIDE_STEPS = 5      # 30 s
LOCAL_TZ = "America/New_York"

# Scenes are built per local date. Local midnight has almost no traffic, so little is lost by cutting at
# the date boundary, and the same unit is used when splitting train/val/test by date.
#
# Days with poor reception, where aircraft drop out of scenes, are excluded (multiairport-dit/PIPELINE.md
# "Known limitations"). 1/25, 1/26, 2/23 and 2/24 are kept: those are storm cancellations, not reception problems.
EXCLUDE_DATES = {
    *pd.date_range("2026-01-01", "2026-01-12").strftime("%Y-%m-%d"),   # no flight list for 1/2, 1/3; poor reception 1/4~1/12
    "2026-01-24",                                                      # 0 raw state vectors
    "2026-07-18",                                                      # half the usual flight count (1,335 flights), cause unknown
}
FIRST_DATE, LAST_DATE = "2025-01-01", "2026-08-31"

# --- fact category thresholds (provisional: finalize after looking at distributions) ---
# (lo, hi) pairs. |value| < lo means "none", |value| > hi means "present"; in between no category is
# assigned and no question is asked about that item. Labels near the boundary are ambiguous even to people.
VERT_FPM = (200, 500)       # last-30 s mean climb rate → level / climbing·descending
TURN_DEG = (3, 10)          # last-30 s track change → straight / left·right
SPEED_KT = (3, 8)           # last-30 s GS change → constant / accelerating·decelerating
RANGE_KT = (10, 30)         # pair range rate → steady / converging·diverging
FUT_TURN_DEG = (5, 15)      # max deviation from the t0 track over the future 2 min
FUT_SPEED_KT = (4, 10)      # GS change over the future 2 min
TURN_STEP_DEG = 5           # track change per 6 s. Used to detect when a turn starts
PROX_NM, PROX_FT = 3.0, 1000
# final alignment: within 6 NM before the threshold, within 0.6 NM of the centerline, track within 15°, not far above a 3° glide path
FINAL_MAX_NM, FINAL_CROSS_NM, FINAL_TRK_DEG = 6.0, 0.6, 15.0   # beyond 6 NM, turns to other runways mix in (LGA 13/22)
CPA_HORIZON_S = 300         # horizon for the E1 constant-velocity extrapolated CPA

# --- units ---------------------------------------------------------------
M_TO_FT = 3.280839895
MS_TO_KT = 1.943844492
MS_TO_FPM = 196.8503937
