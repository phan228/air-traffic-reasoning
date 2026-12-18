"""scene → fact table. Observed (obs) and future (fut) values are kept apart from the start.

  obs  values computed only from the model input (the 2 min observed window). The only values the teacher LLM
       may cite as evidence. The constant-velocity extrapolated CPA for E1 (hypothetical) questions is computed
       from observation only, so it lives here too.
  fut  values from the future 2 min trajectory and whole-flight labels (gateway, stream, landing time).
       Used only to build answers. An explanation that cites these values is an unsupported explanation.

The same fut computation also runs on the constant-velocity extrapolated future (`cv_future`). If the answer
from the true future equals the answer from the extrapolation, the question is kinematic; otherwise procedural.

If a category column (vstate etc.) is None, the value lies between the thresholds and no question is asked about that item.

The model input is only x, y, z (altitude). So GS, track and climb rate are not ADS-B measurements but
values recomputed from x, y, z (`kinematics`). The answer has to come from the input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (CPA_HORIZON_S, FINAL_CROSS_NM, FINAL_MAX_NM, FINAL_TRK_DEG, FUT_SPEED_KT,
                    FUT_STEPS, FUT_TURN_DEG, GRID_S, OBS_STEPS, PROX_FT, PROX_NM, RANGE_KT,
                    SPEED_KT, TURN_DEG, TURN_STEP_DEG, VERT_FPM)
from geo import APT_XY, RWY_ENDS, centerline

X, Y, ALT, GS, TRK, VR = range(6)
T0 = OBS_STEPS                       # position of t0 within obs
CUR = slice(T0 - 5, T0 + 1)          # "current" = last 30 s (6 points)
AGO = slice(T0 - 15, T0 - 9)         # the 30 s one minute earlier (t0-90 ~ t0-60)
LAG = 2                              # 12 s difference. A 6 s step turns 25 ft altitude steps into ±250 fpm noise


def kinematics(P):
    """Recompute GS, track and climb rate from x, y, alt of (N, T, ≥3) and return (N, T, 6).

    Each value uses only that time and the point LAG steps earlier (backward difference), so the value at t0 does
    not mix in the future. The first LAG steps are filled with forward differences in the same window. NaN tails stay NaN.
    """
    P = np.asarray(P, np.float64)[..., :3]
    d = np.full(P.shape, np.nan)
    d[:, LAG:] = P[:, LAG:] - P[:, :-LAG]
    d[:, :LAG] = d[:, LAG:2 * LAG]
    dt = LAG * GRID_S
    vx, vy = d[..., X] / dt * 3600, d[..., Y] / dt * 3600          # kt
    out = np.empty(P.shape[:2] + (6,))
    out[..., :3] = P
    out[..., GS] = np.hypot(vx, vy)
    out[..., TRK] = np.degrees(np.arctan2(vx, vy)) % 360
    out[..., VR] = d[..., ALT] / dt * 60                            # fpm
    return out


def from_xyz(sc) -> dict:
    """Convert the scene obs/fut into the 6 columns recomputed from x, y, z.

    obs uses only points inside the observed window. fut is differenced on from the end of the observation.
    """
    full = kinematics(np.concatenate([sc["obs"], sc["fut"]], 1))
    return {**sc, "obs": kinematics(sc["obs"]), "fut": full[:, OBS_STEPS + 1:]}


def unwrap_deg(a):
    """Unwraps the leading part as is, even with a NaN tail."""
    return np.degrees(np.unwrap(np.radians(a), axis=-1))


def slope(y):
    """Least-squares slope along the last axis [unit/s]."""
    t = np.arange(y.shape[-1]) * GRID_S
    t = t - t.mean()
    return ((y - y.mean(-1, keepdims=True)) * t).sum(-1) / (t ** 2).sum()


def bearing(dx, dy):
    """North 0°, clockwise."""
    return np.degrees(np.arctan2(dx, dy)) % 360


def velocity(gs_kt, trk_deg):
    """(N, 2) [NM/s]."""
    r = np.radians(trk_deg)
    return np.column_stack([np.sin(r), np.cos(r)]) * (np.asarray(gs_kt)[:, None] / 3600)


def classify(v, band, neg, zero, pos):
    lo, hi = band
    v = np.asarray(v, float)
    out = np.full(v.shape, None, dtype=object)
    out[np.abs(v) < lo] = zero
    out[v > hi] = pos
    out[v < -hi] = neg
    return out


def trailing_run(mask):
    """Per row, number of consecutive True values from the end."""
    return np.cumprod(mask[:, ::-1], axis=1).sum(1)


def seg_speed(O, a, b):
    """Mean ground speed [kt] between observed steps b → a, measured from the position difference."""
    return np.hypot(O[:, a, X] - O[:, b, X], O[:, a, Y] - O[:, b, Y]) / ((a - b) * GRID_S) * 3600


def current_states(O):
    """Observation after kinematics (N, 21, 6) → (30 s mean climb rate [fpm], 30 s mean speed change [kt],
    vstate, sstate). Kept in one place so QA answers and encoder classification labels use the same criteria.

    Acceleration is judged by comparing 30 s window mean speeds. 12 s differenced GS wobbles by a few kt per point,
    so as a slope the noise crosses the threshold (the accel/decel share inflated from 31 % → 47 %).
    """
    vr = O[:, CUR, VR].mean(1)
    dgs = seg_speed(O, T0, T0 - 5) - seg_speed(O, T0 - 5, T0 - 10)
    return (vr, dgs, classify(vr, VERT_FPM, "descending", "level", "climbing"),
            classify(dgs, SPEED_KT, "decelerating", "constant", "accelerating"))


# --- observed -----------------------------------------------------------

def ac_obs(sc) -> pd.DataFrame:
    O, a = sc["obs"], sc["aircraft"]
    n = len(O)
    trk = unwrap_deg(O[..., TRK])
    f = pd.DataFrame({"ac": a.ac.to_numpy(), "side": a.side.to_numpy(),
                      "airport": a.airport.to_numpy()})
    # The arrival runway is known on entering the airspace, so it is an input. The departure runway is left out.
    f["runway"] = np.where(f.side == "arr", a.runway.to_numpy(), None)
    f["x"], f["y"] = O[:, T0, X], O[:, T0, Y]
    f["alt"], f["gs"], f["trk"] = O[:, T0, ALT], O[:, T0, GS], O[:, T0, TRK]
    f["vr"], f["dgs30"], f["vstate"], f["sstate"] = current_states(O)
    f["vr_ago"] = O[:, AGO, VR].mean(1)
    f["gs_avg30"], f["gs_avg30_prev"] = seg_speed(O, T0, T0 - 5), seg_speed(O, T0 - 5, T0 - 10)
    f["dtrk30"] = trk[:, T0] - trk[:, T0 - 5]
    f["alt0"], f["gs0"], f["trk0"] = O[:, 0, ALT], O[:, 0, GS], O[:, 0, TRK]
    f["x0"], f["y0"] = O[:, 0, X], O[:, 0, Y]
    for lag, k in ((30, T0 - 5), (60, T0 - 10)):                    # snapshots for explanation evidence
        f[f"alt_m{lag}"], f[f"gs_m{lag}"], f[f"trk_m{lag}"] = O[:, k, ALT], O[:, k, GS], O[:, k, TRK]
        f[f"x_m{lag}"], f[f"y_m{lag}"] = O[:, k, X], O[:, k, Y]
    f["dalt120"] = f.alt - f.alt0
    f["dgs120"] = f.gs - f.gs0
    f["dtrk120"] = trk[:, T0] - trk[:, 0]
    f["tstate"] = classify(f.dtrk30, TURN_DEG, "left", "straight", "right")

    apt = np.stack([APT_XY[p] for p in f.airport])
    dx, dy = f.x.to_numpy() - apt[:, 0], f.y.to_numpy() - apt[:, 1]
    f["apt_dist"], f["apt_brg"] = np.hypot(dx, dy), bearing(dx, dy)
    for p, (ax, ay) in APT_XY.items():
        f[f"dist_{p}"] = np.hypot(f.x - ax, f.y - ay)

    # final alignment: not the assigned runway (a future label) but which runway's extended centerline the current
    # position and track lie on. Collecting the aligned aircraft in a scene gives the "runway in use now" from observation.
    f["final_rwy"], f["final_dist"] = None, np.nan
    best = np.full(n, np.inf)
    for e in RWY_ENDS.itertuples():
        along, cross = centerline(e, f.x.to_numpy(), f.y.to_numpy())
        dtrk = np.abs((f.trk.to_numpy() - e.hdg + 180) % 360 - 180)
        ok = ((f.side == "arr") & (f.airport == e.airport)).to_numpy() \
            & (along > 0) & (along < FINAL_MAX_NM) & (cross < FINAL_CROSS_NM) \
            & (dtrk < FINAL_TRK_DEG) & (f.alt.to_numpy() < 330 * along + 1500) & (cross < best)
        best[ok] = cross[ok]
        f.loc[ok, "final_rwy"] = e.rwy
        f.loc[ok, "final_dist"] = along[ok]

    # Approach phase relative to the assigned runway (input). along = distance before the threshold, cross = offset
    # from the centerline, dtrk = track minus landing direction. Also checks whether it is closer to the centerline than 30 s ago.
    f["leg"], f["rw_along"], f["rw_cross"], f["rw_dtrk"] = None, np.nan, np.nan, np.nan
    for (apt, rwy), idx in f[f.side == "arr"].groupby(["airport", "runway"]).groups.items():
        e = RWY_ENDS[(RWY_ENDS.airport == apt) & (RWY_ENDS.rwy == rwy)]
        if e.empty:
            continue
        e = e.iloc[0]
        rows = f.index.get_indexer(idx)
        along, cross = centerline(e, O[rows, T0, X], O[rows, T0, Y])
        _, cross30 = centerline(e, O[rows, T0 - 5, X], O[rows, T0 - 5, Y])
        dtrk = np.abs((O[rows, T0, TRK] - e.hdg + 180) % 360 - 180)
        closing = cross < cross30 - 0.1                                  # moving toward the centerline
        leg = np.select(
            [(along > 0) & (along < 15) & (cross < 1.0) & (dtrk < 20),
             (along > 0) & (along < 20) & (cross < 6) & (dtrk >= 20) & (dtrk <= 60) & closing,
             (along > -2) & (along < 15) & (cross >= 1) & (cross <= 12) & (dtrk > 60) & (dtrk < 120) & closing,
             (along > -5) & (along < 20) & (cross >= 1.5) & (cross <= 12) & (dtrk > 150)],
            ["final", "intercepting", "base", "downwind"], "")
        far = (f.apt_dist.to_numpy()[rows] > 20) & (leg == "")
        to_apt = np.abs(((f.apt_brg.to_numpy()[rows] + 180) % 360 - O[rows, T0, TRK] + 180) % 360 - 180) < 45
        leg = np.where(far & to_apt, "inbound", leg)
        f.loc[idx, "leg"] = np.where(leg == "", None, leg)
        f.loc[idx, "rw_along"], f.loc[idx, "rw_cross"], f.loc[idx, "rw_dtrk"] = along, cross, dtrk

    # Turn start: the start of the stretch, running up to t0, where track change per 6 s exceeds TURN_STEP_DEG.
    # NaN if it was already turning at the first observed point, since the start is unknown.
    run = trailing_run(np.abs(np.diff(trk, axis=1)) > TURN_STEP_DEG)
    f["turn_onset_s"] = np.where((run > 0) & (run < OBS_STEPS), run * GRID_S, np.nan)
    f["trk_turn_start"] = np.where(f.turn_onset_s.notna(), O[np.arange(n), T0 - run, TRK], np.nan)

    # Level-off: level now, but the observation held a climb/descent lasting 3 or more points.
    moving = np.abs(O[..., VR]) > VERT_FPM[1]
    sus = moving[:, 2:] & moving[:, 1:-1] & moving[:, :-2]
    end = sus.shape[1] - 1 - np.argmax(sus[:, ::-1], axis=1) + 2      # last moving point
    lev = (f.vstate == "level").to_numpy() & sus.any(1)
    f["leveled_off"] = lev
    f["leveloff_ago_s"] = np.where(lev, (T0 - end - 1) * GRID_S, np.nan)
    f["leveloff_from"] = np.where(lev, np.where(O[np.arange(n), end, VR] > 0,
                                                "climbing", "descending"), None)
    return f


def pair_obs(sc, ao) -> pd.DataFrame:
    O = sc["obs"]
    i, j = np.triu_indices(len(O), 1)
    d = np.hypot(O[i, :, X] - O[j, :, X], O[i, :, Y] - O[j, :, Y])          # (P, 21)
    dv = O[i, :, ALT] - O[j, :, ALT]
    ac = ao.ac.to_numpy()
    f = pd.DataFrame({"a": ac[i], "b": ac[j], "ia": i, "ib": j})
    f["d"], f["dv"] = d[:, T0], dv[:, T0]                                   # dv = a - b
    f["d_m30"], f["d_m60"], f["d_m120"] = d[:, T0 - 5], d[:, T0 - 10], d[:, 0]
    f["range_rate"] = slope(d[:, CUR]) * 3600                               # kt, + means moving apart
    f["rstate"] = classify(f.range_rate, RANGE_KT, "converging", "steady", "diverging")
    rel = np.abs((O[i, T0, TRK] - O[j, T0, TRK] + 180) % 360 - 180)
    f["rel_trk"] = rel
    f["dstate"] = pd.Series(None, index=f.index, dtype=object)
    f.loc[rel < 30, "dstate"] = "same"
    f.loc[rel > 150, "dstate"] = "opposite"
    f.loc[(rel > 60) & (rel < 120), "dstate"] = "crossing"

    # minimum horizontal distance, measured only over moments within 1,000 ft vertically
    dp = np.where(np.abs(dv) < PROX_FT, d, np.inf)
    f["dprox_obs"] = dp.min(1)
    f["tprox_obs"] = (dp.argmin(1) - T0) * GRID_S
    f["prox_obs"] = f.dprox_obs < PROX_NM
    # Arrival pairs landing on the same runway. Within 3 NM is normal for in-trail finals, so they are handled separately.
    rw, ap = ao.runway.to_numpy(), ao.airport.to_numpy()
    f["same_rwy_arr"] = pd.notna(rw[i]) & (rw[i] == rw[j]) & (ap[i] == ap[j])   # 22L exists at both JFK and EWR
    # Risk = ratio to the separation standard. If max(horizontal/3 NM, vertical/1,000 ft) < 1, both are inside the
    # standard (loss of separation).
    f["s_now"] = np.maximum(f.d / PROX_NM, np.abs(f.dv) / PROX_FT)

    # E1: if the current track, speed and climb rate are held, when and how close do they get
    v = velocity(O[:, T0, GS], O[:, T0, TRK])
    p = O[:, T0, :2]
    dpos, w = p[i] - p[j], v[i] - v[j]
    tc = np.clip(-(dpos * w).sum(1) / np.maximum((w * w).sum(1), 1e-12), 0, CPA_HORIZON_S)
    f["cv_cpa_t"] = tc
    f["cv_cpa_d"] = np.hypot(*(dpos + w * tc[:, None]).T)
    vr = ao.vr.to_numpy() / 60
    f["cv_cpa_dv"] = f.dv + (vr[i] - vr[j]) * tc
    return f


# --- future -------------------------------------------------------------

def cv_future(sc, ao, mask=True) -> np.ndarray:
    """Future that holds the t0 track, GS and last-30 s climb rate constant.

    mask=True blanks the same steps as the true future (for the kinematic/procedural tag, which knows the landing time).
    Questions answered from observation only ('if it keeps going') use mask=False. The landing time is future information.
    """
    O, F = sc["obs"], sc["fut"]
    t = np.arange(1, FUT_STEPS + 1) * GRID_S
    v = velocity(O[:, T0, GS], O[:, T0, TRK])
    vr = ao.vr.to_numpy()
    C = np.empty_like(F)
    C[..., X] = O[:, T0, X, None] + v[:, :1] * t
    C[..., Y] = O[:, T0, Y, None] + v[:, 1:] * t
    C[..., ALT] = O[:, T0, ALT, None] + vr[:, None] / 60 * t
    C[..., GS] = O[:, T0, GS, None]
    C[..., TRK] = O[:, T0, TRK, None]
    C[..., VR] = vr[:, None]
    if mask:
        C[np.isnan(F[..., X])] = np.nan
    return C


def ac_fut(sc, ao, F=None) -> pd.DataFrame:
    O, a = sc["obs"], sc["aircraft"]
    F = sc["fut"] if F is None else F
    n = len(O)
    idx = np.arange(n)
    valid = ~np.isnan(F[..., X])
    L = valid.sum(1)
    last = np.maximum(L - 1, 0)
    has = L > 0

    trk = unwrap_deg(np.concatenate([O[..., TRK], F[..., TRK]], 1))[:, T0:]     # t0 plus 20 future points
    dev = trk[:, 1:] - trk[:, :1]
    imax = np.where(valid, np.abs(dev), -1).argmax(1)
    started = valid & (np.abs(dev) > FUT_TURN_DEG[0])

    f = pd.DataFrame({"ac": ao.ac.to_numpy(), "fut_len": L, "full": L == FUT_STEPS})
    f["turn_dev"] = np.where(has, dev[idx, imax], np.nan)
    f["turn_start_s"] = np.where(started.any(1), (started.argmax(1) + 1) * GRID_S, np.nan)
    f["fturn"] = classify(f.turn_dev, FUT_TURN_DEG, "left", "none", "right")
    for name, k in (("x_end", X), ("y_end", Y), ("alt_end", ALT), ("gs_end", GS)):
        f[name] = np.where(has, F[idx, last, k], np.nan)
    f["trk_end"] = np.where(has, trk[idx, last + 1], np.nan)
    f["alt_2min"] = np.where(f.full, F[:, -1, ALT], np.nan)
    tail = valid & (np.arange(FUT_STEPS) >= (L - 6)[:, None])
    with np.errstate(invalid="ignore"):
        f["vr_end"] = np.nansum(np.where(tail, F[..., VR], 0), 1) / np.maximum(tail.sum(1), 1)
    f.loc[L < 6, "vr_end"] = np.nan
    f["fvstate"] = classify(f.vr_end, VERT_FPM, "descending", "level", "climbing")
    f["dgs_fut"] = f.gs_end - ao.gs.to_numpy()
    f["fsstate"] = classify(np.where(f.full, f.dgs_fut, np.nan), FUT_SPEED_KT,
                            "slow down", "keep", "speed up")

    # labels (outside the model input, from whole-flight data)
    arr = (a.side == "arr").to_numpy()
    f["ends_2min"] = ~f.full                     # arrivals land, departures leave the 60 NM area
    f["land_in_s"] = np.where(arr, a.land_in_s, np.nan)
    f["end_in_s"] = a.end_in_s.to_numpy()
    for c in ("gateway", "stream"):
        f[c] = a[c].to_numpy()
    return f


def pair_fut(sc, ao, af, F=None) -> pd.DataFrame:
    F = sc["fut"] if F is None else F
    i, j = np.triu_indices(len(F), 1)
    valid = ~np.isnan(F[..., X])
    both = valid[i] & valid[j]                                   # common stretch, continuous from the start of the future
    d = np.hypot(F[i, :, X] - F[j, :, X], F[i, :, Y] - F[j, :, Y])
    dv = F[i, :, ALT] - F[j, :, ALT]
    ac = ao.ac.to_numpy()
    f = pd.DataFrame({"a": ac[i], "b": ac[j], "ia": i, "ib": j})
    nc = both.sum(1)
    f["n_common"] = nc
    dd = np.where(both, d, np.inf)
    f["d_min_fut"] = np.where(nc > 0, dd.min(1), np.nan)
    f["t_min_fut"] = (dd.argmin(1) + 1) * GRID_S
    lc = np.maximum(nc - 1, 0)
    f["d_end"] = np.where(nc > 0, d[np.arange(len(i)), lc], np.nan)
    f["dv_end"] = np.where(nc > 0, dv[np.arange(len(i)), lc], np.nan)
    dp = np.where(both & (np.abs(dv) < PROX_FT), d, np.inf)
    f["dprox_fut"] = dp.min(1)
    f["tprox_fut"] = (dp.argmin(1) + 1) * GRID_S
    f["prox_fut"] = f.dprox_fut < PROX_NM
    s = np.where(both, np.maximum(d / PROX_NM, np.abs(dv) / PROX_FT), np.inf)       # relative to the separation standard
    k, rows = s.argmin(1), np.arange(len(i))
    f["s_min"] = np.where(nc > 0, s.min(1), np.nan)
    f["t_s_min"] = (k + 1) * GRID_S
    f["d_s_min"], f["dv_s_min"] = d[rows, k], dv[rows, k]
    return f


def scene_facts(sc) -> dict[str, pd.DataFrame]:
    sc = from_xyz(sc)
    ao = ac_obs(sc)
    po = pair_obs(sc, ao)
    C = cv_future(sc, ao)
    af, afc = ac_fut(sc, ao), ac_fut(sc, ao, C)
    return {"ac_obs": ao, "pair_obs": po,
            "ac_fut": af, "pair_fut": pair_fut(sc, ao, af),
            "ac_fut_cv": afc, "pair_fut_cv": pair_fut(sc, ao, afc, C),
            # 'if it keeps going' pair risk computed from observation only (R2, C-3). The actual landing time is unknown.
            "pair_cv_free": pair_fut(sc, ao, None, cv_future(sc, ao, mask=False))}
