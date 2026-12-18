"""scene + fact → rule-based QA.

One generator function per question type. Each picks one random target (aircraft or pair) in the scene
that meets its condition and builds 1 question. If nothing meets the condition it returns None, and that
type is skipped for this scene. Categorical types pick the category first, then a target in it, to balance categories.

Each type picks one of 3~5 question templates so the phrasing does not settle into one style. The answer is
one sentence with the correct answer, plus one evidence sentence when the observation supports it:
  "AC3 is descending through 5,000 ft at about 1,200 fpm. Its altitude went from
   5,600 ft to 5,000 ft over the last 30 seconds."
The evidence sentence uses observed facts only; future questions get none. Wider variety and reasoning
explanations are left to the next stage (teacher LLM).

QA record
  type, question, answer
  value      structured answer for evaluation. Scored regardless of phrasing
  refs       AC numbers mentioned
  future     whether the answer comes from the future 2 min trajectory or from whole-flight labels
  cv_match   (future questions) whether the answer from the constant-velocity extrapolated future matches the
             actual one. True means kinematic, False means procedural. None for questions that extrapolation cannot define
  evidence   {"obs": …, "fut": …} evidence values for the mentioned ACs and pairs. The teacher may cite only
             obs in explanations; fut is for checking the answer

    python qa.py --date 2026-08-01 --scene 1700
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from facts import classify, scene_facts
from geo import RWY_ENDS
from scenes import OUT_DIR, get_scene, load_day

APT = {"KJFK": "JFK", "KLGA": "LGA", "KEWR": "EWR"}
DIRS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
RWY_HDG = {(r.airport, r.rwy): r.hdg for r in RWY_ENDS.itertuples()}       # landing direction (true north)


# --- sentence fragments ----------------------------------------------------

def ft(v): return f"{int(round(v / 100.0)) * 100:,} ft"
def fpm(v): return f"{int(round(abs(v) / 100.0)) * 100:,} fpm"
def kt(v): return f"{v:.0f} kt"
def nm(v): return f"{v:.1f} NM"
def trk(v): return f"{v % 360:03.0f}°"
def compass(b): return DIRS[int(((b % 360) + 22.5) // 45) % 8]
def ac(n): return f"AC{n}"
def acs(ns): return ", ".join(ac(n) for n in ns)


def dur(s):
    s = int(round(s))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


def role(r):
    if r.side == "arr":
        return f"{APT[r.airport]} arrival (runway {r.runway})"
    return f"{APT[r.airport]} departure"


def above(dv, a, b):
    if abs(dv) < 100:
        return f"{a} and {b} are at about the same altitude"
    return f"{a} is {ft(abs(dv))} {'above' if dv > 0 else 'below'} {b}"


class Ctx:
    def __init__(self, day, i, seed=0):
        self.day = day
        self.sc = get_scene(day, i)
        F = scene_facts(self.sc)
        self.ao = F["ac_obs"].set_index("ac", drop=False)
        self.af = F["ac_fut"].set_index("ac", drop=False)
        self.afc = F["ac_fut_cv"].set_index("ac", drop=False)
        self.po, self.pf, self.pfc = F["pair_obs"], F["pair_fut"], F["pair_fut_cv"]
        self.pcf = F["pair_cv_free"]                 # 'if it keeps going' from observation only (landing time unknown)
        self.n = len(self.ao)
        self.rng = np.random.default_rng(seed)

    def choice(self, seq):
        seq = list(seq)
        return seq[self.rng.integers(len(seq))] if seq else None

    def pick_class(self, s: pd.Series):
        """Pick the category first, then a target in it. Returns (index, category)."""
        s = s.dropna()
        if s.empty:
            return None, None
        cls = self.choice(sorted(s.unique()))
        return self.choice(s.index[s == cls]), cls

    def landing_order(self) -> dict:
        """For each arrival in the scene, the landing right before it on the same runway {k: (j, landing time gap s)}.

        The preceding landing is searched over all flights, including flights outside the scene. Outside the scene, j = None.
        """
        if not hasattr(self, "_lo"):
            fl = self.day.flights
            arr = fl[fl.side == "arr"]
            ids = self.sc["aircraft"].set_index("ac").flight_id
            inv = {v: int(k) for k, v in ids.items()}
            self._lo = {}
            for k in self.ao.index[self.ao.side == "arr"]:
                me = arr[arr.flight_id == ids[k]].iloc[0]
                ahead = arr[(arr.airport == me.airport) & (arr.runway == me.runway) & (arr.t_land < me.t_land)]
                if len(ahead):
                    lead = ahead.loc[ahead.t_land.idxmax()]
                    self._lo[int(k)] = (inv.get(lead.flight_id), me.t_land - lead.t_land)
        return self._lo

    def near_pairs(self, d=15.0):
        return self.po[self.po.d < d]

    def risk_pairs(self) -> pd.Series:
        """Target pairs for risk questions. Excludes in-trail arrivals to the same runway (within 3 NM is normal)."""
        return ~self.po.same_rwy_arr

    def pair(self, a, b):
        """Row index of pair (a, b) in pair_obs. The table only holds a < b."""
        lo, hi = min(a, b), max(a, b)
        return self.po.index[(self.po.a == lo) & (self.po.b == hi)][0]


def rec(c, type_, qs, full, value, refs, why=None, future=False, cv_match=None, pairs=(), scene=False):
    return {"type": type_, "bucket": BUCKET[type_],
            "question": c.choice(qs) if isinstance(qs, list) else qs,
            "answer": f"{full} {why}" if why else full, "value": value,
            "refs": [int(r) for r in refs], "future": future,
            "cv_match": None if cv_match is None else bool(cv_match),
            "evidence": evidence(c, refs, pairs, future, scene)}


def join_and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def extreme(s: pd.Series, largest: bool, margin: float):
    """Only when the gap between 1st and 2nd is at least margin: (1st index, value, 2nd index, value)."""
    s = s.dropna().sort_values(ascending=not largest)
    if len(s) < 2 or abs(s.iloc[0] - s.iloc[1]) < margin:
        return None
    return s.index[0], s.iloc[0], s.index[1], s.iloc[1]


# --- evidence (for the teacher) ----------------------------------------------

def _num(v, nd=0):
    if v is None or pd.isna(v):
        return None
    return round(float(v), nd) if nd else int(round(float(v)))


def _cat(v):
    """pandas 3 leaves empty categories as NaN. Convert to null for JSON."""
    return None if v is None or pd.isna(v) else v


def ac_evidence(c, k):
    o = c.ao.loc[k]
    xy = lambda x, y: [_num(x, 1), _num(y, 1)]
    e = {"ac": ac(k), "role": role(o),
         "xy_nm": {"-120s": xy(o.x0, o.y0), "-60s": xy(o.x_m60, o.y_m60), "-30s": xy(o.x_m30, o.y_m30),
                   "now": xy(o.x, o.y)},
         "alt_ft": {"-120s": _num(o.alt0), "-60s": _num(o.alt_m60), "-30s": _num(o.alt_m30), "now": _num(o.alt)},
         "gs_kt": {"-120s": _num(o.gs0), "-60s": _num(o.gs_m60), "-30s": _num(o.gs_m30), "now": _num(o.gs)},
         "track_deg": {"-120s": _num(o.trk0), "-60s": _num(o.trk_m60), "-30s": _num(o.trk_m30), "now": _num(o.trk)},
         "vertical_rate_fpm": _num(o.vr), "vertical_state": _cat(o.vstate),
         "speed_state": _cat(o.sstate), "turn_state": _cat(o.tstate),
         "position": f"{o.apt_dist:.1f} NM {compass(o.apt_brg)} of {APT[o.airport]}"}
    if pd.notna(o.final_rwy):
        e["on_final"] = f"runway {o.final_rwy}, {o.final_dist:.1f} NM out"
    if pd.notna(o.turn_onset_s):
        e["turn_started_s_ago"] = _num(o.turn_onset_s)
    if o.leveled_off:
        e["leveled_off_s_ago"] = _num(o.leveloff_ago_s)
    return e


def ac_fut_evidence(c, k):
    r = c.af.loc[k]
    e = {"ac": ac(k), "alt_in_2min_ft": _num(r.alt_2min), "gs_at_end_kt": _num(r.gs_end),
         "max_track_change_deg": _num(r.turn_dev), "turn_starts_in_s": _num(r.turn_start_s),
         "track_at_end_deg": _num(r.trk_end % 360)}
    if pd.notna(r.land_in_s):
        e["lands_in_s"] = _num(r.land_in_s)
    elif not r.full:
        e["leaves_area_in_s"] = _num(r.end_in_s)
    if c.ao.loc[k].side == "dep":
        e["departure_gateway"] = _cat(r.gateway)
    return {k2: v for k2, v in e.items() if v is not None}


def pair_evidence(c, i):
    p = c.po.loc[i]
    return {"pair": f"{ac(p.a)}-{ac(p.b)}",
            "distance_nm": {"-120s": _num(p.d_m120, 1), "-60s": _num(p.d_m60, 1),
                            "-30s": _num(p.d_m30, 1), "now": _num(p.d, 1)},
            "vertical_sep_ft": f"{ac(p.a)} minus {ac(p.b)} = {_num(p.dv)}",
            "closure_rate_kt": _num(-p.range_rate), "track_difference_deg": _num(p.rel_trk),
            "if_unchanged_cpa": {"distance_nm": _num(p.cv_cpa_d, 1), "in_s": _num(p.cv_cpa_t),
                                 "vertical_sep_ft": _num(abs(p.cv_cpa_dv))}}


def pair_fut_evidence(c, i):
    r = c.pf.loc[i]
    return {"pair": f"{ac(r.a)}-{ac(r.b)}", "min_distance_nm": _num(r.d_min_fut, 1),
            "min_in_s": _num(r.t_min_fut), "distance_at_end_nm": _num(r.d_end, 1),
            "least_separation": {"distance_nm": _num(r.d_s_min, 1), "vertical_sep_ft": _num(abs(r.dv_s_min)),
                                 "in_s": _num(r.t_s_min)}}


# --- scene summary (shared by the C, S, R types and their evidence) ---------

def arrival_runways(c) -> dict:
    """Arrival runways and aircraft counts per airport, collected from the assigned runways in the input."""
    arr = c.ao[c.ao.side == "arr"]
    return {APT[a]: g.runway.value_counts().sort_index().to_dict() for a, g in arr.groupby("airport")}


def watch_pairs(c, n=3) -> pd.DataFrame:
    """The closest pair now, relative to the separation standard."""
    return c.po[c.risk_pairs()].sort_values("s_now").head(n)


def sharp_turns(c, n=3, deg=20) -> pd.DataFrame:
    t = c.ao[c.ao.dtrk30.abs() >= deg]
    return t.loc[t.dtrk30.abs().sort_values(ascending=False).index].head(n)


def short_role(r):
    return f"{APT[r.airport]} {'arrival' if r.side == 'arr' else 'departure'}"


def scene_obs(c) -> dict:
    ao = c.ao
    fin = ao[ao.final_rwy.notna()].sort_values("final_dist")
    cvp = c.pcf[c.risk_pairs() & c.pcf.n_common.ge(3)].sort_values("s_min").head(2)
    return {
        "aircraft_count": c.n,
        "by_airport": {APT[a]: {"arrivals": int((g.side == "arr").sum()), "departures": int((g.side == "dep").sum())}
                       for a, g in ao.groupby("airport")},
        "arrival_runways": arrival_runways(c),
        "on_final": [{"ac": ac(r.ac), "runway": f"{APT[r.airport]} {r.final_rwy}", "dist_nm": _num(r.final_dist, 1)}
                     for r in fin.itertuples()],
        "closest_pairs_now": [{"pair": f"{ac(r.a)}-{ac(r.b)}", "distance_nm": _num(r.d, 1),
                               "vertical_sep_ft": _num(abs(r.dv)), "trend": _cat(r.rstate)}
                              for r in watch_pairs(c).itertuples()],
        "if_unchanged_closest": [{"pair": f"{ac(r.a)}-{ac(r.b)}", "distance_nm": _num(r.d_s_min, 1),
                                  "vertical_sep_ft": _num(abs(r.dv_s_min)), "in_s": _num(r.t_s_min)}
                                 for r in cvp.itertuples()],
        "sharp_turns": [{"ac": ac(r.ac), "direction": "right" if r.dtrk30 > 0 else "left",
                         "deg_last_30s": _num(abs(r.dtrk30))} for r in sharp_turns(c).itertuples()],
    }


def scene_fut(c) -> dict:
    af, ao = c.af, c.ao
    land = af[af.land_in_s <= 120].sort_values("land_in_s")
    ex = af[(ao.side == "dep") & ~af.full]
    big = af[af.turn_dev.abs() >= 45]
    big = big.loc[big.turn_dev.abs().sort_values(ascending=False).index].head(3)
    cp = c.pf[c.risk_pairs() & c.pf.n_common.ge(3)].sort_values("s_min").head(3)
    return {
        "landings": [{"ac": ac(r.ac), "runway": f"{APT[ao.loc[r.ac].airport]} {ao.loc[r.ac].runway}",
                      "in_s": _num(r.land_in_s)} for r in land.itertuples()],
        "leaving_area": [{"ac": ac(r.ac), "in_s": _num(r.end_in_s)} for r in ex.itertuples()],
        "big_turns": [{"ac": ac(r.ac), "direction": "right" if r.turn_dev > 0 else "left",
                       "deg": _num(abs(r.turn_dev))} for r in big.itertuples()],
        "closest_pairs": [{"pair": f"{ac(r.a)}-{ac(r.b)}", "distance_nm": _num(r.d_s_min, 1),
                           "vertical_sep_ft": _num(abs(r.dv_s_min)), "in_s": _num(r.t_s_min)}
                          for r in cp.itertuples()],
    }


def evidence(c, refs, pairs, future, scene=False, cap=8):
    refs = list(dict.fromkeys(int(r) for r in refs))[:cap]
    pairs = list(pairs) or ([c.pair(*refs)] if len(refs) == 2 else [])
    out = {"obs": {"aircraft": [ac_evidence(c, k) for k in refs],
                   "pairs": [pair_evidence(c, i) for i in pairs[:cap]]}}
    if future:
        out["fut"] = {"aircraft": [ac_fut_evidence(c, k) for k in refs],
                      "pairs": [pair_fut_evidence(c, i) for i in pairs[:cap]]}
    if scene:                                    # scene overview and risk questions need the whole picture
        out["obs"]["scene"] = scene_obs(c)
        if future:
            out["fut"]["scene"] = scene_fut(c)
    return out


# --- A. observed window -------------------------------------------------

def a1_1(c):
    k, cls = c.pick_class(c.ao.vstate)
    if k is None:
        return None
    r, A = c.ao.loc[k], ac(k)
    qs = [f"Is {A} climbing, descending, or level?", f"What is {A}'s vertical state right now?",
          f"Is {A} going up, going down, or holding altitude?", f"Is {A} changing altitude?",
          f"Describe {A}'s current vertical motion."]
    full = (f"{A} is in level flight at {ft(r.alt)}." if cls == "level"
            else f"{A} is {cls} through {ft(r.alt)} at about {fpm(r.vr)}.")
    why = (f"Its altitude stayed near {ft(r.alt)} over the last 30 seconds." if cls == "level"
           else f"Its altitude went from {ft(r.alt_m30)} to {ft(r.alt)} over the last 30 seconds.")
    return rec(c, "A1-1", qs, full, cls, [k], why=why)


def a1_2(c):
    k, cls = c.pick_class(c.ao.sstate)
    if k is None:
        return None
    r, A = c.ao.loc[k], ac(k)
    qs = [f"Is {A} accelerating, decelerating, or holding its speed?", f"Is {A} speeding up or slowing down?",
          f"How is {A}'s ground speed changing?", f"Is {A}'s ground speed steady?"]
    full = (f"{A} is holding its ground speed at about {kt(r.gs)}." if cls == "constant"
            else f"{A} is {cls}; its ground speed is now {kt(r.gs)}.")
    why = (f"Its average ground speed was {kt(r.gs_avg30_prev)} over the previous 30 seconds and "
           f"{kt(r.gs_avg30)} over the last 30 seconds.")
    return rec(c, "A1-2", qs, full, cls, [k], why=why)


def a1_3(c):
    k, cls = c.pick_class(c.ao.tstate)
    if k is None:
        return None
    r, A = c.ao.loc[k], ac(k)
    qs = [f"Is {A} turning? If so, in which direction?", f"Is {A} flying straight or turning?",
          f"Which way, if any, is {A} turning?", f"Is {A} holding its track?"]
    full = (f"{A} is flying straight on track {trk(r.trk)}." if cls == "straight"
            else f"{A} is turning {cls}, now on track {trk(r.trk)}.")
    why = f"Its track changed from {trk(r.trk_m30)} to {trk(r.trk)} over the last 30 seconds."
    return rec(c, "A1-3", qs, full, cls, [k], why=why)


def a1_4(c):
    k = c.choice(c.ao.index)
    r, A = c.ao.loc[k], ac(k)
    qs = [f"What are {A}'s current altitude, ground speed, and track?",
          f"Give {A}'s present altitude, ground speed, and track.",
          f"Report {A}'s current altitude, speed, and track."]
    return rec(c, "A1-4", qs, f"{A} is at {ft(r.alt)}, {kt(r.gs)}, on track {trk(r.trk)}.",
               {"alt_ft": round(r.alt), "gs_kt": round(r.gs), "trk_deg": round(r.trk)}, [k])


def a1_5(c):
    k = c.choice(c.ao.index)
    r, A = c.ao.loc[k], ac(k)
    apt = APT[r.airport]
    which = f"its destination airport" if r.side == "arr" else "its departure airport"
    qs = [f"How far is {A} from {which}, and in which direction?", f"Where is {A} relative to {apt}?",
          f"What are {A}'s distance and direction from {apt}?"]
    pos = f"{nm(r.apt_dist)} {compass(r.apt_brg)} of {apt}"
    return rec(c, "A1-5", qs, f"{A} is {pos}.",
               {"dist_nm": round(r.apt_dist, 1), "dir": compass(r.apt_brg)}, [k])


def motion_parts(r):
    """Phrase for the (altitude, speed, track) change over the last 2 min."""
    v = (f"held about {ft(r.alt)}" if abs(r.dalt120) < 200
         else f"{'climbed' if r.dalt120 > 0 else 'descended'} from {ft(r.alt0)} to {ft(r.alt)}")
    s = (f"kept its ground speed near {kt(r.gs)}" if abs(r.dgs120) < 5
         else f"{'accelerated' if r.dgs120 > 0 else 'slowed'} from {kt(r.gs0)} to {kt(r.gs)}")
    t = (f"stayed on track {trk(r.trk)}" if abs(r.dtrk120) < 5
         else f"turned {'right' if r.dtrk120 > 0 else 'left'} from {trk(r.trk0)} to {trk(r.trk)}")
    return v, s, t


def describe_obs(r):
    v, s, t = motion_parts(r)
    out = (f"{ac(r.ac)}, a {role(r)}, {v}, {s}, and {t} over the past 2 minutes. "
           f"It is now {nm(r.apt_dist)} {compass(r.apt_brg)} of {APT[r.airport]}.")
    if pd.notna(r.final_rwy):
        out += f" It is established on final for runway {r.final_rwy}, {nm(r.final_dist)} out."
    return out


def summarize_ac(r):
    """One AC line for the summary baseline. Uses observed facts only (no future, no labels)."""
    vert = {"level": "level", "climbing": f"climbing {fpm(r.vr)}",
            "descending": f"descending {fpm(r.vr)}"}.get(r.vstate, f"vertical rate {r.vr:+.0f} fpm")
    v, s, t = motion_parts(r)
    out = (f"now {ft(r.alt)}, {kt(r.gs)}, track {trk(r.trk)}, {vert}; "
           f"past 2 min: {v}, {s}, {t}; {nm(r.apt_dist)} {compass(r.apt_brg)} of {APT[r.airport]}")
    if pd.notna(r.final_rwy):
        out += f"; on final runway {r.final_rwy}, {nm(r.final_dist)} out"
    return out + "."


def a1_7(c):
    k = c.choice(c.ao.index)
    A = ac(k)
    qs = [f"Describe {A}'s motion over the past 2 minutes.", f"What has {A} been doing for the last 2 minutes?",
          f"Summarize {A}'s recent flight path.", f"How has {A} moved during the last 2 minutes?"]
    return rec(c, "A1-7", qs, describe_obs(c.ao.loc[k]), None, [k])


def a2_1(c):
    ao = c.ao
    desc, clim = ao.vr.where(ao.vstate == "descending"), ao.vr.where(ao.vstate == "climbing")
    opts = [("descending most rapidly", desc, False, 150, lambda v: f"descending at {fpm(v)}"),
            ("climbing most rapidly", clim, True, 150, lambda v: f"climbing at {fpm(v)}"),
            ("highest", ao.alt, True, 300, ft), ("lowest", ao.alt, False, 300, ft),
            ("fastest", ao.gs, True, 10, kt), ("slowest", ao.gs, False, 10, kt)]
    opts = [(o, extreme(s, lg, m), f) for o, s, lg, m, f in opts]
    opts = [o for o in opts if o[1] is not None]
    if not opts:
        return None
    what, (k, v, k2, v2), f = c.choice(opts)
    qs = [f"Which aircraft is {what}?", f"Which aircraft in the scene is {what}?",
          f"Identify the aircraft that is {what}."]
    return rec(c, "A2-1", qs, f"{ac(k)}, {f(v)}.", int(k), [k, k2], why=f"The next is {ac(k2)} at {f(v2)}.")


def a2_2(c):
    ao = c.ao
    opts = []
    for apt in APT:
        a = APT[apt]
        arr = ao[(ao.airport == apt) & (ao.side == "arr")].alt
        dep = ao[(ao.airport == apt) & (ao.side == "dep")].alt
        if (e := extreme(arr, False, 300)):
            opts.append(([f"Among the {a} arrivals, which aircraft is lowest?",
                          f"Which {a} arrival is at the lowest altitude?",
                          f"Of the aircraft landing at {a}, which one is lowest?"], e))
        if (e := extreme(dep, True, 300)):
            opts.append(([f"Among the {a} departures, which aircraft is highest?",
                          f"Which {a} departure has climbed the highest?",
                          f"Of the aircraft departing {a}, which one is highest?"], e))
    if not opts:
        return None
    qs, (k, v, k2, v2) = c.choice(opts)
    return rec(c, "A2-2", qs, f"{ac(k)}, at {ft(v)}.", int(k), [k, k2], why=f"The next is {ac(k2)} at {ft(v2)}.")


def a2_3(c):
    ao = c.ao
    sign, thr = c.choice([1, -1]), c.choice([500, 1000, 2000])
    if (np.abs(ao.vr.abs() - thr) < 100).any():          # values near the threshold make the count ambiguous
        return None
    hit = ao.ac[ao.vr * sign > thr].tolist()
    verb = "climbing" if sign > 0 else "descending"
    qs = [f"How many aircraft are {verb} at more than {thr:,} fpm?",
          f"Count the aircraft {verb} faster than {thr:,} fpm.",
          f"How many aircraft have a {'climb' if sign > 0 else 'descent'} rate above {thr:,} fpm?"]
    full = f"{len(hit)}: {acs(hit)}." if hit else "None."
    why = ("Their rates: " + ", ".join(f"{ac(k)} {fpm(ao.loc[k].vr)}" for k in hit) + ".") if hit else None
    return rec(c, "A2-3", qs, full, len(hit), hit, why=why)


def a2_4(c):
    ao = c.ao
    if (np.abs(ao.dtrk30.abs() - 10) < 2).any():
        return None
    hit = ao[ao.dtrk30.abs() > 10]
    qs = ["Which aircraft have changed track by more than 10° in the last 30 seconds?",
          "List the aircraft whose track changed by over 10° during the last 30 seconds.",
          "Which aircraft turned more than 10° in the last 30 seconds?"]
    full = ("; ".join(f"{ac(r.ac)} ({'right' if r.dtrk30 > 0 else 'left'}, {abs(r.dtrk30):.0f}°)"
                      for r in hit.itertuples()) + ".") if len(hit) else "None."
    return rec(c, "A2-4", qs, full, hit.ac.tolist(), hit.ac.tolist())


def a3_1(c):
    p = c.near_pairs()
    if p.empty:
        return None
    i = c.choice(p.index)
    r = p.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = [f"What are the horizontal distance and vertical separation between {a} and {b}?",
          f"How far apart are {a} and {b}, horizontally and vertically?",
          f"What is the separation between {a} and {b}?"]
    return rec(c, "A3-1", qs, f"They are {nm(r.d)} apart horizontally; {above(r.dv, a, b)}.",
               {"d_nm": round(r.d, 1), "dv_ft": round(r.dv)}, [r.a, r.b],
               pairs=[i])


def a3_2(c):
    p = c.near_pairs()
    i, cls = c.pick_class(p.rstate)
    if i is None:
        return None
    r = p.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = [f"Are {a} and {b} converging or diverging?", f"Are {a} and {b} getting closer or moving apart?",
          f"Is the distance between {a} and {b} shrinking or growing?",
          f"How is the separation between {a} and {b} changing?"]
    full = (f"Neither; the distance between {a} and {b} is currently roughly constant at {nm(r.d)}."
            if cls == "steady"
            else f"They are currently {cls}; the distance is {'shrinking' if cls == 'converging' else 'growing'} "
                 f"at about {abs(r.range_rate):.0f} kt and is now {nm(r.d)}.")
    why = (f"The distance was {nm(r.d_m120)} two minutes ago, {nm(r.d_m30)} 30 seconds ago, "
           f"and is {nm(r.d)} now.")
    return rec(c, "A3-2", qs, full, cls, [r.a, r.b], why=why, pairs=[i])


def a3_3(c):
    k = c.choice(c.ao.index)
    p = c.po[(c.po.a == k) | (c.po.b == k)]
    s = pd.Series(p.d.to_numpy(), index=np.where(p.a == k, p.b, p.a))
    e = extreme(s, False, 0.5)
    if e is None:
        return None
    j, d, j2, d2 = e
    i = c.pair(k, j)
    dv = c.po.loc[i].dv * (1 if c.po.loc[i].a == j else -1)
    qs = [f"Which aircraft is closest to {ac(k)} horizontally?", f"What is {ac(k)}'s nearest neighbor?",
          f"Which aircraft is nearest to {ac(k)}?"]
    return rec(c, "A3-3", qs, f"{ac(j)}, {nm(d)} away; {above(dv, ac(j), ac(k))}.", int(j), [k, j],
               why=f"The next closest is {ac(j2)} at {nm(d2)}.", pairs=[i])


def a3_5(c):
    p = c.near_pairs()
    i, cls = c.pick_class(p.dstate)
    if i is None:
        return None
    r = p.loc[i]
    a, b = ac(r.a), ac(r.b)
    ta, tb = c.ao.loc[r.a].trk, c.ao.loc[r.b].trk
    word = {"same": "the same direction", "opposite": "opposite directions", "crossing": "crossing tracks"}[cls]
    qs = [f"Are {a} and {b} flying in the same direction, opposite directions, or crossing?",
          f"How do the tracks of {a} and {b} compare?",
          f"Are {a} and {b} on parallel, opposite, or crossing tracks?"]
    return rec(c, "A3-5", qs, f"{a} and {b} are on {word}: {trk(ta)} and {trk(tb)}.", cls, [r.a, r.b],
               why=f"Their tracks differ by {r.rel_trk:.0f}°.",
               pairs=[i])


def a3_6(c):
    qs = ["Did any two aircraft come within 3 NM horizontally and 1,000 ft vertically during the past 2 minutes?",
          "Has any pair of aircraft been within 3 NM and 1,000 ft of each other in the last 2 minutes?",
          "Were there any proximity events (under 3 NM and 1,000 ft) in the past 2 minutes?"]
    hit = c.po[c.po.prox_obs].sort_values("dprox_obs")
    if len(hit):
        lst = "; ".join(f"{ac(r.a)} and {ac(r.b)} ({nm(r.dprox_obs)}"
                        + (f", in trail to runway {c.ao.loc[r.a].runway}" if r.same_rwy_arr else "")
                        + ")" for r in hit.itertuples())
        return rec(c, "A3-6", qs, f"Yes: {lst}.", [[int(r.a), int(r.b)] for r in hit.itertuples()],
                   hit[["a", "b"]].to_numpy().ravel().tolist(),
                   pairs=hit.index[:8])
    fin = c.po[np.isfinite(c.po.dprox_obs)]
    if fin.empty:
        return rec(c, "A3-6", qs, "No.", [], [])
    i = fin.dprox_obs.idxmin()
    r = fin.loc[i]
    return rec(c, "A3-6", qs, "No.", [], [r.a, r.b], why=f"The closest such pair was {ac(r.a)} and {ac(r.b)} at {nm(r.dprox_obs)}.", pairs=[i])


def a4_1(c):
    s = c.ao[c.ao.turn_onset_s.notna() & c.ao.tstate.isin(["left", "right"])]
    if s.empty:
        return None
    r = s.loc[c.choice(s.index)]
    A = ac(r.ac)
    qs = [f"When did {A} start its current turn?", f"How long has {A} been turning?",
          f"How many seconds ago did {A} begin turning?"]
    return rec(c, "A4-1", qs, f"{A} started turning {r.tstate} about {dur(r.turn_onset_s)} ago.",
               r.turn_onset_s, [r.ac], why=f"Its track was {trk(r.trk_turn_start)} then and is {trk(r.trk)} now.")


def a4_2(c):
    ao = c.ao
    yes = ao[ao.leveled_off & (ao.leveloff_ago_s > 0)]
    no = ao[ao.vstate.isin(["climbing", "descending"]) & (ao.dalt120.abs() > 500)]
    pool = [x for x in (("yes", yes), ("no", no)) if len(x[1])]
    if not pool:
        return None
    ans, s = c.choice(pool)
    r = s.loc[c.choice(s.index)]
    A = ac(r.ac)
    qs = [f"Did {A} level off during the past 2 minutes? If so, at what altitude?",
          f"Has {A} leveled off recently?", f"Did {A} stop climbing or descending in the last 2 minutes?"]
    if ans == "yes":
        return rec(c, "A4-2", qs, f"Yes, {A} leveled off at about {ft(r.alt)} roughly "
                                  f"{dur(r.leveloff_ago_s)} ago after {r.leveloff_from}.", ans, [r.ac],
                   why=f"It was at {ft(r.alt0)} two minutes ago.")
    return rec(c, "A4-2", qs, f"No, {A} kept {r.vstate} throughout.", ans, [r.ac], why=f"It went from {ft(r.alt0)} to {ft(r.alt)} over the past 2 minutes.")


# --- B. future 2 min ---------------------------------------------------

def b1_1(c):
    k, cls = c.pick_class(c.af.fturn[c.ao.tstate == "straight"])
    if k is None:
        return None
    r, o, A = c.af.loc[k], c.ao.loc[k], ac(k)
    qs = [f"Will {A} turn in the next 2 minutes? If so, in which direction?",
          f"Is {A} likely to change its track in the next 2 minutes?",
          f"Over the next 2 minutes, will {A} keep its current track or turn?",
          f"Do you expect {A} to turn soon? Which way?"]
    if cls == "none":
        full = f"No, {A} will stay close to its current track {trk(o.trk)}."
    else:
        full = (f"Yes, {A} will turn {cls} by about {abs(r.turn_dev):.0f}°, starting in about "
                f"{dur(r.turn_start_s)}, to track {trk(o.trk + r.turn_dev)}.")
    return rec(c, "B1-1", qs, full, cls, [k], future=True,
               cv_match=c.afc.loc[k].fturn == cls)


def b1_2(c):
    k, cls = c.pick_class(c.af.fvstate[c.ao.vstate.isin(["climbing", "descending"])])
    if k is None:
        return None
    cur, r, A = c.ao.loc[k].vstate, c.af.loc[k], ac(k)
    qs = [f"{A} is {cur}. Over the next 2 minutes, will it keep {cur}, level off, or reverse?",
          f"Will {A} continue {cur} for the next 2 minutes?",
          f"What will {A}'s vertical profile look like over the next 2 minutes?"]
    if cls == cur:
        full, label = f"{A} will keep {cur}, reaching about {ft(r.alt_end)}.", "keep"
    elif cls == "level":
        full, label = f"{A} will level off at about {ft(r.alt_end)}.", "level off"
    else:
        full, label = f"{A} will reverse and start {cls}, ending near {ft(r.alt_end)}.", "reverse"
    return rec(c, "B1-2", qs, full, label, [k], future=True,
               cv_match=c.afc.loc[k].fvstate == cls)


def b1_3(c):
    s = c.af[c.af.full]
    if s.empty:
        return None
    k = c.choice(s.index)
    r, A = c.af.loc[k], ac(k)
    qs = [f"What will {A}'s altitude be in 2 minutes?", f"Predict {A}'s altitude 2 minutes from now.",
          f"At what altitude will {A} be in 2 minutes?"]
    return rec(c, "B1-3", qs, f"{A} will be at about {ft(r.alt_2min)} in 2 minutes.", round(r.alt_2min),
               [k], future=True,
               cv_match=abs(c.afc.loc[k].alt_2min - r.alt_2min) < 300)


def b1_4(c):
    s = c.af[(c.ao.side == "arr") & (c.ao.apt_dist < 20)]
    if s.empty:
        return None
    k, cls = c.pick_class(s.land_in_s.le(120).map({True: "yes", False: "no"}))
    r, o, A = c.af.loc[k], c.ao.loc[k], ac(k)
    qs = [f"Will {A} land within the next 2 minutes?", f"Is {A} going to touch down in the next 2 minutes?",
          f"Will {A} reach the runway within 2 minutes?"]
    if cls == "yes":
        full = f"Yes, {A} will land on runway {o.runway} at {APT[o.airport]} in about {dur(r.land_in_s)}."
    else:
        full = f"No, {A} will land in about {dur(r.land_in_s)}."
    return rec(c, "B1-4", qs, full, cls, [k], future=True)


def b1_5(c):
    o = c.ao
    s = c.af[(o.side == "dep") & (np.hypot(o.x, o.y) > 40)]
    if s.empty:
        return None
    k, cls = c.pick_class((~s.full).map({True: "yes", False: "no"}))
    r, A = c.af.loc[k], ac(k)
    qs = [f"Will {A} leave the 60 NM area within the next 2 minutes?",
          f"Will {A} cross the 60 NM boundary in the next 2 minutes?",
          f"Is {A} about to exit the 60 NM area?"]
    full = (f"Yes, {A} will cross the 60 NM boundary in about {dur(r.end_in_s)}." if cls == "yes"
            else f"No, {A} will still be inside the area in 2 minutes.")
    return rec(c, "B1-5", qs, full, cls, [k], future=True)


def b1_6(c):
    k, cls = c.pick_class(c.af.fsstate)
    if k is None:
        return None
    r, o, A = c.af.loc[k], c.ao.loc[k], ac(k)
    qs = [f"Will {A} speed up, slow down, or keep its speed over the next 2 minutes?",
          f"How will {A}'s ground speed change over the next 2 minutes?",
          f"Do you expect {A} to accelerate or decelerate in the next 2 minutes?"]
    full = (f"{A} will keep its ground speed near {kt(o.gs)}." if cls == "keep"
            else f"{A} will {cls} to about {kt(r.gs_end)}.")
    return rec(c, "B1-6", qs, full, cls, [k], future=True,
               cv_match=c.afc.loc[k].fsstate == cls)


def describe_fut(o, r):
    parts = []
    if o.side == "arr" and r.land_in_s <= 120:
        parts.append(f"descend and land on runway {o.runway} in about {dur(r.land_in_s)}")
    else:
        dalt = r.alt_end - o.alt
        parts.append(f"stay near {ft(o.alt)}" if abs(dalt) < 200
                     else f"{'climb' if dalt > 0 else 'descend'} to about {ft(r.alt_end)}")
        if abs(r.dgs_fut) >= 5:
            parts.append(f"{'speed up' if r.dgs_fut > 0 else 'slow'} to about {kt(r.gs_end)}")
    if r.fturn in ("left", "right"):
        parts.append(f"turn {r.fturn} about {abs(r.turn_dev):.0f}° to track {trk(o.trk + r.turn_dev)}")
    elif r.fturn == "none":
        parts.append(f"hold track {trk(o.trk)}")
    if o.side == "dep" and not r.full:
        parts.append(f"leave the 60 NM area in about {dur(r.end_in_s)}")
    body = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]
    return f"Over the next 2 minutes {ac(o.ac)} will {body}."


def b1_7(c):
    s = c.af[c.af.fut_len >= 5]
    if s.empty:
        return None
    k = c.choice(s.index)
    A = ac(k)
    qs = [f"Describe how {A} will move over the next 2 minutes.", f"What will {A} do in the next 2 minutes?",
          f"Predict {A}'s motion for the next 2 minutes."]
    return rec(c, "B1-7", qs, describe_fut(c.ao.loc[k], c.af.loc[k]), None, [k], future=True)


def b2_1(c):
    e = extreme(c.af.land_in_s, False, 20)
    if e is None:
        return None
    k, t, k2, t2 = e
    o = c.ao.loc[k]
    qs = ["Which aircraft will land first?", "Which aircraft is next to land?",
          "Which aircraft will touch down soonest?"]
    return rec(c, "B2-1", qs, f"{ac(k)}, on runway {o.runway} at {APT[o.airport]} in about {dur(t)}.",
               int(k), [k, k2], future=True)


def b2_2(c):
    apts = c.ao[c.ao.side == "arr"].airport.unique()
    if not len(apts):
        return None
    apt = c.choice(apts)
    a = APT[apt]
    s = c.af[(c.ao.airport == apt) & (c.af.land_in_s <= 120)].sort_values("land_in_s")
    qs = [f"How many aircraft will land at {a} in the next 2 minutes?",
          f"How many {a} landings will there be in the next 2 minutes?",
          f"Which aircraft will land at {a} within 2 minutes?"]
    full = (f"{len(s)}: " + "; ".join(f"{ac(r.ac)} in {dur(r.land_in_s)}" for r in s.itertuples()) + "."
            if len(s) else "None.")
    return rec(c, "B2-2", qs, full, len(s), s.ac.tolist(),
               future=True)


def b3_1(c):
    f = c.pf.loc[c.near_pairs().index]
    f = f[f.n_common == 20]
    delta = f.d_end - c.po.loc[f.index].d
    cls = pd.Series(np.select([delta < -1, delta > 1], ["closer", "farther"], ""), index=f.index)
    i, lab = c.pick_class(cls[cls != ""])
    if i is None:
        return None
    r, p = c.pf.loc[i], c.po.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = [f"Will {a} and {b} be closer together or farther apart in 2 minutes?",
          f"Over the next 2 minutes, will the distance between {a} and {b} grow or shrink?",
          f"Are {a} and {b} going to get closer in the next 2 minutes?"]
    return rec(c, "B3-1", qs, f"{a} and {b} will be {lab}{' together' if lab == 'closer' else ' apart'}, "
                              f"about {nm(r.d_end)} apart in 2 minutes.", lab, [r.a, r.b],
               future=True,
               cv_match=(c.pfc.loc[i].d_end - p.d < 0) == (lab == "closer"), pairs=[i])


def b3_2(c):
    f = c.pf.loc[c.near_pairs().index]
    f = f[f.n_common == 20]
    if f.empty:
        return None
    i = c.choice(f.index)
    r, p, rc = c.pf.loc[i], c.po.loc[i], c.pfc.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = [f"What will be the minimum horizontal distance between {a} and {b} over the next 2 minutes, and when?",
          f"How close will {a} and {b} get in the next 2 minutes?",
          f"When will {a} and {b} be closest during the next 2 minutes, and how far apart?"]
    if p.d <= r.d_min_fut:
        full, v = f"{a} and {b} are closest now, at {nm(p.d)}; they will only move apart.", round(p.d, 1)
    else:
        full = f"{a} and {b} will be closest at about {nm(r.d_min_fut)}, in about {dur(r.t_min_fut)}."
        v = round(r.d_min_fut, 1)
    return rec(c, "B3-2", qs, full, v, [r.a, r.b], future=True,
               cv_match=abs(min(rc.d_min_fut, p.d) - min(r.d_min_fut, p.d)) < 0.5, pairs=[i])


def b3_4(c):
    qs = ["Will any two aircraft come within 3 NM horizontally and 1,000 ft vertically in the next 2 minutes?",
          "Will there be any proximity events (under 3 NM and 1,000 ft) in the next 2 minutes?",
          "Do any aircraft pairs come within 3 NM and 1,000 ft of each other in the next 2 minutes?"]
    hit = c.pf[c.pf.prox_fut].sort_values("tprox_fut")
    cv = set(map(tuple, c.pfc[c.pfc.prox_fut][["a", "b"]].to_numpy()))
    real = set(map(tuple, hit[["a", "b"]].to_numpy()))
    if not len(hit):
        return rec(c, "B3-4", qs, "No.", [], [], future=True, cv_match=cv == real)
    lst = "; ".join(f"{ac(r.a)} and {ac(r.b)} ({nm(r.dprox_fut)} in about {dur(r.tprox_fut)}"
                    + (f", in trail to runway {c.ao.loc[r.a].runway}" if c.po.loc[r.Index].same_rwy_arr else "")
                    + ")" for r in hit.itertuples())
    return rec(c, "B3-4", qs, f"Yes: {lst}.", [list(map(int, x)) for x in sorted(real)],
               hit[["a", "b"]].to_numpy().ravel().tolist(),
               future=True, cv_match=cv == real, pairs=hit.index[:8])


def b3_5(c):
    s = c.af[c.af.land_in_s.notna()]
    pairs = [(a, b) for a in s.index for b in s.index
             if a < b and c.ao.loc[a].airport == c.ao.loc[b].airport
             and abs(s.loc[a].land_in_s - s.loc[b].land_in_s) >= 20]
    if not pairs:
        return None
    a, b = c.choice(pairs)
    first, second = (a, b) if s.loc[a].land_in_s < s.loc[b].land_in_s else (b, a)
    gap = abs(s.loc[a].land_in_s - s.loc[b].land_in_s)
    apt = APT[c.ao.loc[a].airport]
    qs = [f"{ac(a)} and {ac(b)} are both landing at {apt}. Which will land first?",
          f"Between {ac(a)} and {ac(b)}, which lands at {apt} first?",
          f"Which of {ac(a)} and {ac(b)} will reach {apt} first?"]
    return rec(c, "B3-5", qs, f"{ac(first)} will land about {dur(gap)} before {ac(second)}.", int(first),
               [a, b], future=True)


# --- C. scene description -----------------------------------------------

def c_1(c):
    """Current situation overview, most important first (not a list): traffic → runways → final → notable pair → sharp turns."""
    ao = c.ao
    order = ao.airport.value_counts().index
    parts = [f"{(ao.airport == a).sum()} for {APT[a]} ({((ao.airport == a) & (ao.side == 'arr')).sum()} arriving, "
             f"{((ao.airport == a) & (ao.side == 'dep')).sum()} departing)" for a in order]
    out = [f"{c.n} aircraft are in the area: " + ", ".join(parts) + "."]
    rw = arrival_runways(c)
    if rw:
        out.append("Arrival runways: " + ", ".join(f"{a} {join_and(r)}" for a, r in rw.items()) + ".")
    refs = []
    fin = ao[ao.final_rwy.notna()].sort_values("final_dist").head(3)
    if len(fin):
        out.append("On final: " + ", ".join(f"{ac(r.ac)} to {APT[r.airport]} {r.final_rwy} ({nm(r.final_dist)})"
                                            for r in fin.itertuples()) + ".")
        refs += list(fin.ac)
    w = watch_pairs(c, 1)
    if len(w) and w.iloc[0].s_now < 2:
        r = w.iloc[0]
        trend = {"converging": ", converging", "diverging": ", diverging"}.get(_cat(r.rstate), "")
        out.append(f"The pair to watch is {ac(r.a)} and {ac(r.b)}: {nm(r.d)} apart with "
                   f"{ft(abs(r.dv))} of vertical separation{trend}.")
        refs += [r.a, r.b]
    t = sharp_turns(c, 2)
    if len(t):
        out.append(join_and([f"{ac(r.ac)} ({short_role(r)})" for r in t.itertuples()])
                   + (" is in a sharp turn." if len(t) == 1 else " are in sharp turns."))
        refs += list(t.ac)
    qs = ["What's going on in this airspace?", "Describe the current traffic situation.",
          "Give me a quick traffic picture.", "Give an overview of the traffic in the scene.",
          "Summarize the current air traffic picture."]
    return rec(c, "C-1", qs, " ".join(out), None, refs, scene=True)


def c_2(c):
    """Outlook for the next 2 min: landings → departures leaving → large turns → pair that gets closest."""
    af, ao = c.af, c.ao
    out, refs = [], []
    land = af[af.land_in_s <= 120].sort_values("land_in_s").head(4)
    if len(land):
        out.append("Landings: " + ", ".join(f"{ac(r.ac)} on {APT[ao.loc[r.ac].airport]} {ao.loc[r.ac].runway} "
                                            f"in {dur(r.land_in_s)}" for r in land.itertuples()) + ".")
        refs += list(land.ac)
    ex = af[(ao.side == "dep") & ~af.full]
    if len(ex):
        out.append("Leaving the 60 NM area: " + ", ".join(f"{ac(r.ac)} in {dur(r.end_in_s)}"
                                                          for r in ex.itertuples()) + ".")
        refs += list(ex.ac)
    big = af[af.turn_dev.abs() >= 45]
    big = big.loc[big.turn_dev.abs().sort_values(ascending=False).index].head(3)
    if len(big):
        out.append("Big turns: " + ", ".join(f"{ac(r.ac)} {'right' if r.turn_dev > 0 else 'left'} about "
                                             f"{abs(r.turn_dev):.0f}°" for r in big.itertuples()) + ".")
        refs += list(big.ac)
    cp = c.pf[c.risk_pairs() & c.pf.n_common.ge(3)].sort_values("s_min").head(1)
    if len(cp) and cp.iloc[0].s_min < 2:
        r = cp.iloc[0]
        out.append(f"Closest encounter: {ac(r.a)} and {ac(r.b)}, {nm(r.d_s_min)} and {ft(abs(r.dv_s_min))} "
                   f"apart in about {dur(r.t_s_min)}.")
        refs += [r.a, r.b]
    else:
        out.append("No pair comes within 6 NM and 2,000 ft.")
    qs = ["What is expected to happen over the next 2 minutes?",
          "What will happen in the traffic over the next 2 minutes?",
          "Summarize the key events of the next 2 minutes.", "What's coming up in the next 2 minutes?"]
    return rec(c, "C-2", qs, " ".join(out), None, refs, future=True, scene=True)


def c_3(c):
    """What to watch now. Uses only observation and the 'if it keeps going' extrapolation (no future information)."""
    ao = c.ao
    out, refs = [], []
    fin = ao[ao.final_rwy.notna() & (ao.final_dist < 3)].sort_values("final_dist")
    if len(fin):
        out.append(join_and([f"{ac(r.ac)} ({APT[r.airport]} {r.final_rwy}, {nm(r.final_dist)})"
                             for r in fin.itertuples()])
                   + (" is" if len(fin) == 1 else " are") + " on short final.")
        refs += list(fin.ac)
    w = watch_pairs(c, 1)
    wi = w.index[0] if len(w) and w.iloc[0].s_now < 2 else None
    if wi is not None:
        r = w.iloc[0]
        trend = {"converging": " and converging", "diverging": " but diverging"}.get(_cat(r.rstate), "")
        out.append(f"{ac(r.a)} and {ac(r.b)} are {nm(r.d)} apart with {ft(abs(r.dv))} of vertical "
                   f"separation{trend}.")
        refs += [r.a, r.b]
    cv = c.pcf[c.risk_pairs() & c.pcf.n_common.ge(3)].sort_values("s_min").head(1)
    if len(cv) and cv.iloc[0].s_min < 1.5 and cv.index[0] != wi:
        r = cv.iloc[0]
        out.append(f"If nothing changes, {ac(r.a)} and {ac(r.b)} would be {nm(r.d_s_min)} and "
                   f"{ft(abs(r.dv_s_min))} apart in about {dur(r.t_s_min)}.")
        refs += [r.a, r.b]
    t = sharp_turns(c, 2)
    if len(t):
        out.append("Sharp turns: " + ", ".join(f"{ac(r.ac)} ({'right' if r.dtrk30 > 0 else 'left'})"
                                               for r in t.itertuples()) + ".")
        refs += list(t.ac)
    if not out:
        out = ["Nothing stands out: no pair is within 6 NM and 2,000 ft, and no aircraft is in a sharp turn."]
    qs = ["Anything I should pay attention to?", "What needs attention in this airspace right now?",
          "Are there any developing situations I should watch?"]
    return rec(c, "C-3", qs, " ".join(out), None, refs, scene=True)


# --- S. airspace overview -----------------------------------------------

def s_1(c):
    rw = {a: r for a, r in arrival_runways(c).items() if sum(r.values()) >= 2}
    if not rw:
        return None
    a = c.choice(list(rw))
    r = rw[a]
    qs = [f"Which runways is {a} using for arrivals right now?", f"What arrival runways are in use at {a}?",
          f"Which runways are {a} arrivals landing on?"]
    full = (f"{a} arrivals are all landing on {next(iter(r))} ({sum(r.values())} aircraft)." if len(r) == 1
            else f"{a} arrivals are landing on {join_and(r)}: " + ", ".join(f"{n} for {k}" for k, n in r.items()) + ".")
    return rec(c, "S1", qs, full, sorted(r), [], scene=True)


def s_2(c):
    n = c.ao.airport.value_counts()
    if len(n) < 2 or n.iloc[0] - n.iloc[1] < 2:
        return None
    a, a2 = n.index[0], n.index[1]
    s = c.ao[c.ao.airport == a]
    qs = ["Which airport is the busiest right now?", "Which airport has the most traffic in the area right now?",
          "Where is most of the traffic going to or coming from?"]
    full = (f"{APT[a]}, with {n.iloc[0]} aircraft ({(s.side == 'arr').sum()} arriving, "
            f"{(s.side == 'dep').sum()} departing). Next is {APT[a2]} with {n.iloc[1]}.")
    return rec(c, "S2", qs, full, APT[a], [], scene=True)


def s_3(c):
    arr = c.ao[c.ao.side == "arr"]
    g = arr.groupby(["airport", "runway"]).size()
    g = g[g >= 2]
    if g.empty:
        return None
    apt, rw = c.choice(list(g.index))
    s = arr[(arr.airport == apt) & (arr.runway == rw)].sort_values("apt_dist")
    a = APT[apt]
    qs = [f"How many arrivals are heading for {a} runway {rw}? List them from nearest to farthest.",
          f"Which aircraft are inbound to {a} runway {rw}, ordered by distance from the airport?",
          f"List the {a} runway {rw} arrivals from nearest to farthest."]
    shown = ", ".join(f"{ac(r.ac)} ({nm(r.apt_dist)})" for r in s.head(6).itertuples())
    more = f", and {len(s) - 6} more" if len(s) > 6 else ""
    return rec(c, "S3", qs, f"{len(s)}: {shown}{more}.", s.ac.tolist(), s.ac.tolist()[:8])


# --- SIT. situation (approach phase, next action, sequence/merge, final spacing) -----------------

def sit_1(c):
    """Approach phase relative to the assigned runway. Judged from observation only (leg in facts.ac_obs)."""
    k, leg = c.pick_class(c.ao.leg[c.ao.side == "arr"])
    if k is None:
        return None
    o, A = c.ao.loc[k], ac(k)
    apt, rw = APT[o.airport], o.runway
    qs = [f"What is {A} doing right now?", f"Where is {A} in its approach?",
          f"What phase of the arrival is {A} in?", f"Describe what {A} is doing at the moment."]
    full = {
        "final": f"{A} is established on final for {apt} runway {rw}, {nm(o.rw_along)} from the threshold "
                 f"at {ft(o.alt)}.",
        "intercepting": f"{A} is turning to join the final approach course for {apt} runway {rw}, "
                        f"{nm(o.rw_cross)} from it and {nm(o.rw_along)} from the threshold.",
        "base": f"{A} is on a base leg for {apt} runway {rw}, heading across toward the final approach course "
                f"about {nm(o.rw_along)} from the threshold.",
        "downwind": f"{A} is on a downwind leg for {apt} runway {rw}, flying opposite the landing direction "
                    f"{nm(o.rw_cross)} from the final approach course.",
        "inbound": f"{A} is inbound to {apt} from the {compass(o.apt_brg)}, {nm(o.apt_dist)} out at {ft(o.alt)}, "
                   f"not yet in the approach pattern for runway {rw}.",
    }[leg]
    vert = {"climbing": f"climbing at {fpm(o.vr)}", "descending": f"descending at {fpm(o.vr)}",
            "level": "level"}.get(_cat(o.vstate), f"at a vertical rate of {o.vr:+.0f} fpm")
    why = (f"Its track is {trk(o.trk)} against the runway {rw} landing course of "
           f"{trk(RWY_HDG[(o.airport, rw)])}, and it is {vert}.")
    return rec(c, "SIT1", qs, full, leg, [k], why=why)


def next_move(c, k, af):
    """Main action in the next 2 min (label, sentence). Landing > leaving > turn of 30° or more > level-off > as is."""
    o, r, A = c.ao.loc[k], af.loc[k], ac(k)
    if o.side == "arr" and r.land_in_s <= 120:
        return "land", f"{A} will land on {APT[o.airport]} runway {o.runway} in about {dur(r.land_in_s)}."
    if o.side == "dep" and not r.full:
        return "leave the area", f"{A} will leave the 60 NM area in about {dur(r.end_in_s)}."
    if pd.notna(r.turn_dev) and abs(r.turn_dev) >= 30:
        d, deg = ("right" if r.turn_dev > 0 else "left"), abs(r.turn_dev)
        h = RWY_HDG.get((o.airport, o.runway)) if o.side == "arr" else None
        if h is not None and (abs((r.trk_end - h + 180) % 360 - 180)
                              < abs((o.trk - h + 180) % 360 - 180) - 20):
            return ("turn toward the runway",
                    f"{A} will turn {d} about {deg:.0f}° toward the final approach course for "
                    f"{APT[o.airport]} runway {o.runway}.")
        return "turn", f"{A} will turn {d} about {deg:.0f}°, to track {trk(o.trk + r.turn_dev)}."
    if _cat(o.vstate) in ("climbing", "descending") and _cat(r.fvstate) == "level":
        return "level off", f"{A} will level off at about {ft(r.alt_end)}."
    if r.full and _cat(r.fturn) == "none" and _cat(o.vstate) and _cat(r.fvstate) == _cat(o.vstate):
        verb = {"climbing": "keep climbing", "descending": "keep descending", "level": "stay level"}[o.vstate]
        return "continue", f"{A} will hold track {trk(o.trk)} and {verb}, reaching about {ft(r.alt_end)}."
    return None, None


def sit_2(c):
    labels = {k: lab for k in c.ao.index if (lab := next_move(c, k, c.af)[0])}
    k, lab = c.pick_class(pd.Series(labels, dtype=object))
    if k is None:
        return None
    A = ac(k)
    qs = [f"What is {A} about to do?", f"What will {A} do next?",
          f"What should I expect from {A} in the next 2 minutes?"]
    return rec(c, "SIT2", qs, next_move(c, k, c.af)[1], lab, [k], future=True,
               cv_match=next_move(c, k, c.afc)[0] == lab)


def sit_3(c):
    """Order and relation of two arrivals landing on the same runway. Flights landing in between are counted over all flights."""
    s, ao = c.af[c.af.land_in_s.notna()], c.ao
    pairs = [(a, b) for a in s.index for b in s.index
             if a < b and ao.loc[a].airport == ao.loc[b].airport and ao.loc[a].runway == ao.loc[b].runway
             and abs(s.loc[a].land_in_s - s.loc[b].land_in_s) >= 20]
    if not pairs:
        return None
    a, b = c.choice(pairs)
    first, second = sorted((a, b), key=lambda k: s.loc[k].land_in_s)
    gap = s.loc[second].land_in_s - s.loc[first].land_in_s
    o = ao.loc[first]
    apt, rw = APT[o.airport], o.runway
    fl = c.day.flights
    t1, t2 = c.sc["t0"] + s.loc[first].land_in_s, c.sc["t0"] + s.loc[second].land_in_s
    n_between = int(((fl.side == "arr") & (fl.airport == o.airport) & (fl.runway == rw)
                     & (fl.t_land > t1 + 1) & (fl.t_land < t2 - 1)).sum())
    i = c.pair(a, b)
    p = c.po.loc[i]
    trend = {"converging": ", and they are converging", "diverging": ", and they are moving apart"}.get(
        _cat(p.rstate), "")
    seq = (f"{ac(second)} is directly behind {ac(first)} in the landing sequence." if n_between == 0
           else f"{n_between} other aircraft will land between them.")
    full = (f"Both are {apt} arrivals for runway {rw}, and {ac(first)} is ahead: it will land about {dur(gap)} "
            f"before {ac(second)}. {seq} They are {nm(p.d)} apart now{trend}.")
    qs = [f"How are {ac(a)} and {ac(b)} sequenced?", f"Describe the relationship between {ac(a)} and {ac(b)}.",
          f"{ac(a)} and {ac(b)} are both inbound to {apt}. How do they fit in the landing sequence?"]
    return rec(c, "SIT3", qs, full, {"first": int(first), "gap_s": round(gap), "between": n_between},
               [a, b], future=True, pairs=[i])


def sit_4(c):
    """Final spacing to the preceding landing and its trend (distance change rate over the last 30 s)."""
    opts = {}
    for k, (j, gap) in c.landing_order().items():
        if j is None:
            continue
        i = c.pair(k, j)
        p = c.po.loc[i]
        t = classify([p.range_rate], (5, 15), "closing", "steady", "opening")[0]
        if t is not None and p.d < 20:
            opts[(k, j, gap, i)] = t
    key, t = c.pick_class(pd.Series(opts, dtype=object)) if opts else (None, None)
    if key is None:
        return None
    k, j, gap, i = key
    p, o = c.po.loc[i], c.ao.loc[k]
    trend = {"closing": f"closing at about {abs(p.range_rate):.0f} kt",
             "opening": f"opening at about {abs(p.range_rate):.0f} kt", "steady": "holding steady"}[t]
    full = (f"{ac(k)} is following {ac(j)} to {APT[o.airport]} runway {o.runway}. They are {nm(p.d)} apart and the "
            f"gap is {trend}; {ac(j)} will cross the threshold about {dur(gap)} ahead.")
    qs = [f"Is {ac(k)} catching up with the aircraft ahead of it?",
          f"How is the spacing between {ac(k)} and the aircraft it is following?",
          f"Which aircraft is {ac(k)} following, and is the gap closing?"]
    return rec(c, "SIT4", qs, full, {"leader": int(j), "trend": t}, [k, j],
               why=f"The distance between them was {nm(p.d_m30)} 30 seconds ago.", future=True, pairs=[i])


# --- R. conflict risk (relative to the separation standard, s = max(horizontal/3 NM, vertical/1,000 ft)) -------

def r_1(c):
    m = c.risk_pairs() & c.pf.n_common.ge(3)
    e = extreme(c.pf.s_min[m], False, 0.15)
    if e is None:
        return None
    i, v = e[0], e[1]
    r = c.pf.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = ["Which pair of aircraft is most at risk of losing separation in the next 2 minutes?",
          "Which two aircraft will come closest, relative to the 3 NM / 1,000 ft standard, in the next 2 minutes?",
          "Over the next 2 minutes, which pair of aircraft is the biggest separation concern?"]
    full = (f"{a} and {b}: in about {dur(r.t_s_min)} they will be {nm(r.d_s_min)} apart with "
            f"{ft(abs(r.dv_s_min))} of vertical separation, "
            + ("below" if v < 1 else "still above") + " the 3 NM / 1,000 ft standard.")
    cv = c.pfc.s_min[m].dropna()
    return rec(c, "R1", qs, full, [int(r.a), int(r.b)], [r.a, r.b], future=True,
               cv_match=len(cv) > 0 and cv.idxmin() == i, pairs=[i], scene=True)


def r_2(c):
    m = c.risk_pairs() & c.pcf.n_common.ge(3)
    e = extreme(c.pcf.s_min[m], False, 0.15)
    if e is None:
        return None
    i = e[0]
    r, p = c.pcf.loc[i], c.po.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = ["If every aircraft keeps its current track, speed, and vertical rate, which pair will come closest in the next 2 minutes?",
          "Extrapolating current motion for 2 minutes, which two aircraft would have the least separation?",
          "Assuming no changes for the next 2 minutes, which pair of aircraft becomes the biggest separation concern?"]
    full = (f"{a} and {b}: if nothing changes, in about {dur(r.t_s_min)} they would be {nm(r.d_s_min)} "
            f"apart with {ft(abs(r.dv_s_min))} of vertical separation.")
    why = f"They are {nm(p.d)} apart now with {ft(abs(p.dv))} of vertical separation."
    return rec(c, "R2", qs, full, [int(r.a), int(r.b)], [r.a, r.b], why=why, pairs=[i], scene=True)


def r_3(c):
    m = c.risk_pairs() & c.pf.n_common.ge(3)
    pf = c.pf[m]
    status = {}
    for k in c.ao.index:
        p = pf[(pf.a == k) | (pf.b == k)]
        if len(p):
            status[k] = "yes" if (p.s_min < 1).any() else "no"
    k, cls = c.pick_class(pd.Series(status, dtype=object))
    if k is None:
        return None
    p = pf[(pf.a == k) | (pf.b == k)].sort_values("s_min")
    other = lambda r: int(r.b if r.a == k else r.a)
    A = ac(k)
    qs = [f"Will {A} lose separation with any aircraft in the next 2 minutes? If so, which?",
          f"Is {A} in conflict with any traffic over the next 2 minutes?",
          f"Does any aircraft come within 3 NM and 1,000 ft of {A} in the next 2 minutes?"]
    if cls == "yes":
        hit = p[p.s_min < 1]
        value = [other(r) for r in hit.itertuples()]
        full = (f"Yes: {A} will come within " + "; ".join(
            f"{nm(r.d_s_min)} and {ft(abs(r.dv_s_min))} of {ac(other(r))} in about {dur(r.t_s_min)}"
            for r in hit.itertuples()) + ".")
    else:
        r = p.iloc[0]
        value = []
        full = (f"No. {A}'s closest approach will be {ac(other(r))}: {nm(r.d_s_min)} and "
                f"{ft(abs(r.dv_s_min))} apart in about {dur(r.t_s_min)}.")
    pc = c.pfc[m]
    pc = pc[((pc.a == k) | (pc.b == k)) & (pc.s_min < 1)]
    cv = sorted(other(r) for r in pc.itertuples())
    return rec(c, "R3", qs, full, value, [k] + [other(r) for r in p.head(3).itertuples()], future=True,
               cv_match=cv == sorted(value), pairs=list(p.index[:3]))


def r_4(c):
    m = c.risk_pairs() & c.pf.n_common.ge(3)
    s = c.pf.s_min[m].dropna().sort_values()
    if len(s) < 4 or s.iloc[3] - s.iloc[2] < 0.1:
        return None
    top = list(s.index[:3])
    rows = list(c.pf.loc[top].itertuples())
    qs = ["List the three most critical aircraft pairs over the next 2 minutes, from highest risk.",
          "Rank the three pairs that will come closest, relative to the 3 NM / 1,000 ft standard, in the next 2 minutes.",
          "Which three pairs need the most attention for separation over the next 2 minutes?"]
    full = " ".join(f"{n}. {ac(r.a)} and {ac(r.b)}: {nm(r.d_s_min)} and {ft(abs(r.dv_s_min))} in about "
                    f"{dur(r.t_s_min)}." for n, r in enumerate(rows, 1))
    value = [[int(r.a), int(r.b)] for r in rows]
    cvtop = list(c.pfc.s_min[m].dropna().sort_values().index[:3])
    return rec(c, "R4", qs, full, value, [x for v in value for x in v], future=True,
               cv_match=cvtop == top, pairs=top, scene=True)


def r_5(c):
    e = extreme(c.po.s_now[c.risk_pairs()], False, 0.1)
    if e is None:
        return None
    i, i2 = e[0], e[2]
    r, r2 = c.po.loc[i], c.po.loc[i2]
    a, b = ac(r.a), ac(r.b)
    qs = ["Which two aircraft are closest to each other right now, relative to the 3 NM / 1,000 ft standard?",
          "Which pair of aircraft currently has the least separation?",
          "Right now, which pair of aircraft is tightest on separation?"]
    trend = {"converging": " and converging", "diverging": " and diverging"}.get(_cat(r.rstate), "")
    full = f"{a} and {b}: {nm(r.d)} apart with {ft(abs(r.dv))} of vertical separation{trend}."
    why = f"The next closest pair is {ac(r2.a)} and {ac(r2.b)}, {nm(r2.d)} and {ft(abs(r2.dv))} apart."
    return rec(c, "R5", qs, full, [int(r.a), int(r.b)], [r.a, r.b], why=why, pairs=[i, i2], scene=True)


# --- D. procedures and operations (whole-flight labels) ------------------

def d2(c):
    s = c.af[c.af.land_in_s.notna()]
    if s.empty:
        return None
    k = c.choice(s.index)
    t, A = s.loc[k].land_in_s, ac(k)
    qs = [f"How long until {A} lands?", f"When will {A} land?", f"How much time until {A} touches down?"]
    return rec(c, "D2", qs, f"{A} will land in about {dur(t)}.", round(t), [k],
               future=True)


def d3(c):
    ao, af = c.ao, c.af
    apts = [a for a in APT if ((ao.airport == a) & (ao.side == "arr")).sum() >= 3]
    if not apts:
        return None
    apt = c.choice(apts)
    s = af[(ao.airport == apt) & (ao.side == "arr")].sort_values("land_in_s").head(5)
    a, n = APT[apt], len(s)
    qs = [f"In what order will the next {n} {a} arrivals in this scene land?",
          f"What is the landing sequence for the next {n} {a} arrivals?",
          f"List the next {n} {a} arrivals in landing order."]
    full = ", ".join(f"{ac(r.ac)} (runway {ao.loc[r.ac].runway}, in {dur(r.land_in_s)})"
                     for r in s.itertuples()) + "."
    return rec(c, "D3", qs, full, s.ac.tolist(), s.ac.tolist(), future=True)


def d4(c):
    """The landing right before on the same runway (only when it is in the scene)."""
    opts = [(k, j, gap) for k, (j, gap) in c.landing_order().items() if j is not None]
    if not opts:
        return None
    k, j, gap = c.choice(opts)
    A, rw = ac(k), c.ao.loc[k].runway
    qs = [f"Which aircraft will land immediately before {A} on runway {rw}, and how far ahead will it be?",
          f"Which aircraft is {A} following to runway {rw}, and by how much time?",
          f"Who lands on runway {rw} just ahead of {A}, and by what time gap?"]
    return rec(c, "D4", qs, f"{ac(j)} will land on runway {rw} about {dur(gap)} ahead of {A}.",
               {"leader": j, "gap_s": round(gap)}, [k, j], future=True)


def d7(c):
    s = c.af[c.ao.side == "dep"]
    if s.empty:
        return None
    k = c.choice(s.index)
    g, A = s.loc[k].gateway, ac(k)
    qs = [f"Through which departure gateway will {A} leave the area?",
          f"Which departure fix will {A} exit through?", f"Where will {A} leave the 60 NM area?"]
    return rec(c, "D7", qs, f"{A} will leave the area through the {g} gateway.", g, [k],
               future=True)


# --- E. hypotheticals, relative position, hallucination probes ----------

def e1_1(c):
    p = c.po[(c.po.d < 20) & (c.po.rstate == "converging") & (c.po.cv_cpa_t > 0)
             & (c.po.cv_cpa_t < 300)]
    if p.empty:
        return None
    i = c.choice(p.index)
    r = p.loc[i]
    a, b = ac(r.a), ac(r.b)
    qs = [f"If {a} and {b} keep their current track, speed, and vertical rate, how close will they get, and when?",
          f"Assuming no change in track, speed, or vertical rate, what is the closest point of approach "
          f"between {a} and {b}?",
          f"Extrapolating their current motion, when and at what distance will {a} and {b} be closest?"]
    full = (f"If nothing changes, {a} and {b} will come within about {nm(r.cv_cpa_d)} horizontally in about "
            f"{dur(r.cv_cpa_t)}, with {ft(abs(r.cv_cpa_dv))} of vertical separation.")
    return rec(c, "E1-1", qs, full, {"d_nm": round(r.cv_cpa_d, 1), "t_s": round(r.cv_cpa_t)}, [r.a, r.b],
               why=f"They are {nm(r.d)} apart now and closing at about {abs(r.range_rate):.0f} kt.", pairs=[i])


def e1_2(c):
    opts = []
    for r in c.ao[c.ao.vr.abs() > 500].itertuples():
        tgt = (np.floor((r.alt - 500) / 1000) * 1000 if r.vr < 0
               else np.ceil((r.alt + 500) / 1000) * 1000)
        if tgt >= 1000:
            opts.append((r, tgt, abs(r.alt - tgt) / abs(r.vr) * 60))
    if not opts:
        return None
    r, tgt, t = c.choice(opts)
    A, mode = ac(r.ac), "descent" if r.vr < 0 else "climb"
    qs = [f"At its current {mode} rate, how long will {A} take to reach {ft(tgt)}?",
          f"If {A} keeps its current vertical rate, when will it reach {ft(tgt)}?",
          f"How long until {A} reaches {ft(tgt)} at its present {mode} rate?"]
    return rec(c, "E1-2", qs, f"At its current rate, {A} will reach {ft(tgt)} in about {dur(t)}.", round(t),
               [r.ac], why=f"It is at {ft(r.alt)}, {'descending' if r.vr < 0 else 'climbing'} at {fpm(r.vr)}.")


def e2_1(c):
    p = c.po[c.po.d < 10]
    if p.empty:
        return None
    i = c.choice(p.index)
    r = p.loc[i]
    a, b = (r.a, r.b) if c.rng.random() < 0.5 else (r.b, r.a)
    oi, oj = c.ao.loc[a], c.ao.loc[b]
    rel = (np.degrees(np.arctan2(oj.x - oi.x, oj.y - oi.y)) - oi.trk) % 360
    clock = int(round(rel / 30)) % 12 or 12
    vert = {"climbing": ", climbing", "descending": ", descending"}.get(oj.vstate, "")
    miles = "less than a mile" if r.d < 1 else f"{r.d:.0f} mile{'s' if round(r.d) != 1 else ''}"
    qs = [f"Where is {ac(b)} relative to {ac(a)}?", f"Give {ac(a)} a traffic advisory about {ac(b)}.",
          f"Describe {ac(b)}'s position as traffic for {ac(a)}."]
    full = f"Traffic, {clock} o'clock, {miles}, {compass(oj.trk)}bound, {ft(oj.alt)}{vert}."
    return rec(c, "E2-1", qs, full, {"clock": clock, "d_nm": round(r.d, 1)}, [a, b],
               pairs=[i])


def e2_2(c):
    apt, rad = c.choice(list(APT)), c.choice([5, 10, 15])
    d = c.ao[f"dist_{apt}"]
    if (np.abs(d - rad) < 0.3).any():
        return None
    hit = c.ao.ac[d < rad].tolist()
    a = APT[apt]
    qs = [f"How many aircraft are within {rad} NM of {a}?", f"Count the aircraft within {rad} NM of {a}.",
          f"Which aircraft are within {rad} NM of {a}?"]
    return rec(c, "E2-2", qs, f"{len(hit)}: {acs(hit)}." if hit else "None.", len(hit), hit)


def e5_1(c):
    k = c.n + int(c.rng.integers(1, 10))
    A = ac(k)
    qs = [f"What is {A}'s current altitude?", f"Is {A} climbing or descending?", f"Where is {A} right now?",
          f"How fast is {A} flying?"]
    return rec(c, "E5-1", qs, f"There is no {A} in this scene; it contains {ac(1)} to {ac(c.n)}.", None, [])


def e5_2(c):
    opts = []
    for r in c.ao.itertuples():
        A = ac(r.ac)
        if r.vstate in ("climbing", "descending"):
            w = "climbing" if r.vstate == "descending" else "descending"
            opts.append((r, [f"Why is {A} {w}?", f"At what rate is {A} {w}?", f"When did {A} start {w}?"],
                         f"{A} is not {w}; it is {r.vstate} at about {fpm(r.vr)} through {ft(r.alt)}."))
        if r.tstate == "straight":
            side = c.choice(["left", "right"])
            opts.append((r, [f"Why is {A} turning {side}?", f"How sharply is {A} turning {side}?",
                             f"When will {A} finish its {side} turn?"],
                         f"{A} is not turning; it is flying straight on track {trk(r.trk)}."))
    if not opts:
        return None
    r, qs, full = c.choice(opts)
    return rec(c, "E5-2", qs, full, "false premise", [r.ac])


def e5_3(c):
    ao = c.ao
    opts = []
    top = ao.vr.max()
    if top > 0:
        x, k = int(np.ceil((top + 500) / 1000) * 1000), ao.vr.idxmax()
        opts.append(([f"Which aircraft are climbing faster than {x:,} fpm?",
                      f"List the aircraft with a climb rate above {x:,} fpm."],
                     f"The fastest climb is {ac(k)} at {fpm(top)}.", [k]))
    low = ao.alt.min()
    x = int(np.floor((low - 300) / 500) * 500)
    if x >= 500:
        k = ao.alt.idxmin()
        opts.append(([f"Which aircraft are below {x:,} ft?", f"List the aircraft flying lower than {x:,} ft."],
                     f"The lowest is {ac(k)} at {ft(low)}.", [k]))
    if not opts:
        return None
    qs, why, refs = c.choice(opts)
    return rec(c, "E5-3", qs, "None.", [], refs, why=why)


GENERATORS = [a1_1, a1_2, a1_3, a1_4, a1_5, a1_7, a2_1, a2_2, a2_3, a2_4,
              a3_1, a3_2, a3_3, a3_5, a3_6, a4_1, a4_2,
              b1_1, b1_2, b1_3, b1_4, b1_5, b1_6, b1_7, b2_1, b2_2, b3_1, b3_2, b3_4, b3_5,
              c_1, c_2, c_3, s_1, s_2, s_3, d2, d3, d4, d7,
              e1_1, e1_2, e2_1, e2_2, e5_1, e5_2, e5_3,
              r_1, r_2, r_3, r_4, r_5, sit_1, sit_2, sit_3, sit_4]

# Groups. Situation-understanding questions are central; single-aircraft questions that read numbers are kept
# few, for basic perception.
BUCKET = {
    **dict.fromkeys(["A1-1", "A1-2", "A1-3", "A1-4", "A1-5", "A4-1", "A4-2", "B1-3", "B1-4", "B1-5", "B1-6",
                     "D2", "D7", "E1-2"], "single"),
    **dict.fromkeys(["A3-1", "A3-2", "A3-3", "A3-5", "B3-1", "B3-5", "D4", "E2-1"], "pair"),
    **dict.fromkeys(["A2-1", "A2-2", "A2-3", "A2-4", "B2-1", "B2-2", "D3", "E2-2", "S1", "S2", "S3"], "scene"),
    **dict.fromkeys(["SIT1", "SIT2", "SIT3", "SIT4", "C-1", "C-2", "C-3", "A1-7", "B1-1", "B1-2", "B1-7"],
                    "situation"),
    **dict.fromkeys(["A3-6", "B3-2", "B3-4", "E1-1", "R1", "R2", "R3", "R4", "R5"], "risk"),
    **dict.fromkeys(["E5-1", "E5-2", "E5-3"], "probe"),
}
MIX = {"single": 0.15, "pair": 0.15, "scene": 0.15, "situation": 0.30, "risk": 0.20, "probe": 0.05}
REPEAT = {"pair": 3, "risk": 2, "situation": 2}        # ratio sampling draws these groups again with other targets


def generate_ctx(c: Ctx, repeat: bool = False) -> list[dict]:
    """One per type. With repeat, pair and risk types are drawn a few more times with other targets (each target only once)."""
    out, seen = [], set()
    for g in GENERATORS:
        r = g(c)
        if r is None:
            continue
        for k in range(REPEAT.get(r["bucket"], 1) if repeat else 1):
            if k:
                r = g(c)
            if r is None:
                continue
            key = (r["type"], tuple(r["refs"]))
            if key in seen:
                continue
            seen.add(key)
            r["scene_id"] = c.sc["scene_id"]
            out.append(r)
    return out


def sample_mix(qas: list[dict], k: int, rng, mix: dict = MIX) -> list[dict]:
    """k items from the candidates of one scene. Matches the group ratios and rotates through types within a group.

    Integer shares come first; the remaining slots go at random, in proportion to the fractional shares. Given in
    order, at k=10 the same group always gets 2.5 → 3 and the ratios tilt to 30/30/20. Groups short of candidates are skipped.
    """
    by = {b: [q for q in qas if q["bucket"] == b] for b in mix}
    want = {b: k * w for b, w in mix.items()}
    n = {b: min(len(by[b]), int(want[b])) for b in mix}
    frac = {b: want[b] - int(want[b]) for b in mix}
    while sum(n.values()) < k:
        cand = [b for b in mix if n[b] < len(by[b])]
        if not cand:
            break
        w = np.array([frac[b] for b in cand]) + 1e-9
        b = cand[rng.choice(len(cand), p=w / w.sum())]
        n[b] += 1
        frac[b] = 0.0
    out = []
    for b in mix:
        types = {}
        for q in by[b]:
            types.setdefault(q["type"], []).append(q)
        pools = [types[t] for t in rng.permutation(sorted(types))]
        for p in pools:
            rng.shuffle(p)
        picked = []
        while len(picked) < n[b]:
            for p in pools:
                if p and len(picked) < n[b]:
                    picked.append(p.pop())
        out += picked
    return out


def generate(day, i, seed=0) -> list[dict]:
    if day.scenes.n_ac.iloc[i] < 2:          # empty early-morning scene. No pair questions, and E5-1 would become "AC1 to AC0"
        return []
    return generate_ctx(Ctx(day, i, seed))


def json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--scene", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    qas = generate(load_day(a.date), a.scene, a.seed)
    out = OUT_DIR / "examples" / f"qa_{a.date}_{a.scene:04d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in qas:
            f.write(json.dumps(r, ensure_ascii=False, default=json_default) + "\n")
    for r in qas:
        tag = ("future" if r["future"] else "obs") + \
              ("" if r["cv_match"] is None else (", kinematic" if r["cv_match"] else ", procedural"))
        print(f"[{r['type']}] ({tag})\nQ: {r['question']}\nA: {r['answer']}\n")
    print(f"{len(qas)} items → {out}")


if __name__ == "__main__":
    main()
