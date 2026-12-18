"""scene → dataset. One set of QA plus the material for the three input formats (raw / summary / encoder).

The three experiments share the same QA and differ only in the scene representation, which `prompts.py`
builds on demand from these outputs. Storing the raw text expanded per QA would mean 2.5 M QAs x 10 k tokens,
so only per-scene material is kept.

Outputs (data/datasets/<name>/)
  manifest.json      build settings (dates, stride, thresholds, counts)
  airspace.json      airport and runway coordinates. Context shared by all scenes
  scenes.jsonl       per scene: input metadata (side, airport, runway per AC), per-AC summary sentences,
                     traj row range (row0, n_ac). AC order = row order = AC1..ACN
  traj_obs.npy       (M, 21, 3) float32 observed. Columns x_nm, y_nm, alt_ft — this is the only model input
  traj_fut.npy       (M, 20, 3) float32 future. NaN after landing/leaving (for the encoder pretraining masked loss)
  qa.jsonl           QA. Linked to scenes by scene_id
  labels.parquet     per-AC flight_id, callsign, gateway, stream, landing time. For analysis only — do not use as input

    python build_dataset.py --name smoke --date 2026-08-01 --max-scenes 20
    python build_dataset.py --name jja_120s --start 2026-06-01 --end 2026-08-31 --workers 16
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config
from config import EXCLUDE_DATES, FUT_STEPS, OBS_STEPS, OUT_DIR, STRIDE_STEPS, GRID_S
from geo import APT_XY, RWY_ENDS
from qa import APT, MIX, Ctx, generate_ctx, sample_mix, summarize_ac
from scenes import SCENE_DIR, build_day, get_scene, load_day, save_day

INPUT_FEATURES = ["x_nm", "y_nm", "alt_ft"]     # GS, track and climb rate are computed from these (facts.kinematics)

DATASET_DIR = OUT_DIR / "datasets"


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def airspace() -> dict:
    return {
        "frame": "x east, y north, NM from the JFK/LGA/EWR centroid "
                 f"({config.CENTER[0]:.4f}N, {-config.CENTER[1]:.4f}W)",
        "airports": {APT[k]: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in APT_XY.items()},
        "runways": [{"airport": APT[r.airport], "runway": r.rwy, "x": round(r.x, 2),
                     "y": round(r.y, 2), "landing_course": round(r.hdg)}
                    for r in RWY_ENDS.itertuples()],
    }


def build_date(date: str, stride_s: int, max_scenes: int | None, qa_per_scene: int | None,
               mix: dict = MIX, traj_only: bool = False):
    """One local day (scenes, obs, fut, qa, labels). Builds the scenes first if missing.
    traj_only: encoder pretraining data. Trajectories and metadata only, no facts, QA or summaries."""
    if not (SCENE_DIR / date / "scenes.parquet").exists():
        save_day(date, build_day(date))
    day = load_day(date)
    t0 = day.scenes.t0
    sel = np.flatnonzero((((t0 - t0.iloc[0]) % stride_s) == 0) & (day.scenes.n_ac >= 2))
    if max_scenes:
        sel = sel[:max_scenes]

    scenes, obs, fut, qas, labels = [], [], [], [], []
    for i in sel:
        if traj_only:
            sc, qa, summary = get_scene(day, int(i)), [], None
        else:
            c = Ctx(day, int(i), seed=int(t0.iloc[i]))
            sc = c.sc
            if qa_per_scene:                   # sample by group ratios (pair and risk get extra candidates)
                qa = sample_mix(generate_ctx(c, repeat=True), qa_per_scene, c.rng, mix)
            else:                              # one of every type
                qa = generate_ctx(c)
            for j, q in enumerate(qa):
                q["qa_id"] = f"{q['scene_id']}_{j:02d}_{q['type']}"
            summary = [summarize_ac(r) for r in c.ao.itertuples()]
        a = sc["aircraft"]
        scenes.append({
            "scene_id": sc["scene_id"], "date": date, "t0_utc": str(sc["t0_utc"]),
            "n_ac": len(a),
            "aircraft": [{"ac": int(r.ac), "side": r.side, "airport": APT[r.airport],
                          "runway": r.runway if r.side == "arr" else None}
                         for r in a.itertuples()],
            "summary": summary,
        })
        obs.append(sc["obs"][..., :3].astype(np.float32))
        fut.append(sc["fut"][..., :3].astype(np.float32))
        qas.extend(qa)
        lab = a[["ac", "flight_id", "callsign", "runway_label", "gateway", "stream",
                 "land_in_s", "end_in_s", "fut_len"]].copy()
        lab.insert(0, "scene_id", sc["scene_id"])
        labels.append(lab)
    return date, scenes, obs, fut, qas, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--date", action="append", help="local date (repeatable)")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--stride-s", type=int, default=120, help="scene interval [s], a multiple of 30")
    ap.add_argument("--max-scenes", type=int, help="max scenes per date (for testing)")
    ap.add_argument("--qa-per-scene", type=int, help="QAs per scene. If given, sampled by the --mix ratios")
    ap.add_argument("--mix", help="group ratios, e.g. single=.25,pair=.25,scene=.25,risk=.2,probe=.05")
    ap.add_argument("--per-type", type=int,
                    help="at most this many per type, drawn evenly across all dates (type balance for val/test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--traj-only", action="store_true",
                    help="encoder pretraining data: scenes and trajectories only, no QA")
    ap.add_argument("--no-evidence", action="store_true",
                    help="save QA without evidence (about 1.3 KB → 0.3 KB per QA)")
    a = ap.parse_args()
    if a.qa_per_scene and a.per_type:
        ap.error("use only one of --qa-per-scene and --per-type")

    base_s = STRIDE_STEPS * GRID_S
    if a.stride_s % base_s:
        ap.error(f"--stride-s must be a multiple of {base_s} (scenes are built at {base_s} s intervals)")
    dates = a.date or []
    if a.start and a.end:
        dates += list(pd.date_range(a.start, a.end).strftime("%Y-%m-%d"))
    skipped = [d for d in dates if d in EXCLUDE_DATES]
    dates = [d for d in dates if d not in EXCLUDE_DATES]
    if not dates:
        ap.error("no dates (--date or --start/--end)")

    out = DATASET_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    mix = dict(MIX)
    if a.mix:
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        if set(mix) - set(MIX) or abs(sum(mix.values()) - 1) > 1e-6:
            ap.error(f"--mix must be ratios over {sorted(MIX)} that sum to 1")
    args = [(d, a.stride_s, a.max_scenes, a.qa_per_scene, mix, a.traj_only) for d in dates]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(build_date, *zip(*args)))
    else:
        results = [build_date(*x) for x in args]

    keep = None
    if a.per_type:                     # per-type cap. Picked at random across all dates so scenes do not cluster
        rng = np.random.default_rng(0)
        by_type = {}
        for *_, qas, _ in results:
            for q in qas:
                by_type.setdefault(q["type"], []).append(q["qa_id"])
        keep = {i for ids in by_type.values()
                for i in (ids if len(ids) <= a.per_type else rng.choice(ids, a.per_type, replace=False))}

    row0, all_scenes, all_obs, all_fut, all_labels = 0, [], [], [], []
    with open(out / "qa.jsonl", "w") as fq:
        for date, scenes, obs, fut, qas, labels in results:
            if keep is not None:
                qas = [q for q in qas if q["qa_id"] in keep]
            for s, o in zip(scenes, obs):
                s["row0"] = row0
                row0 += len(o)
            all_scenes += scenes
            all_obs += obs
            all_fut += fut
            all_labels += labels
            for q in qas:
                if a.no_evidence:
                    q.pop("evidence", None)
                fq.write(json.dumps(q, ensure_ascii=False, default=_json_default) + "\n")
            print(f"{date}  scene {len(scenes):,}  QA {len(qas):,}")

    with open(out / "scenes.jsonl", "w") as f:
        for s in all_scenes:
            f.write(json.dumps(s, ensure_ascii=False, default=_json_default) + "\n")
    np.save(out / "traj_obs.npy", np.concatenate(all_obs) if all_obs else np.zeros((0, OBS_STEPS + 1, 3), np.float32))
    np.save(out / "traj_fut.npy", np.concatenate(all_fut) if all_fut else np.zeros((0, FUT_STEPS, 3), np.float32))
    pd.concat(all_labels, ignore_index=True).to_parquet(out / "labels.parquet", index=False)
    with open(out / "airspace.json", "w") as f:
        json.dump(airspace(), f, indent=1)

    rows = [json.loads(l) for l in open(out / "qa.jsonl")]
    types = pd.Series([r["type"] for r in rows]).value_counts()
    buckets = pd.Series([r["bucket"] for r in rows]).value_counts(normalize=True).round(3)
    manifest = {
        "dates": dates, "skipped_dates": skipped, "stride_s": a.stride_s,
        "max_scenes": a.max_scenes, "traj_only": a.traj_only, "qa_per_scene": a.qa_per_scene, "mix": mix if a.qa_per_scene else None,
        "per_type": a.per_type,
        "bucket_share": buckets.to_dict(),
        "future_share": round(float(np.mean([r["future"] for r in rows])), 3) if rows else None,
        "n_scenes": len(all_scenes), "n_aircraft_rows": row0, "n_qa": int(types.sum()),
        "qa_types": types.sort_index().to_dict(),
        "features": INPUT_FEATURES, "obs_steps": OBS_STEPS + 1, "fut_steps": FUT_STEPS, "grid_s": GRID_S,
        "thresholds": {k: getattr(config, k) for k in
                       ("VERT_FPM", "TURN_DEG", "SPEED_KT", "RANGE_KT", "FUT_TURN_DEG",
                        "FUT_SPEED_KT", "PROX_NM", "PROX_FT", "FINAL_MAX_NM")},
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, default=_json_default)
    print(f"→ {out}  scene {len(all_scenes):,}  QA {manifest['n_qa']:,}  "
          f"({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
