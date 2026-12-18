"""Dataset -> encoder batches. One scene is one sample, and a batch holds scenes with the same number
of aircraft (SameNSampler), so there is no padding and no aircraft mask.

traj_obs.npy (M, 21, 3) and traj_fut.npy (M, 20, 3) come from build_dataset.py (`--traj-only` for
pretraining data). Columns are x, y [NM] and z [ft]. The future is NaN after landing or leaving the
airspace, and fut_mask removes those steps from the loss.

Inputs and targets are min-max normalized to [0, 1] per variable, with the min and max of the
training set's observed points (`minmax`). Validation, test and the LLM must use the same range,
so train.py stores it in the checkpoint.

Classification labels use the same rules as the QA answers (facts.current_states) and come from
the observation. Ambiguous values are -100.

Auxiliary targets (aux_labels, AUX), one row per aircraft, NaN where a target does not apply:
  t_runway   s to the runway threshold, arrivals (labels.parquet land_in_s)
  t_exit     s until leaving the 60 NM area, departures (end_in_s)
  sep_now    smallest separation to another aircraft now, relative to the 3 NM / 1,000 ft standard:
             s = max(horizontal / 3 NM, |vertical| / 1,000 ft)
  sep_2min   the same over the true next 2 min (steps where both aircraft are tracked)
Pairs of arrivals to the same runway are left out of both separations, as in the risk questions
(qa.py risk_pairs). The model regresses aux_transform of them: log(1 + t / 60 s) and log(1 + s).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from facts import current_states, kinematics            # noqa: E402

COLUMNS = ["x_nm", "y_nm", "alt_ft"]
VERT = {"descending": 0, "level": 1, "climbing": 2}
SPEED = {"decelerating": 0, "constant": 1, "accelerating": 2}
AUX = ["t_runway", "t_exit", "sep_now", "sep_2min"]
PROX_NM, PROX_FT = 3.0, 1000.0
CHUNK = 200_000                                         # rows per chunk for whole-file passes


def minmax(path) -> np.ndarray:
    """(2, 3) array: per-variable min (row 0) and max (row 1) of the observed points."""
    obs = np.load(Path(path) / "traj_obs.npy", mmap_mode="r")
    lo, hi = np.full(3, np.inf, np.float32), np.full(3, -np.inf, np.float32)
    for k in range(0, len(obs), CHUNK):
        x = np.asarray(obs[k:k + CHUNK])
        lo, hi = np.minimum(lo, x.min((0, 1))), np.maximum(hi, x.max((0, 1)))
    return np.stack([lo, hi])


def delta_rms(path, norm: np.ndarray) -> np.ndarray:
    """(3,) per-variable RMS of the future displacement from the last observed point, normalized."""
    obs = np.load(Path(path) / "traj_obs.npy", mmap_mode="r")
    fut = np.load(Path(path) / "traj_fut.npy", mmap_mode="r")
    ss, n = np.zeros(3), np.zeros(3)
    for k in range(0, len(obs), CHUNK):
        d = (np.asarray(fut[k:k + CHUNK], np.float64) - obs[k:k + CHUNK, -1:]) / (norm[1] - norm[0])
        ok = ~np.isnan(d)
        ss += (np.where(ok, d, 0.0) ** 2).sum((0, 1))
        n += ok.sum((0, 1))
    return np.sqrt(ss / n)


def mean_point(path, norm: np.ndarray) -> np.ndarray:
    """(3,) per-variable mean of the observed points, normalized. Starting value of the traj head."""
    obs = np.load(Path(path) / "traj_obs.npy", mmap_mode="r")
    s = np.zeros(3)
    for k in range(0, len(obs), CHUNK):
        s += ((np.asarray(obs[k:k + CHUNK], np.float64) - norm[0]) / (norm[1] - norm[0])).sum((0, 1))
    return s / (len(obs) * obs.shape[1])


def state_labels(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observation (M, 21, 3) -> vertical and speed state labels (M,), (M,). Ambiguous is -100."""
    to_id = lambda cls, table: np.array([table.get(c, -100) if c is not None else -100 for c in cls], np.int64)
    vert, speed = [], []
    for k in range(0, len(obs), CHUNK):                 # kinematics() is float64 and 6 columns wide
        _, _, v, s = current_states(kinematics(obs[k:k + CHUNK]))
        vert.append(to_id(v, VERT))
        speed.append(to_id(s, SPEED))
    return np.concatenate(vert), np.concatenate(speed)


def _separation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """p (n, ..., 3), q (n, ..., 3) -> pairwise s = max(horizontal / 3 NM, |vertical| / 1,000 ft), (n, n, ...)."""
    d = p[:, None] - q[None]
    return np.maximum(np.hypot(d[..., 0], d[..., 1]) / PROX_NM, np.abs(d[..., 2]) / PROX_FT)


def aux_labels(path) -> np.ndarray:
    """(M, 4) float32 in AUX order, NaN where a target does not apply. Cached in <path>/aux_labels.npy."""
    path = Path(path)
    cache = path / "aux_labels.npy"
    if cache.exists():
        return np.load(cache)
    obs = np.load(path / "traj_obs.npy", mmap_mode="r")
    fut = np.load(path / "traj_fut.npy", mmap_mode="r")
    lab = pd.read_parquet(path / "labels.parquet", columns=["land_in_s", "end_in_s"])
    land, end = lab["land_in_s"].to_numpy(np.float32), lab["end_in_s"].to_numpy(np.float32)
    out = np.full((len(obs), len(AUX)), np.nan, np.float32)
    runways = {}
    with open(path / "scenes.jsonl") as f:
        for s in map(json.loads, f):
            r0, n = s["row0"], s["n_ac"]
            sl = slice(r0, r0 + n)
            side = np.array([a["side"] for a in s["aircraft"]])
            out[sl, 0] = np.where(side == "arr", land[sl], np.nan)
            out[sl, 1] = np.where(side == "dep", end[sl], np.nan)
            if n < 2:
                continue
            rw = np.array([runways.setdefault((a["airport"], a["runway"]), len(runways)) if a["side"] == "arr" else -1
                           for a in s["aircraft"]])
            skip = np.eye(n, dtype=bool) | ((rw[:, None] == rw[None]) & (rw[:, None] >= 0))
            now = np.where(skip, np.inf, _separation(np.asarray(obs[sl, -1]), np.asarray(obs[sl, -1]))).min(1)
            f2 = np.asarray(fut[sl])                                                # (n, 20, 3), NaN after the end
            later = _separation(f2, f2)                                             # (n, n, 20)
            later = np.where(np.isnan(later) | skip[..., None], np.inf, later).min((1, 2))
            out[sl, 2] = np.where(np.isfinite(now), now, np.nan)
            out[sl, 3] = np.where(np.isfinite(later), later, np.nan)
    np.save(cache, out)
    return out


def aux_transform(a: np.ndarray) -> np.ndarray:
    """Seconds -> log(1 + t / 60 s); separations -> log(1 + s). NaN stays NaN."""
    return np.concatenate([np.log1p(a[:, :2] / 60), np.log1p(a[:, 2:])], 1).astype(np.float32)


def aux_inverse(z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.expm1(z[:, :2]) * 60, np.expm1(z[:, 2:])], 1)


class SceneDataset(Dataset):
    def __init__(self, paths, norm: np.ndarray, aux: bool = False):
        """paths: one dataset directory or a list of them (scenes of all are used). norm: (2, 3) min / max
        from `minmax` of the training set. aux: also return the auxiliary targets (aux_transform)."""
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        self.parts, self.rows = [], []
        for k, p in enumerate(map(Path, paths)):
            obs = np.load(p / "traj_obs.npy", mmap_mode="r")
            part = {"obs": obs, "fut": np.load(p / "traj_fut.npy", mmap_mode="r")}
            part["vert"], part["speed"] = state_labels(obs)
            if aux:
                part["aux"] = aux_transform(aux_labels(p))
            self.parts.append(part)
            with open(p / "scenes.jsonl") as f:
                self.rows += [(k, s["row0"], s["n_ac"]) for s in map(json.loads, f)]
        self.n_aircraft = sum(len(part["obs"]) for part in self.parts)
        self.lo, self.span = norm[0], norm[1] - norm[0]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        k, r0, n = self.rows[i]
        part, sl = self.parts[k], slice(r0, r0 + n)
        out = {"obs": (np.asarray(part["obs"][sl]) - self.lo) / self.span,
               "fut": (np.asarray(part["fut"][sl]) - self.lo) / self.span,
               "vert": part["vert"][sl], "speed": part["speed"][sl]}
        if "aux" in part:
            out["aux"] = part["aux"][sl]
        return out


class SameNSampler(Sampler):
    """Batches of scenes with the same number of aircraft. Each epoch shuffles the order inside each
    group and the order of the batches.

    Aircraft counts that are rare (night, very busy periods) give batches smaller than batch_size.
    """

    def __init__(self, dataset: SceneDataset, batch_size: int, shuffle: bool = True, seed: int = 0):
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.groups = {}
        for i, row in enumerate(dataset.rows):
            self.groups.setdefault(row[-1], []).append(i)

    def _batches(self):
        out = []
        for idx in self.groups.values():
            idx = self.rng.permutation(idx) if self.shuffle else np.asarray(idx)
            out += [idx[k:k + self.batch_size].tolist() for k in range(0, len(idx), self.batch_size)]
        if self.shuffle:
            out = [out[k] for k in self.rng.permutation(len(out))]
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return sum(-(-len(v) // self.batch_size) for v in self.groups.values())


def collate(batch: list[dict]) -> dict:
    """Stack scenes with the same aircraft count. fut_mask: future steps before landing or exit.
    aux_mask: auxiliary targets that apply."""
    assert len({len(b["obs"]) for b in batch}) == 1, "use SameNSampler: a batch needs one aircraft count"
    fut = np.stack([b["fut"] for b in batch]).astype(np.float32)
    out = dict(obs=np.stack([b["obs"] for b in batch]).astype(np.float32),
               fut=np.nan_to_num(fut), fut_mask=~np.isnan(fut[..., 0]),
               vert=np.stack([b["vert"] for b in batch]), speed=np.stack([b["speed"] for b in batch]))
    if "aux" in batch[0]:
        aux = np.stack([b["aux"] for b in batch])
        out["aux"], out["aux_mask"] = np.nan_to_num(aux), ~np.isnan(aux)
    return {k: torch.from_numpy(v) for k, v in out.items()}
