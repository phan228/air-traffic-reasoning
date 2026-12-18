"""MAIFormer trajectory encoder pretraining: 2 min observed -> 2 min future + vertical / speed state.

The default device is the CPU. The server GPU is shared, so the GPU is used only with --device cuda.

    python -m encoder.train --out checkpoints/enc_v1 --max-steps 20          # short CPU test
    python -m encoder.train --train data/datasets/enc_2026_train --out checkpoints/enc_v1 --device cuda
    python -m encoder.train ... --out checkpoints/enc_v1 --resume checkpoints/enc_v1/last.pt  # same args
    python -m encoder.train --train data/datasets/enc_full_train_clean data/datasets/enc_2026_val_clean \
        --init checkpoints/enc_pd_d384_l4/best.pt --w-aux 0.1 --lr 1e-4 --epochs 30 --out checkpoints/enc_aux \
        --device cuda                     # add the auxiliary head to a trained encoder and keep training

--train takes one or more dataset directories; their scenes are used together. Without --init the
min-max range and delta_rms come from the first one.
--init starts from a trained checkpoint: same architecture, min-max range and delta_rms, the saved
Adam moments for the trained weights, and a new schedule (warmup, then cosine over --epochs). With
--w-aux > 0 the auxiliary head (encoder/data.py AUX) is added, its weights start at zero and its bias
at the mean target, so it starts at the mean and does not disturb the trained token in the first steps.

Validation metrics (every epoch)
  ade_nm / fde_nm       horizontal position error [NM]. ADE averages the available future steps,
                        FDE is the last step of aircraft whose 20 future steps all exist
  alt_ft                mean absolute altitude error [ft]
  now_nm / now_ft       horizontal / altitude error of the position head against the current (last
                        observed) position: how well the token holds where the aircraft is
  vert_acc / speed_acc  classification accuracy (ambiguous labels excluded)
  aux_<name>            with the auxiliary head: median absolute error of each AUX target, in seconds for
                        the times and in multiples of the standard for the separations
The checkpoint with the lowest val ade_nm is best.pt; with the auxiliary head, the lowest val loss
(which includes it). Checkpoints hold the min-max range (`norm`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import numpy as np

from encoder.data import AUX, COLUMNS, SameNSampler, SceneDataset, aux_inverse, collate, delta_rms, mean_point, minmax
from encoder.model import TrajEncoder, compute_loss


def to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def hms(s: float) -> str:
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


@torch.no_grad()
def evaluate(model, loader, device, span, weights) -> dict:
    """span: (3,) max - min, to turn normalized errors back into NM, NM, ft. weights: compute_loss weights."""
    model.eval()
    span = torch.as_tensor(span, device=device)
    s = dict(ade=0.0, ade_n=0, fde=0.0, fde_n=0, alt=0.0, now=0.0, now_alt=0.0, now_n=0, vert=0, vert_n=0,
             speed=0, speed_n=0, loss=0.0, b=0)
    aux_p, aux_t = [], []
    for batch in loader:
        batch = to(batch, device)
        out = model(batch["obs"])
        loss, _ = compute_loss(out, batch, **weights)
        if "aux" in out and "aux" in batch:
            aux_p.append(out["aux"].reshape(-1, len(AUX)).cpu().numpy())
            aux_t.append(torch.where(batch["aux_mask"], batch["aux"], torch.nan).reshape(-1, len(AUX)).cpu().numpy())
        s["loss"] += loss.item()
        s["b"] += 1
        m = batch["fut_mask"]
        d = (out["fut"] - batch["fut"]) * span
        xy = d[..., :2].norm(dim=-1)
        s["ade"] += (xy * m).sum().item()
        s["alt"] += (d[..., 2].abs() * m).sum().item()
        s["ade_n"] += m.sum().item()
        dn = (out["pos"] - batch["obs"][:, :, -1]) * span
        s["now"] += dn[..., :2].norm(dim=-1).sum().item()
        s["now_alt"] += dn[..., 2].abs().sum().item()
        s["now_n"] += dn[..., 0].numel()
        full = m.all(-1)
        s["fde"] += xy[..., -1][full].sum().item()
        s["fde_n"] += full.sum().item()
        for k in ("vert", "speed"):
            t = batch[k]
            ok = t >= 0
            s[k] += (out[f"{k}_logits"].argmax(-1)[ok] == t[ok]).sum().item()
            s[f"{k}_n"] += ok.sum().item()
    model.train()
    v = {"loss": s["loss"] / max(s["b"], 1), "ade_nm": s["ade"] / max(s["ade_n"], 1),
         "fde_nm": s["fde"] / max(s["fde_n"], 1), "alt_ft": s["alt"] / max(s["ade_n"], 1),
         "now_nm": s["now"] / max(s["now_n"], 1), "now_ft": s["now_alt"] / max(s["now_n"], 1),
         "vert_acc": s["vert"] / max(s["vert_n"], 1), "speed_acc": s["speed"] / max(s["speed_n"], 1)}
    if aux_p:
        err = np.abs(aux_inverse(np.concatenate(aux_p)) - aux_inverse(np.concatenate(aux_t)))
        for k, name in enumerate(AUX):
            v[f"aux_{name}"] = float(np.nanmedian(err[:, k]))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["data/datasets/aug_train"], help="one or more dataset dirs")
    ap.add_argument("--val", default="data/datasets/aug_val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", help="the GPU is used only when this is cuda")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64, help="scenes per batch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500, help="learning-rate warmup steps")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--head", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--w-vert", type=float, default=0.1)
    ap.add_argument("--w-speed", type=float, default=0.1)
    ap.add_argument("--w-pos", type=float, default=1.0, help="current-position loss")
    ap.add_argument("--w-aux", type=float, default=0.0, help="auxiliary head loss; > 0 adds the head")
    ap.add_argument("--init", help="start from this trained checkpoint (new optimizer and schedule)")
    ap.add_argument("--max-steps", type=int, help="stop at this step (for tests)")
    ap.add_argument("--resume", help="continue from this checkpoint (last.pt) with the same arguments")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True        # TF32 matmuls on Ampere; ample precision here
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_aux = len(AUX) if a.w_aux > 0 else 0
    if a.init:                                          # architecture and normalization of the trained model
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        cfg = dict(init["config"]) | {"n_aux": n_aux}
        norm_d = init["norm"]
        norm = np.array([norm_d["min"], norm_d["max"]], np.float32)
        rms = np.array(norm_d["delta_rms"])
    else:
        cfg = dict(obs_len=21, fut_len=20, n_var=3, d_model=a.d_model, head=a.head, d_ff=a.d_ff,
                   num_layers=a.layers, dropout=a.dropout, n_aux=n_aux)
        norm = minmax(a.train[0])
        rms = delta_rms(a.train[0], norm)
        norm_d = {"columns": COLUMNS, "min": norm[0].tolist(), "max": norm[1].tolist(), "delta_rms": rms.tolist()}
    weights = dict(w_vert=a.w_vert, w_speed=a.w_speed, w_pos=a.w_pos, w_aux=a.w_aux)
    with open(out / "config.json", "w") as f:
        json.dump({"model": cfg, "norm": norm_d, "args": vars(a)}, f, indent=1)
    tr, va = SceneDataset(a.train, norm, aux=n_aux > 0), SceneDataset(a.val, norm, aux=n_aux > 0)
    tl = DataLoader(tr, batch_sampler=SameNSampler(tr, a.batch_size, seed=a.seed), collate_fn=collate,
                    num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    vl = DataLoader(va, batch_sampler=SameNSampler(va, a.batch_size, shuffle=False), collate_fn=collate,
                    num_workers=a.workers, persistent_workers=a.workers > 0)
    model = TrajEncoder(**cfg)
    model.delta_rms.copy_(torch.as_tensor(rms))
    if a.init:
        missing, unexpected = model.load_state_dict(init["model"], strict=False)
        assert not unexpected and all(k.startswith("aux_head.") for k in missing), (missing, unexpected)
        print(f"init {a.init} (epoch {init['epoch']}) · new: {', '.join(missing) or 'nothing'}", flush=True)
    else:
        with torch.no_grad():                           # position output starts at the mean position
            model.pos_head.bias.copy_(torch.as_tensor(mean_point(a.train[0], norm) / rms))
    if n_aux and not a.resume:                          # auxiliary output starts at the mean target
        with torch.no_grad():
            model.aux_head.weight.zero_()
            model.aux_head.bias.copy_(torch.as_tensor(np.nanmean(np.concatenate([p["aux"] for p in tr.parts]), 0)))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    if a.init and not a.resume and "opt" in init:       # keep the Adam moments of the trained weights
        saved = init["opt"]["state"]
        trained = [p for name, p in model.named_parameters() if not name.startswith("aux_head.")]
        for i, p in enumerate(trained):
            if i in saved:
                opt.state[p] = {k: v if k == "step" else v.to(device) for k, v in saved[i].items()}
    total = a.max_steps or a.epochs * len(tl)
    rewarm = 0                                          # warmup restarts here if the Adam state was not saved
    lr_at = lambda s: min(1.0, (s + 1 - rewarm) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    step, best, start = 0, float("inf"), 1
    if a.resume:
        state = torch.load(a.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        start = state["epoch"] + 1
        step = state.get("step", state["epoch"] * len(tl))
        if "best" in state:
            best = state["best"]
        elif (out / "best.pt").exists():
            best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)["val"]["ade_nm"]
        if "opt" in state:
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
        else:                                           # older checkpoints hold only the model
            rewarm = step
            sched.last_epoch = step
            for g in opt.param_groups:
                g["lr"] = a.lr * lr_at(step)
        for _ in range(start - 1):                      # same batch order as an uninterrupted run
            tl.batch_sampler._batches()
        print(f"resume {a.resume} · epoch {start} step {step} · best val ADE {best:.3f} NM · "
              f"{'optimizer restored' if 'opt' in state else f'new optimizer, {a.warmup} warmup steps'}", flush=True)
    print(f"train {len(tr):,} scenes / {tr.n_aircraft:,} aircraft / {len(tl):,} batches · "
          f"val {len(va):,} scenes · params {sum(p.numel() for p in model.parameters()):,} · {device}\n"
          f"min-max {json.dumps(norm_d)}", flush=True)

    t0 = time.time()
    for epoch in range(start, a.epochs + 1):
        te = time.time()
        run = {"traj": 0.0, "pos": 0.0, "vert": 0.0, "speed": 0.0} | ({"aux": 0.0} if n_aux else {})
        bar = tqdm(tl, desc=f"epoch {epoch}/{a.epochs}", leave=False, dynamic_ncols=True, mininterval=2)
        for n, batch in enumerate(bar, 1):
            batch = to(batch, device)
            loss, parts = compute_loss(model(batch["obs"]), batch, **weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for k in run:
                run[k] += parts[k]
            if n % 50 == 0:
                bar.set_postfix({k: f"{v / n:.4f}" for k, v in run.items()})
            if a.max_steps and step >= a.max_steps:
                break
        bar.close()
        t_train = time.time() - te
        v = evaluate(model, vl, device, norm[1] - norm[0], weights)
        elapsed = time.time() - t0
        aux_txt = ""
        if n_aux:
            aux_txt = (f" · train aux {run['aux'] / n:.4f} · val median err t_runway {v['aux_t_runway']:.0f} s "
                       f"t_exit {v['aux_t_exit']:.0f} s sep_now {v['aux_sep_now']:.2f} sep_2min {v['aux_sep_2min']:.2f}")
        print(f"epoch {epoch:3d} step {step:7d} · train traj {run['traj'] / n:.4f} pos {run['pos'] / n:.4f} "
              f"vert {run['vert'] / n:.3f} speed {run['speed'] / n:.3f} · "
              f"val ADE {v['ade_nm']:.3f} NM FDE {v['fde_nm']:.3f} NM now {v['now_nm']:.3f} NM {v['now_ft']:.0f} ft "
              f"alt {v['alt_ft']:.0f} ft vert {v['vert_acc']:.1%} speed {v['speed_acc']:.1%}{aux_txt} · "
              f"{t_train:.0f}+{time.time() - te - t_train:.0f} s · elapsed {hms(elapsed)} · "
              f"ETA {hms(elapsed / (epoch - start + 1) * (a.epochs - epoch))}", flush=True)
        score = v["loss"] if n_aux else v["ade_nm"]       # with the auxiliary head, best by val loss
        is_best = score < best
        best = min(best, score)
        state = {"model": model.state_dict(), "config": cfg, "norm": norm_d, "epoch": epoch, "val": v,
                 "step": step, "best": best, "opt": opt.state_dict(), "sched": sched.state_dict()}
        torch.save(state, out / "last.pt")
        if is_best:
            torch.save(state, out / "best.pt")
        if a.max_steps and step >= a.max_steps:
            break
    print(f"done · best val {'loss' if n_aux else 'ADE'} {best:.4f} · {hms(time.time() - t0)} → {out}")


if __name__ == "__main__":
    main()
