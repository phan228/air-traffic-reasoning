"""Trajectory-encoder figures for the talk: test-day accuracy, a prediction map and a short prediction video.

  python viz/encoder_viz.py metrics                       # -> viz/fig/encoder_metrics.json
  python viz/encoder_viz.py map 2026-08-20 2743           # -> viz/fig/encoder_pred_map.png
  python viz/encoder_viz.py video 2026-08-20 2743 40      # -> viz/fig/encoder_pred.mp4 (+ poster)

Uses the T5-aligned encoder (the one the LLMs read) on CPU. Metrics: the 2-min future path (pos + traj heads) and the
remaining flight time (aux head: time to the runway threshold for arrivals, time to leave the 60 NM area for
departures). Map / video: the predicted path only, with a data block (name, altitude, ground speed) per aircraft;
2743 on Aug 20 starts a 20-min window with low path error. Truth comes from the day's scene files. Test days only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "viz"))
import build_dataset as B  # noqa: E402
import render as R  # noqa: E402
from encoder.data import aux_inverse  # noqa: E402
from llm.model import load_encoder  # noqa: E402
from scenes import get_scene  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Arial"
R.plt.rcParams["font.family"] = "Arial"

ENC = ROOT / "checkpoints/enc_t5align_full/best.pt"
OUT = ROOT / "viz" / "fig"
TEST_DAYS = ["2026-08-06", "2026-08-20"]
NAVY, PRED, TRUTH = "#1F3864", "#C0504D", "#5B6770"
torch.set_num_threads(8)
ENCODER, NORM = load_encoder(ENC, "cpu")


def predict(obs):
    """obs (N, 21, 3) NM/NM/ft -> future (N, 20, 3) in NM/NM/ft, remaining time (N, 2) s [to runway, to exit]."""
    x = (np.nan_to_num(obs.astype(np.float32)) - NORM[0]) / (NORM[1] - NORM[0])
    with torch.no_grad():
        out = ENCODER(torch.from_numpy(x)[None])
    fut = out["fut"][0].numpy() * (NORM[1] - NORM[0]) + NORM[0]
    t = aux_inverse(out["aux"][0].numpy())[:, :2]
    return fut, t


def truth_time(ac):
    """(N, 2) true s to the runway (arrivals) / to the 60 NM exit (departures), NaN where it does not apply."""
    t = np.full((len(ac), 2), np.nan)
    arr = (ac.side == "arr").to_numpy()
    t[arr, 0] = ac.land_in_s.to_numpy(float)[arr]
    t[~arr, 1] = ac.end_in_s.to_numpy(float)[~arr]
    t[t <= 0] = np.nan
    return t


def metrics(every=10):
    ade, fde, dalt, err_rwy, err_exit, rel = [], [], [], [], [], []
    n_sc = 0
    for date in TEST_DAYS:
        day = B.load_day(date)
        for i in range(0, len(day.scenes), every):
            sc = get_scene(day, i)
            obs, fut = sc["obs"][..., :3], sc["fut"][..., :3]
            if np.isnan(obs).any():
                continue
            pf, pt = predict(obs)
            ok = ~np.isnan(fut[..., 0])
            d = np.hypot(pf[..., 0] - fut[..., 0], pf[..., 1] - fut[..., 1])
            full = ok.all(1)
            ade += list(np.nanmean(np.where(ok, d, np.nan), 1)[ok.any(1)])
            fde += list(d[full, -1])
            dalt += list(np.abs(pf[full, -1, 2] - fut[full, -1, 2]))
            tt = truth_time(sc["aircraft"])
            for k, bucket in ((0, err_rwy), (1, err_exit)):
                m = ~np.isnan(tt[:, k]) & (tt[:, k] < 3600)
                bucket += list(np.abs(pt[m, k] - tt[m, k]))
                rel += list(np.abs(pt[m, k] - tt[m, k]) / tt[m, k])
            n_sc += 1
        print(date, n_sc, flush=True)
    res = {"scenes": n_sc, "aircraft": len(ade), "ade_nm_median": float(np.median(ade)), "fde_nm_median": float(np.median(fde)),
           "alt2min_ft_median": float(np.median(dalt)), "t_runway_s_median": float(np.median(err_rwy)),
           "t_runway_n": len(err_rwy), "t_exit_s_median": float(np.median(err_exit)), "t_exit_n": len(err_exit),
           "time_rel_median": float(np.median(rel))}
    json.dump(res, open(OUT / "encoder_metrics.json", "w"), indent=1)
    print(res)


BOX_NM = 20.0
RED = "#C0392B"


def setup(fig_w, fig_h):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    corners = np.array(R.merc_xy([-BOX_NM * fig_w / fig_h, BOX_NM * fig_w / fig_h], [-BOX_NM, BOX_NM])).T
    x0, x1, y0, y1 = corners[0, 0], corners[1, 0], corners[0, 1], corners[1, 1]
    img, ext = R.basemap(x0, x1, y0, y1, z=10)
    return fig, ax, (img, ext, (x0, x1, y0, y1))


def ground_speed(o):
    """kt from the last 12 s of a (21, 3) track."""
    return float(np.hypot(*(o[-1, :2] - o[-3, :2])) / 12.0 * 3600.0)


def place_blocks(ax, pts, texts, colors, fontsize, avoid, prev=None, keys=None):
    """Greedy placement of multi-line labels: try offsets around each point (the previous frame's choice first), keep
    the first box that hits no placed label, no avoid point and stays inside the axes. Returns {key: offset index}."""
    fig = ax.figure
    to_px = ax.transData.transform
    pp = to_px(np.asarray(pts))
    av = to_px(np.asarray(avoid)) if len(avoid) else np.zeros((0, 2))
    px_pt = fig.dpi / 72
    cw, lh = fontsize * 0.56 * px_pt, fontsize * 1.22 * px_pt
    bb = ax.get_window_extent()
    offs = []
    for r in (9, 20, 34, 50):
        for ang in (35, -35, 145, -145, 90, -90, 0, 180):
            offs.append((r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))))
    placed, choice = [], {}
    for i in np.argsort(pp[:, 1])[::-1]:
        lines = texts[i].split("\n")
        w, h = max(len(l) for l in lines) * cw + 6, len(lines) * lh + 4
        order = list(range(len(offs)))
        if prev is not None and keys is not None and keys[i] in prev:
            order.remove(prev[keys[i]]); order.insert(0, prev[keys[i]])
        best = None
        for k in order:
            dx, dy = offs[k]
            bx0 = pp[i, 0] + dx if dx >= 0 else pp[i, 0] + dx - w
            by0 = pp[i, 1] + dy if dy >= 0 else pp[i, 1] + dy - h
            if abs(dx) < 1e-6:
                bx0 = pp[i, 0] - w / 2
            box = (bx0, by0, bx0 + w, by0 + h)
            if box[0] < bb.x0 + 3 or box[2] > bb.x1 - 3 or box[1] < bb.y0 + 3 or box[3] > bb.y1 - 3:
                continue
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed):
                continue
            if len(av) and ((av[:, 0] > box[0] - 2) & (av[:, 0] < box[2] + 2) & (av[:, 1] > box[1] - 2) & (av[:, 1] < box[3] + 2)).any():
                continue
            best = (k, box)
            break
        if best is None:
            continue                                   # no free spot: leave this aircraft unlabeled
        k, box = best
        placed.append(box)
        if keys is not None:
            choice[keys[i]] = k
        ax.annotate(texts[i], xy=pts[i], xytext=((box[0] + 3 - pp[i, 0]) / px_pt, (box[1] + 2 - pp[i, 1]) / px_pt),
                    textcoords="offset points", fontsize=fontsize, color=colors[i], va="bottom", ha="left",
                    linespacing=1.05, zorder=8, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=colors[i], lw=0.6, alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.7, shrinkA=0, shrinkB=4))
    return choice


def draw(ax, bg, sc, names=None, title=None, prev=None):
    """One scene: last 2 min (arrival teal / departure amber), latest point as a circle, the encoder's 2-min prediction
    (red) and what happened (grey dashed); a data block per aircraft inside the frame: name, altitude, ground speed."""
    img, ext, (x0, x1, y0, y1) = bg
    ax.clear()
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_axis_off()
    obs, fut = sc["obs"][..., :3], sc["fut"][..., :3]
    pf, _ = predict(obs)
    ac = sc["aircraft"]
    side = ac.side.to_numpy()
    pts, texts, cols, keys, avoid = [], [], [], [], []
    for n in range(len(obs)):
        col = R.ARR if side[n] == "arr" else R.DEP
        mx, my = R.merc_xy(obs[n, :, 0], obs[n, :, 1])
        ax.plot(mx, my, color=col, lw=2.0, alpha=0.95, zorder=3, solid_capstyle="round")
        f = np.vstack([obs[n, -1:, :2], fut[n, :, :2]])
        f = f[~np.isnan(f[:, 0])]
        tx, ty = R.merc_xy(f[:, 0], f[:, 1])
        ax.plot(tx, ty, color=TRUTH, lw=1.5, ls=(0, (2.2, 1.6)), zorder=3.5)
        p = np.vstack([obs[n, -1:, :2], pf[n, :, :2]])
        px, py = R.merc_xy(p[:, 0], p[:, 1])
        ax.plot(px, py, color=RED, lw=2.0, zorder=4, solid_capstyle="round")
        ax.annotate("", xy=(px[-1], py[-1]), xytext=(px[-3], py[-3]), zorder=4,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=RED, lw=0, shrinkA=0, shrinkB=0))
        ax.plot(mx[-1], my[-1], "o", ms=7.5, color=col, mec="white", mew=1.3, zorder=6)
        avoid += list(zip(mx[::2], my[::2])) + list(zip(px[::3], py[::3])) + list(zip(tx[::3], ty[::3]))
        if x0 < mx[-1] < x1 and y0 < my[-1] < y1:
            name = names[ac.flight_id.iloc[n]] if names else f"AC{int(ac.ac.iloc[n])}"
            pts.append((float(mx[-1]), float(my[-1])))
            texts.append(f"{name}\n{round(obs[n, -1, 2] / 100) * 100:,.0f} ft\n{ground_speed(obs[n]):.0f} kt")
            cols.append(col); keys.append(name)
    R.draw_airports(ax, 9)
    apt = [tuple(np.ravel(R.merc_xy([x], [y]))) for x, y in R.APTS.values()]
    avoid += apt + [(a[0] + d, a[1] - 900) for a in apt for d in (600, 1800, 3000)]
    if title:
        ax.text(0.015, 0.975, title, transform=ax.transAxes, fontsize=10, weight="bold", color=NAVY, va="top",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C9D3E0", alpha=0.95), zorder=10)
        avoid += [tuple(ax.transData.inverted().transform(ax.transAxes.transform((u, v))))
                  for u in np.linspace(0.01, 0.6, 12) for v in (0.93, 0.96, 0.99)]
    avoid += [tuple(ax.transData.inverted().transform(ax.transAxes.transform((u, v))))      # legend, lower right
              for u in np.linspace(0.74, 0.995, 10) for v in np.linspace(0.005, 0.19, 6)]
    return place_blocks(ax, pts, texts, cols, 8.4, avoid, prev, keys)


def legend(ax):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=R.ARR, lw=2.2, label="Arrival, last 2 min"),
         Line2D([], [], color=R.DEP, lw=2.2, label="Departure, last 2 min"),
         Line2D([], [], ls="none", marker="o", ms=7, color="#6B7785", mec="white", label="Latest observed position"),
         Line2D([], [], color=RED, lw=2.2, label="Prediction, next 2 min"),
         Line2D([], [], color=TRUTH, lw=1.6, ls=(0, (2.2, 1.6)), label="Actual, next 2 min")]
    ax.legend(handles=h, loc="lower right", fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="#C9D3E0").set_zorder(11)


def stable_names(day, i0, n):
    """flight_id -> 'AC<k>' numbered by first appearance in scenes i0..i0+n-1 (scene names are random per scene)."""
    names = {}
    for i in range(i0, i0 + n):
        for f in get_scene(day, i)["aircraft"].flight_id:
            names.setdefault(f, f"AC{len(names) + 1}")
    return names


def make_map(date, idx):
    day = B.load_day(date)
    sc = get_scene(day, int(idx))
    fig, ax, bg = setup(7.2, 5.4)
    draw(ax, bg, sc, title=f"{date} {R.local(sc['t0'])[:5]} EDT · test day")
    legend(ax)
    fig.savefig(OUT / "encoder_pred_map.png", dpi=200)
    print("->", OUT / "encoder_pred_map.png")


def make_video(date, idx0, n, fps=2):
    day = B.load_day(date)
    i0, n = int(idx0), int(n)
    names = stable_names(day, i0, n)
    fig, ax, bg = setup(7.2, 5.4)
    w = FFMpegWriter(fps=fps, bitrate=3000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    out = OUT / "encoder_pred.mp4"
    prev = None
    with w.saving(fig, str(out), dpi=160):
        for i in range(i0, i0 + n):
            sc = get_scene(day, i)
            prev = draw(ax, bg, sc, names, title=f"{date} {R.local(sc['t0'])} · test day", prev=prev)
            legend(ax)
            w.grab_frame()
            if i == i0:
                fig.savefig(OUT / "encoder_pred_poster.png", dpi=160)
    print("->", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "metrics":
        metrics()
    elif cmd == "map":
        make_map(*sys.argv[2:4])
    elif cmd == "video":
        make_video(*sys.argv[2:5])
