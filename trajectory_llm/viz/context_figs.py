"""Context figures for the talk (Arial): a radar-style picture of a busy scene and the data-coverage map.

  python viz/context_figs.py radar 2026-08-20 1692      # -> viz/fig/radar_scene.png
  python viz/context_figs.py coverage 2026-08-20         # -> viz/fig/coverage_map.png
  python viz/context_figs.py static 2026-08-20 632       # -> viz/fig/scene_2026-08-20_0632.png
  python viz/context_figs.py scene 2026-08-20 1692       # -> viz/fig/data_scene.png (one busy scene)
  python viz/context_figs.py example 2026-08-20 632 1 4 8   # -> fig/example_2026-08-20_0632.png, Q1..Q3 rings
  python viz/context_figs.py icon 2026-08-20 632 1 8 6 4    # -> fig/input_tracks.png (a few tracks, no map)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "viz"))
import build_dataset as B  # noqa: E402
import render as R  # noqa: E402
from scenes import get_scene  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Arial"
OUT = ROOT / "viz" / "fig"


def radar(date, idx):
    day = B.load_day(date)
    sc = get_scene(day, int(idx))
    obs = sc["obs"][..., :3]
    BG, RING, TGT, TXT = "#0E1A14", "#2E4A3A", "#7CF29C", "#D8F5E1"
    fig = plt.figure(figsize=(6.4, 6.4), dpi=200, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    lim = 46
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.set_axis_off()
    t = np.linspace(0, 2 * np.pi, 361)
    for r in (10, 20, 30, 40, 50, 60):
        ax.plot(r * np.cos(t), r * np.sin(t), color=RING, lw=0.8, zorder=1)
        ax.text(r * np.cos(np.radians(58)), r * np.sin(np.radians(58)), f"{r}", color=RING, fontsize=7, ha="center", va="center", zorder=1)
    for a in range(0, 360, 30):
        ax.plot([0, 60 * np.sin(np.radians(a))], [0, 60 * np.cos(np.radians(a))], color=RING, lw=0.5, zorder=1, alpha=0.6)
    for k, (x, y) in R.APTS.items():
        ax.plot(x, y, marker="+", ms=9, mew=1.6, color="#9FB8A8", zorder=2)
        ax.text(x + 1.0, y - 2.4, k, color="#9FB8A8", fontsize=8, weight="bold", zorder=2)
    for n in range(len(obs)):
        p = obs[n]
        hist = p[-21::4]
        ax.plot(hist[:-1, 0], hist[:-1, 1], "o", ms=1.6, color=TGT, alpha=0.55, zorder=3)
        ax.plot(p[-1, 0], p[-1, 1], "s", ms=3.2, color=TGT, zorder=4)
        gs = np.hypot(*(p[-1, :2] - p[-2, :2])) / 6 * 3600
        dz = p[-1, 2] - p[-6, 2]
        arrow = "↑" if dz > 150 else ("↓" if dz < -150 else " ")
        ac = int(sc["aircraft"].ac.iloc[n])
        dx, dy = (2.2, 1.4) if n % 2 == 0 else (-2.2, 1.4)
        ha = "left" if dx > 0 else "right"
        ax.plot([p[-1, 0], p[-1, 0] + dx * 0.85], [p[-1, 1], p[-1, 1] + dy * 0.85], color=TGT, lw=0.6, zorder=3)
        ax.text(p[-1, 0] + dx, p[-1, 1] + dy, f"AC{ac}\n{p[-1, 2] / 100:03.0f}{arrow} {gs / 10:02.0f}", color=TXT,
                fontsize=5.6, ha=ha, va="bottom", linespacing=1.05, zorder=5)
    ax.text(-lim + 1.5, lim - 1.5, f"{len(obs)} aircraft within 60 NM\nNew York, {date}, {R.local(sc['t0'])[:5]} EDT",
            color=TXT, fontsize=9.5, weight="bold", va="top", linespacing=1.4, zorder=8,
            bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=RING, alpha=0.95))
    ax.text(lim - 1.5, -lim + 1.5, "data block: tag / altitude (100 ft) / ground speed (10 kt)", color="#9FB8A8", fontsize=6.5,
            ha="right", va="bottom")
    fig.savefig(OUT / "radar_scene.png", dpi=200, facecolor=BG)
    print("->", OUT / "radar_scene.png")


def coverage(date, every=20):
    day = B.load_day(date)
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    lim = 64
    c = np.array(R.merc_xy([-lim, lim], [-lim, lim])).T
    x0, x1, y0, y1 = c[0, 0], c[1, 0], c[0, 1], c[1, 1]
    img, ext = R.basemap(x0, x1, y0, y1, z=8)
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_axis_off()
    for i in range(0, len(day.scenes), every):
        sc = get_scene(day, i)
        obs = sc["obs"][..., :3]
        side = sc["aircraft"].side.to_numpy()
        for n in range(len(obs)):
            mx, my = R.merc_xy(obs[n, :, 0], obs[n, :, 1])
            ax.plot(mx, my, color=R.ARR if side[n] == "arr" else R.DEP, lw=0.6, alpha=0.35, zorder=2)
    t = np.linspace(0, 2 * np.pi, 361)
    mx, my = R.merc_xy(60 * np.cos(t), 60 * np.sin(t))
    ax.plot(mx, my, color="#1F3864", lw=1.6, ls=(0, (5, 3)), zorder=3)
    lx, ly = R.merc_xy([60 * np.cos(np.radians(-40))], [60 * np.sin(np.radians(-40))])
    ax.text(lx[0], ly[0], " 60 NM", color="#1F3864", fontsize=10, weight="bold", zorder=4)
    for k, (x, y) in R.APTS.items():
        px, py = R.merc_xy([x], [y])
        ax.plot(px, py, "s", ms=6, color="#1B2A41", zorder=5)
        ax.annotate(k, (px[0], py[0]), xytext=(5, -11), textcoords="offset points", fontsize=9, weight="bold", color="#1B2A41",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=R.ARR, lw=2, label="Arrivals"), Line2D([], [], color=R.DEP, lw=2, label="Departures")],
              loc="lower left", fontsize=9, frameon=True, framealpha=0.95, edgecolor="#C9D3E0")
    fig.savefig(OUT / "coverage_map.png", dpi=200)
    print("->", OUT / "coverage_map.png")


def flight_tracks(day, idx):
    """Whole track (x, y) inside the area of every flight in scene idx, in the scene's aircraft order."""
    sc = day.scenes.iloc[int(idx)]
    m = day.members.iloc[sc.m0: sc.m0 + sc.n_ac]
    fl = day.flights.iloc[m.fi.to_numpy()]
    pts = np.asarray(day.points)
    return [pts[r0: r0 + n, :2] for r0, n in zip(fl.r0.to_numpy(), fl.n.to_numpy())]


def scene(date, idx):
    """One busy scene over the whole area: the last 2 min of every aircraft (the model input) in bold, the same
    flights' whole tracks faint for context."""
    day = B.load_day(date)
    sc = get_scene(day, int(idx))
    obs = sc["obs"][..., :3]
    side = sc["aircraft"].side.to_numpy()
    full = flight_tracks(day, idx)
    fig = plt.figure(figsize=(6.0, 6.0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    lim = 64
    c = np.array(R.merc_xy([-lim, lim], [-lim, lim])).T
    x0, x1, y0, y1 = c[0, 0], c[1, 0], c[0, 1], c[1, 1]
    img, ext = R.basemap(x0, x1, y0, y1, z=8)
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_axis_off()
    t = np.linspace(0, 2 * np.pi, 361)
    mx, my = R.merc_xy(60 * np.cos(t), 60 * np.sin(t))
    ax.plot(mx, my, color="#1F3864", lw=1.4, ls=(0, (5, 3)), zorder=2)
    lx, ly = R.merc_xy([60 * np.cos(np.radians(-40))], [60 * np.sin(np.radians(-40))])
    ax.text(lx[0], ly[0], " 60 NM", color="#1F3864", fontsize=10, weight="bold", zorder=4)
    for n in range(len(obs)):
        col = R.ARR if side[n] == "arr" else R.DEP
        fx, fy = R.merc_xy(full[n][:, 0], full[n][:, 1])
        ax.plot(fx, fy, color=col, lw=0.8, alpha=0.3, zorder=2)
        ox, oy = R.merc_xy(obs[n, :, 0], obs[n, :, 1])
        ax.plot(ox, oy, color=col, lw=2.6, zorder=3, solid_capstyle="round")
        ax.plot(ox[-1], oy[-1], "o", ms=5, color=col, mec="white", mew=0.9, zorder=4)
    for k, (x, y) in R.APTS.items():
        px, py = R.merc_xy([x], [y])
        ax.plot(px, py, "s", ms=6, color="#1B2A41", zorder=5)
        ax.annotate(k, (px[0], py[0]), xytext=(5, -11), textcoords="offset points", fontsize=9, weight="bold", color="#1B2A41",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    ax.text(0.02, 0.98, f"One scene: {date}, {R.local(sc['t0'])[:5]} EDT\n{len(obs)} aircraft", transform=ax.transAxes,
            fontsize=10, weight="bold", color="#1F3864", va="top", linespacing=1.35, zorder=6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C9D3E0", alpha=0.95))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=R.ARR, lw=2.6, label="Arrival: last 2 min (model input)"),
                       Line2D([], [], color=R.DEP, lw=2.6, label="Departure: last 2 min (model input)"),
                       Line2D([], [], color="#7F8C99", lw=1, alpha=0.6, label="Whole track of the same flights")],
              loc="lower left", fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="#C9D3E0")
    fig.savefig(OUT / "data_scene.png", dpi=200)
    print("->", OUT / "data_scene.png")


def example(date, idx, *qac):
    """Static scene with the aircraft of questions Q1, Q2, ... ringed in red and named 'Q<k>' in their label."""
    day = B.load_day(date)
    sc = get_scene(day, int(idx))
    obs = sc["obs"][..., :3]
    a = sc["aircraft"]
    q = {int(v): k + 1 for k, v in enumerate(qac)}
    tr = [R.merc_xy(o[:, 0], o[:, 1]) for o in obs]
    allp = np.vstack([np.c_[x, y] for x, y in tr] + [np.c_[R.merc_xy(*np.array(list(R.APTS.values())).T)]])
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=200)
    box = R.frame_box(allp, 7.2 / 6.0)
    img, ext = R.basemap(*box)
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9AA5B1")
    R.draw_airports(ax, 9)
    QC = "#C00000"
    pts, texts, cols = [], [], []
    for (mx, my), r, o in zip(tr, a.itertuples(), obs):
        c = R.ARR if r.side == "arr" else R.DEP
        ax.plot(mx, my, color=c, lw=2.2, zorder=3, solid_capstyle="round", alpha=0.9)
        ax.plot(mx[-1], my[-1], marker="o", ms=6.5, color=c, mec="white", mew=1.1, zorder=5)
        k = q.get(int(r.ac))
        if k:
            ax.plot(mx[-1], my[-1], marker="o", ms=21, mfc="none", mec=QC, mew=2.2, zorder=6)
        pts.append((mx[-1], my[-1]))
        texts.append((f"Q{k}: " if k else "") + f"AC{r.ac} {o[-1, 2]:,.0f} ft")
        cols.append(QC if k else c)
    fig.tight_layout(pad=0.2)
    R.place_labels(ax, pts, texts, cols, 8.5)
    ax.text(0.01, 0.99, f"{date} {R.local(sc['t0'])[:5]} EDT (test day) · last 2 min · dot = now", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=R.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=R.ARR, lw=2.5, label="arrival"), Line2D([], [], color=R.DEP, lw=2.5, label="departure"),
           Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=QC, mew=2, label="aircraft in the question")]
    ax.legend(handles=leg, loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    out = OUT / f"example_{date}_{int(idx):04d}.png"
    fig.savefig(out, dpi=200)
    print("->", out)


def icon(date, idx, *acs):
    """A few aircraft's last 2 min on white (no map), named AC1.. in the order given: the 'input' picture."""
    day = B.load_day(date)
    sc = get_scene(day, int(idx))
    obs = sc["obs"][..., :3]
    a = sc["aircraft"]
    rows = [int(np.flatnonzero(a.ac.to_numpy() == int(v))[0]) for v in acs]
    fig = plt.figure(figsize=(2.6, 2.0), dpi=300)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    allp = np.vstack([obs[r, :, :2] for r in rows])
    cx, cy = (allp.max(0) + allp.min(0)) / 2
    hx, hy = np.ptp(allp[:, 0]) / 2 * 1.12 + 1.2, np.ptp(allp[:, 1]) / 2 * 1.12 + 1.2
    hx, hy = (hy * 1.3, hy) if hx / hy < 1.3 else (hx, hx / 1.3)
    ax.set_xlim(cx - hx, cx + hx); ax.set_ylim(cy - hy, cy + hy); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C9D3E0")
    for k, r in enumerate(rows):
        c = R.ARR if a.side.iloc[r] == "arr" else R.DEP
        ax.plot(obs[r, :, 0], obs[r, :, 1], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(obs[r, -1, 0], obs[r, -1, 1], "o", ms=5.5, color=c, mec="white", mew=0.9)
        ax.annotate(f"AC{k + 1}", (obs[r, -1, 0], obs[r, -1, 1]), xytext=(4, 3), textcoords="offset points",
                    fontsize=8, weight="bold", color=c)
    fig.savefig(OUT / "input_tracks.png", dpi=300, transparent=False, facecolor="white")
    print("->", OUT / "input_tracks.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "radar":
        radar(*sys.argv[2:4])
    elif cmd == "coverage":
        coverage(sys.argv[2])
    elif cmd == "static":
        R.static(sys.argv[2], int(sys.argv[3]), str(OUT / f"scene_{sys.argv[2]}_{int(sys.argv[3]):04d}.png"))
    elif cmd == "scene":
        scene(*sys.argv[2:4])
    elif cmd == "example":
        example(*sys.argv[2:])
    elif cmd == "icon":
        icon(*sys.argv[2:])
