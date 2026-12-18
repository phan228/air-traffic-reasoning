"""Report version of Fig. 2 (vector, Arial, overview palette): one whole scene, and the encoder's 2-min predictions.

  CUDA_VISIBLE_DEVICES="" python report/make_maps.py compute   # encoder on CPU -> report/fig_data_maps.npz
  python report/make_maps.py plot                               # -> report/figs/maps.pdf (from the cache only)

Left: 2026-08-20 scene 1692 . Right: 2026-08-20 scene 2743 , with
the T5-aligned encoder's predicted path and what happened; no data blocks, so it stays legible at text width.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "report" / "fig_data_maps.npz"
OUT = ROOT / "report" / "figs"
LEFT, RIGHT, DATE = 1692, 2743, "2026-08-20"
LIM_L, BOX_R = 64, 20  # NM: half-size of the left map, half-height of the right map


def compute():
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "viz"))
    import build_dataset as B
    import render as R
    from scenes import get_scene
    import encoder_viz as E          # loads the T5-aligned encoder on CPU
    from context_figs import flight_tracks
    day = B.load_day(DATE)
    d = {}
    # left: the whole scene
    sc = get_scene(day, LEFT)
    obs = sc["obs"][..., :3]
    mx, my = R.merc_xy(obs[..., 0].ravel(), obs[..., 1].ravel())
    d["l_x"], d["l_y"] = np.reshape(mx, obs.shape[:2]), np.reshape(my, obs.shape[:2])
    d["l_side"] = sc["aircraft"].side.to_numpy().astype(str)
    full = flight_tracks(day, LEFT)
    d["l_full_n"] = np.array([len(f) for f in full])
    fx, fy = R.merc_xy(np.concatenate([f[:, 0] for f in full]), np.concatenate([f[:, 1] for f in full]))
    d["l_full_x"], d["l_full_y"] = np.asarray(fx), np.asarray(fy)
    c = np.array(R.merc_xy([-LIM_L, LIM_L], [-LIM_L, LIM_L])).T
    d["l_box"] = np.array([c[0, 0], c[1, 0], c[0, 1], c[1, 1]])
    d["l_img"], d["l_ext"] = R.basemap(c[0, 0], c[1, 0], c[0, 1], c[1, 1], z=8)
    t = np.linspace(0, 2 * np.pi, 361)
    d["ring_x"], d["ring_y"] = (np.asarray(v) for v in R.merc_xy(60 * np.cos(t), 60 * np.sin(t)))
    d["l_t0"] = str(R.local(sc["t0"]))[:5]
    # right: predictions
    sc = get_scene(day, RIGHT)
    obs, fut = sc["obs"][..., :3], sc["fut"][..., :3]
    pf, _ = E.predict(obs)
    def merc(a):
        x, y = R.merc_xy(a[..., 0].ravel(), a[..., 1].ravel())
        return np.reshape(x, a.shape[:-1]), np.reshape(y, a.shape[:-1])
    d["r_x"], d["r_y"] = merc(obs[..., :2])
    d["r_fx"], d["r_fy"] = merc(fut[..., :2])          # NaN where the flight left the area / landed
    d["r_px"], d["r_py"] = merc(pf[..., :2])
    d["r_side"] = sc["aircraft"].side.to_numpy().astype(str)
    W, H = 2.95, 2.55
    c = np.array(R.merc_xy([-BOX_R * W / H, BOX_R * W / H], [-BOX_R, BOX_R])).T
    d["r_box"] = np.array([c[0, 0], c[1, 0], c[0, 1], c[1, 1]])
    d["r_img"], d["r_ext"] = R.basemap(c[0, 0], c[1, 0], c[0, 1], c[1, 1], z=10)
    d["r_t0"] = str(R.local(sc["t0"]))[:5]
    d["apt_names"] = np.array(list(R.APTS))
    ax_, ay_ = R.merc_xy([v[0] for v in R.APTS.values()], [v[1] for v in R.APTS.values()])
    d["apt_xy"] = np.c_[ax_, ay_]
    np.savez_compressed(CACHE, **d)
    print("->", CACHE)


def plot():
    """Same look as the Fig. 1 traffic-scene card: rounded map cards with a soft shadow, solid teal/amber tracks,
    white-edged aircraft symbols, gray dashed range ring, and one frameless legend row below both maps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.path import Path as MPath
    from matplotlib.transforms import Affine2D
    import matplotlib.patheffects as pe
    for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    ARR, DEP, PRED, ACT = "#0F7C90", "#D98E1E", "#D64550", "#4B5563"
    K1, K2, NE, RING = "#1F2937", "#4B5563", "#D5D9E0", "#94A3B8"
    plane = MPath([(0, 1), (0.13, 0.72), (0.13, 0.28), (0.95, -0.12), (0.95, -0.3), (0.13, -0.1), (0.1, -0.62), (0.38, -0.82),
                   (0.38, -0.96), (0, -0.86), (-0.38, -0.96), (-0.38, -0.82), (-0.1, -0.62), (-0.13, -0.1), (-0.95, -0.3),
                   (-0.95, -0.12), (-0.13, 0.28), (-0.13, 0.72), (0, 1)], closed=True)
    d = np.load(CACHE)

    W, H = 5.5, 2.78
    fig = plt.figure(figsize=(W, H))
    deco = fig.add_axes([0, 0, 1, 1], zorder=0); deco.set_xlim(0, W); deco.set_ylim(0, H); deco.axis("off")
    top = fig.add_axes([0, 0, 1, 1], zorder=20); top.set_xlim(0, W); top.set_ylim(0, H); top.axis("off"); top.patch.set_alpha(0)
    R = 0.09  # corner radius (in)

    def card(x0, y0, w, h):
        for k in range(6):  # soft shadow
            g = 0.012 * (k + 1)
            deco.add_patch(FancyBboxPatch((x0 - g + 0.01, y0 - g - 0.02), w + 2 * g, h + 2 * g, boxstyle=f"round,pad=0,rounding_size={R + g}",
                                          fc="#1F2937", ec="none", alpha=0.018))
        top.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={R}", fc="none", ec=NE, lw=0.8))
        clip = FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={R}", transform=deco.transData, fc="none", ec="none")
        ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H], zorder=5); ax.axis("off")
        return ax, clip

    def clipped(art, clip):
        for a in (art if isinstance(art, list) else [art]):
            a.set_clip_path(clip)

    def basemap(ax, clip, box, img, ext):
        clipped(ax.imshow(img, extent=tuple(ext), origin="upper", alpha=0.75, zorder=0), clip)
        ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])

    def plane_at(ax, clip, x, y, x0, y0, c, ms):
        hd = np.degrees(np.arctan2(y - y0, x - x0)) - 90
        clipped(ax.plot(x, y, marker=MarkerStyle(plane, transform=Affine2D().rotate_deg(hd)), ms=ms, color=c, mec="white", mew=0.45,
                        zorder=6), clip)

    def airports(ax, fs, off):
        for k, (x, y) in zip(d["apt_names"], d["apt_xy"]):
            ax.plot(x, y, "s", ms=2.4, color=K1, zorder=7)
            ax.annotate(str(k), (x, y), xytext=off[str(k)], textcoords="offset points", fontsize=fs, color=K1, zorder=7,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])

    def tag(ax, s):
        ax.text(0.035, 0.965, s, transform=ax.transAxes, fontsize=6.2, weight="bold", color=K1, ha="left", va="top", zorder=10,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc="white", ec=NE, lw=0.6))

    bot, hh, gap, xm = 0.3, H - 0.32, 0.12, 0.02
    wl = hh                                   # left map is square (box is square in mercator)
    wr = W - 2 * xm - wl - gap
    # ---- left: one whole scene
    axl, cl = card(xm, bot, wl, hh)
    basemap(axl, cl, d["l_box"], d["l_img"], d["l_ext"])
    clipped(axl.plot(d["ring_x"], d["ring_y"], color=RING, lw=0.55, ls=(0, (3, 2.5)), zorder=2), cl)
    axl.text(d["ring_x"][305], d["ring_y"][305], "60 NM", color=K2, fontsize=4.8, ha="left", va="top", zorder=3)
    off = np.r_[0, np.cumsum(d["l_full_n"])]
    for n in range(len(d["l_x"])):
        c = ARR if d["l_side"][n] == "arr" else DEP
        clipped(axl.plot(d["l_full_x"][off[n]:off[n + 1]], d["l_full_y"][off[n]:off[n + 1]], color=c, lw=0.45, alpha=0.22, zorder=2), cl)
        clipped(axl.plot(d["l_x"][n], d["l_y"][n], color=c, lw=1.2, alpha=0.85, zorder=4, solid_capstyle="round"), cl)
        plane_at(axl, cl, d["l_x"][n, -1], d["l_y"][n, -1], d["l_x"][n, -3], d["l_y"][n, -3], c, 5.0)
    airports(axl, 4.8, {"JFK": (3, -7), "LGA": (3, 2), "EWR": (-15, -7)})
    tag(axl, f"Traffic Scene · {len(d['l_x'])} Aircraft")
    # ---- right: encoder predictions
    axr, cr = card(xm + wl + gap, bot, wr, hh)
    bx = d["r_box"]; cx, half_y = (bx[0] + bx[1]) / 2, (bx[3] - bx[2]) / 2
    half_x = half_y * wr / hh                 # keep the map's aspect for the new card shape
    basemap(axr, cr, np.array([cx - half_x, cx + half_x, bx[2], bx[3]]), d["r_img"], d["r_ext"])
    for n in range(len(d["r_x"])):
        c = ARR if d["r_side"][n] == "arr" else DEP
        x, y = d["r_x"][n], d["r_y"][n]
        fx, fy = np.r_[x[-1], d["r_fx"][n]], np.r_[y[-1], d["r_fy"][n]]
        ok = ~np.isnan(fx)
        clipped(axr.plot(fx[ok], fy[ok], color=ACT, lw=0.8, ls=(0, (2.2, 1.6)), zorder=3), cr)
        px, py = np.r_[x[-1], d["r_px"][n]], np.r_[y[-1], d["r_py"][n]]
        clipped(axr.plot(px, py, color=PRED, lw=1.2, alpha=0.9, zorder=4, solid_capstyle="round"), cr)
        a = axr.annotate("", xy=(px[-1], py[-1]), xytext=(px[-3], py[-3]), zorder=4,
                         arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=PRED, lw=0, shrinkA=0, shrinkB=0))
        a.arrow_patch.set_clip_path(cr)
        clipped(axr.plot(x, y, color=c, lw=1.4, alpha=0.9, zorder=5, solid_capstyle="round"), cr)
        plane_at(axr, cr, x[-1], y[-1], x[-3], y[-3], c, 6.4)
    airports(axr, 5.0, {"JFK": (4, -8), "LGA": (4, 2), "EWR": (4, -8)})
    tag(axr, "Encoder Prediction · Next 2 min")
    # ---- one legend row
    pm = lambda c: Line2D([], [], ls="", marker=MarkerStyle(plane, transform=Affine2D().rotate_deg(-90)), ms=5.5, color=c, mec="white", mew=0.4)
    hs = [Line2D([], [], color=ARR, lw=1.4, label="Arrival (Last 2 min)"), Line2D([], [], color=DEP, lw=1.4, label="Departure (Last 2 min)"),
          Line2D([], [], color="#8A94A3", lw=0.6, alpha=0.6, label="Whole Track"),
          Line2D([], [], color=PRED, lw=1.3, label="Prediction (Next 2 min)"),
          Line2D([], [], color=ACT, lw=0.9, ls=(0, (2.2, 1.6)), label="Ground Truth (Next 2 min)")]
    top.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.01), bbox_transform=fig.transFigure, ncol=5, fontsize=5.6,
               frameon=False, handlelength=1.8, columnspacing=1.4, handletextpad=0.5)
    fig.savefig(OUT / "maps.pdf", dpi=400)
    print("->", OUT / "maps.pdf")


if __name__ == "__main__":
    {"compute": compute, "plot": plot}[sys.argv[1]]()
