"""Figures for the course report (Arial): method overview, main results, results by question group, slot probe.

  python report/make_figs.py      # -> report/figs/{overview,results,groups,probe}.pdf

Scores are the test-day summaries in results/*_test.summary.json (Aug 6, 20; 1,383 scored questions); the
probe numbers are those of the talk (67 test questions answerable only from the trajectory token).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figs"
RUNS = ROOT / "results"
NAVY, BLUE, LBLUE, ORANGE, LOR, GREY, LGREY, INK = "#1F3864", "#2F5597", "#DAE3F3", "#C55A11", "#FBE5D6", "#8C8C8C", "#F2F2F2", "#262626"


def score(run):
    return json.load(open(RUNS / f"{run}_test.summary.json"))


# ---------------------------------------------------------------- overview diagram
SCENE = ROOT / "report" / "fig_data_overview_scene.npz"  # tracks + light basemap of 2026-08-20 05:16 EDT (Fig. 5 scene)
ARR_C, DEP_C = "#0F7C90", "#D98E1E"


ICONS = ROOT / "report" / "icons"  # meta.svg, openai.svg (simple-icons); fire.png, snow.png (Noto Color Emoji)


def svg_path(d, n_curve=14):
    """SVG path data -> matplotlib Path (curves and arcs sampled to polylines); enough for single-colour icons."""
    import re
    from matplotlib.path import Path as MPath
    num = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
    i, n = 0, len(d)

    def skip():
        nonlocal i
        while i < n and d[i] in " ,\t\n":
            i += 1

    def number():
        nonlocal i
        skip(); m = num.match(d, i); i = m.end(); return float(m.group())

    def flag():
        nonlocal i
        skip(); v = d[i] == "1"; i += 1; return v

    verts, codes = [], []
    cur, start, prev_c, cmd = np.zeros(2), np.zeros(2), None, None

    def line_to(p):
        verts.append(tuple(p)); codes.append(MPath.LINETO)

    while True:
        skip()
        if i >= n:
            break
        if d[i].isalpha():
            cmd = d[i]; i += 1
            if cmd in "Zz":
                verts.append(tuple(start)); codes.append(MPath.CLOSEPOLY); cur = start.copy(); prev_c = None
                continue
        rel = cmd.islower(); C_ = cmd.upper(); base = cur if rel else np.zeros(2)
        if C_ == "M":
            cur = base + [number(), number()]; start = cur.copy()
            verts.append(tuple(cur)); codes.append(MPath.MOVETO); cmd = "l" if rel else "L"; prev_c = None
        elif C_ == "L":
            cur = base + [number(), number()]; line_to(cur); prev_c = None
        elif C_ == "H":
            v = number(); cur = np.array([cur[0] + v if rel else v, cur[1]]); line_to(cur); prev_c = None
        elif C_ == "V":
            v = number(); cur = np.array([cur[0], cur[1] + v if rel else v]); line_to(cur); prev_c = None
        elif C_ in "CS":
            if C_ == "C":
                c1 = base + [number(), number()]
            else:
                c1 = 2 * cur - prev_c if prev_c is not None else cur.copy()
            c2 = base + [number(), number()]; e = base + [number(), number()]
            for t in np.linspace(0, 1, n_curve)[1:]:
                line_to((1 - t) ** 3 * cur + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * e)
            prev_c, cur = c2, e
        elif C_ in "QT":
            q = base + [number(), number()] if C_ == "Q" else (2 * cur - prev_c if prev_c is not None else cur.copy())
            e = base + [number(), number()]
            for t in np.linspace(0, 1, n_curve)[1:]:
                line_to((1 - t) ** 2 * cur + 2 * (1 - t) * t * q + t ** 2 * e)
            prev_c, cur = q, e
        elif C_ == "A":
            rx, ry, phi = abs(number()), abs(number()), np.radians(number())
            fa, fs = flag(), flag()
            e = base + [number(), number()]
            if rx == 0 or ry == 0:
                line_to(e); cur = e; prev_c = None; continue
            cp, sp = np.cos(phi), np.sin(phi)
            dx, dy = (cur - e) / 2
            x1, y1 = cp * dx + sp * dy, -sp * dx + cp * dy
            lam = x1 ** 2 / rx ** 2 + y1 ** 2 / ry ** 2
            if lam > 1:
                rx, ry = rx * np.sqrt(lam), ry * np.sqrt(lam)
            num_ = rx ** 2 * ry ** 2 - rx ** 2 * y1 ** 2 - ry ** 2 * x1 ** 2
            co = np.sqrt(max(num_, 0) / (rx ** 2 * y1 ** 2 + ry ** 2 * x1 ** 2)) * (-1 if fa == fs else 1)
            cxp, cyp = co * rx * y1 / ry, -co * ry * x1 / rx
            c = np.array([cp * cxp - sp * cyp, sp * cxp + cp * cyp]) + (cur + e) / 2
            ang = lambda u, v: np.arctan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
            u = np.array([(x1 - cxp) / rx, (y1 - cyp) / ry]); v = np.array([(-x1 - cxp) / rx, (-y1 - cyp) / ry])
            th1, dth = ang([1, 0], u), ang(u, v)
            if not fs and dth > 0:
                dth -= 2 * np.pi
            elif fs and dth < 0:
                dth += 2 * np.pi
            for t in np.linspace(th1, th1 + dth, n_curve)[1:]:
                line_to(c + [cp * rx * np.cos(t) - sp * ry * np.sin(t), sp * rx * np.cos(t) + cp * ry * np.sin(t)])
            cur = e; prev_c = None
    return MPath(np.array(verts), codes)


def draw_svg(ax, name, cx, cy, size, color, z=8):
    """Single-path 24x24 icon (simple-icons) centred at (cx, cy) in data inches, `size` inches wide."""
    import re
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    d = re.search(r' d="([^"]+)"', (ICONS / name).read_text()).group(1)
    tr = Affine2D().translate(-12, -12).scale(size / 24, -size / 24).translate(cx, cy)
    ax.add_patch(PathPatch(svg_path(d).transformed(tr), fc=color, ec="none", zorder=z))


def draw_png(ax, name, cx, cy, h, z=8):
    import matplotlib.image as mpimg
    im = mpimg.imread(str(ICONS / name)); w = h * im.shape[1] / im.shape[0]
    ax.imshow(im, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=z, interpolation="lanczos")


def overview(v2=False, check=False):
    """First-page overview at text width (5.5 in): scene -> trajectory encoder -> one token per aircraft -> LLM,
    with the question coming in from above and the answer going out. Blue = trajectory representation, coral = LLM."""
    from matplotlib.markers import MarkerStyle
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MPath
    from matplotlib.transforms import Affine2D
    # v2 adds two outer zones (trajectory encoding / language reasoning) with tags and an attention glyph in the encoder
    W, H = 5.5, (1.78 if v2 else 1.68)
    pl, pr, pb, pt = (0.07, 0.04, 0.07, 0.2) if v2 else (0, 0, 0, 0)
    Wt, Ht = W + pl + pr, H + pb + pt
    fig = plt.figure(figsize=(Wt, Ht))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-pl, W + pr); ax.set_ylim(-pb, H + pt); ax.axis("off"); ax.set_autoscale_on(False)
    K1, KM, NE = "#1F2937", "#6B7280", "#D5D9E0"
    B, BD, BF, BE = "#3B63C4", "#24418F", "#EEF3FD", "#B9C9EF"
    C, CD, CF, CE = "#E0703A", "#B4531F", "#FDF1EA", "#F2C3A7"

    def rbox(x, y, w, h, fc, ec, lw=0.6, r=0.04, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

    def shadow(x, y, w, h, r=0.07, z=1, a=0.022):
        """Soft drop shadow: a few widening, faint rounded boxes shifted down."""
        for k in range(4):
            p = 0.003 + 0.007 * k
            ax.add_patch(FancyBboxPatch((x - p + 0.008, y - p - 0.022), w + 2 * p, h + 2 * p, boxstyle=f"round,pad=0,rounding_size={r + p}",
                                        fc="#1E293B", ec="none", alpha=a * (1 - k / 4), zorder=z))

    def gbox(x, y, w, h, c_top, c_bot, ec, lw=0.9, r=0.07, z=2):
        """Rounded card with a vertical gradient fill."""
        from matplotlib.colors import to_rgb
        g = np.linspace(0, 1, 64)[:, None, None]
        img = (1 - g) * np.array(to_rgb(c_top)) + g * np.array(to_rgb(c_bot))
        box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=ec, lw=lw, zorder=z + 0.02)
        ax.add_patch(box)
        im = ax.imshow(img, extent=(x, x + w, y, y + h), origin="upper", aspect="auto", zorder=z, interpolation="bicubic")
        im.set_clip_path(box)

    def stack(x, y, w, h, top, bot, ec, back):
        """Gradient card with two offset cards behind it, for a layered look, on a soft shadow."""
        shadow(x, y, w, h)
        for k, c in ((2, back[1]), (1, back[0])):
            rbox(x + 0.045 * k, y + 0.045 * k, w, h, c, ec, lw=0.5, r=0.07, z=2 - 0.1 * k)
        rbox(x, y, w, h, "white", "none", r=0.07, z=1.95)
        gbox(x, y, w, h, top, bot, ec, z=2)

    def txt(x, y, s, fs=6, c=K1, w="normal", ha="center", va="center", style="normal", z=5):
        ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, style=style, zorder=z, linespacing=1.25)

    def arrow(x0, y0, x1, y1, c=KM, lw=1.1, z=4, ms=7.5):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=z))

    def badge(x, y, s, c):
        ax.add_patch(plt.Circle((x, y), 0.07, color=c, zorder=7))
        txt(x, y - 0.003, s, 5.6, "white", "bold", z=8)

    mid = 0.75 if v2 else 0.66
    # ---- traffic scene: real tracks (last 2 min), an aircraft symbol at each latest point
    sx0, sx1, sy0, sy1 = (0.03, 1.22, 0.01, H - 0.06) if v2 else (0.05, 1.3, 0.06, 1.31)
    if not v2:  # (v2: the title is a label inside the map, so the map fills the zone)
        txt((sx0 + sx1) / 2, sy1 + 0.13, "Traffic Scene", 6.8, K1, "bold")
    d = np.load(SCENE)
    iax = fig.add_axes([(sx0 + pl) / Wt, (sy0 + pb) / Ht, (sx1 - sx0) / Wt, (sy1 - sy0) / Ht])
    clip = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.07", transform=iax.transAxes, fc="none", ec="none")
    iax.add_patch(clip)
    mx, my = d["mx"], d["my"]
    cx, cyy = (mx.max() + mx.min()) / 2, (my.max() + my.min()) / 2
    half = max(np.ptp(mx), np.ptp(my)) / 2 * 1.08
    im = iax.imshow(d["img"], extent=tuple(d["ext"]), origin="upper", alpha=0.75, zorder=0)
    im.set_clip_path(clip)
    iax.set_xlim(cx - half, cx + half); iax.set_ylim(cyy - half, cyy + half)
    iax.set_aspect("equal", adjustable="datalim"); iax.set_xticks([]); iax.set_yticks([]); iax.axis("off")
    plane = MPath([(0, 1), (0.13, 0.72), (0.13, 0.28), (0.95, -0.12), (0.95, -0.3), (0.13, -0.1), (0.1, -0.62), (0.38, -0.82),
                   (0.38, -0.96), (0, -0.86), (-0.38, -0.96), (-0.38, -0.82), (-0.1, -0.62), (-0.13, -0.1), (-0.95, -0.3),
                   (-0.95, -0.12), (-0.13, 0.28), (-0.13, 0.72), (0, 1)], closed=True)
    for n in range(len(mx)):
        c = ARR_C if d["side"][n] == "arr" else DEP_C
        ln, = iax.plot(mx[n], my[n], color=c, lw=1.3, alpha=0.75, solid_capstyle="round", zorder=3)
        ln.set_clip_path(clip)
        hd = np.degrees(np.arctan2(my[n, -1] - my[n, -3], mx[n, -1] - mx[n, -3])) - 90
        mk = iax.plot(mx[n, -1], my[n, -1], marker=MarkerStyle(plane, transform=Affine2D().rotate_deg(hd)), ms=5.8,
                      color=c, mec="white", mew=0.4, zorder=4)[0]
        mk.set_clip_path(clip)
    # radar-style range rings (10, 20, 30 NM around the area centre); NM -> map coords from the three airports
    nm = np.array([[7.35, -3.8], [3.06, 4.44], [-10.41, -0.64]])  # JFK, LGA, EWR in the area frame (NM)
    A = np.linalg.lstsq(np.c_[nm, np.ones(3)], d["apt_xy"], rcond=None)[0]
    t = np.linspace(0, 2 * np.pi, 200)
    for r_nm in (10, 20, 30):
        ring = np.c_[r_nm * np.cos(t), r_nm * np.sin(t), np.ones_like(t)] @ A
        rl, = iax.plot(ring[:, 0], ring[:, 1], color="#94A3B8", lw=0.45, ls=(0, (3, 2.5)), alpha=0.8, zorder=1)
        rl.set_clip_path(clip)
    for k, (x, y) in zip(d["apt_names"], d["apt_xy"]):
        iax.plot(x, y, "s", ms=2.2, color=K1, zorder=4)
        iax.annotate(str(k), (x, y), xytext={"JFK": (-11, -5), "LGA": (3, 2.5), "EWR": (-4, -7.5)}[str(k)], textcoords="offset points",
                     fontsize=4.6, color="#4B5563", zorder=4)
    shadow(sx0, sy0, sx1 - sx0, sy1 - sy0, r=0.087, z=0.5)
    if v2:
        iax.text(0.05, 0.95, "Traffic Scene", transform=iax.transAxes, fontsize=6.2, weight="bold", color=K1, ha="left", va="top",
                 zorder=8, bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc="white", ec=NE, lw=0.6))
    rbox(sx0, sy0, sx1 - sx0, sy1 - sy0, "none", NE, lw=0.8, r=0.087, z=6)
    arrow(sx1 + 0.05, mid, sx1 + 0.17, mid) if v2 else arrow(sx1 + 0.06, mid, sx1 + 0.2, mid)
    # ---- trajectory encoder
    ex0, ew, eh = (1.43, 0.82, 0.58) if v2 else (1.57, 0.82, 0.58)
    stack(ex0, mid - eh / 2 - 0.03, ew, eh, "#F7F9FF", "#DDE7FB", B, ("#DCE6FA", "#CBD9F6"))
    txt(ex0 + ew / 2, mid - 0.03, "Trajectory\nEncoder", 7.0, BD, "bold")
    if v2:
        # what the encoder learns: spatio-temporal patterns of each aircraft (above), social patterns between aircraft (below)
        ecx, cwid, chh = ex0 + ew / 2 + 0.03, 1.13, 0.3
        card_top, card_bot = mid - eh / 2 - 0.03 + eh + 0.09, mid - eh / 2 - 0.03
        for (cy_, title, sub, kind) in ((card_top + 0.07 + chh / 2, "Spatio-Temporal Patterns", "Within Each Aircraft", "st"),
                                        (card_bot - 0.1 - chh / 2, "Social Patterns", "Between Aircraft", "soc")):
            c0 = ecx - cwid / 2
            shadow(c0, cy_ - chh / 2 + 0.01, cwid, chh, r=0.06, z=2.5, a=0.03)
            rbox(c0, cy_ - chh / 2, cwid, chh, "white", BE, lw=0.7, r=0.06, z=3)
            txt(c0 + 0.225, cy_ + 0.055, title, 4.8, BD, "bold", ha="left", z=5)
            txt(c0 + 0.225, cy_ - 0.065, sub, 4.5, KM, ha="left", z=5)
            ix, iy = c0 + 0.115, cy_
            if kind == "st":   # one track, dots darken with time
                tt = np.linspace(0, 1, 7)
                px_, py_ = ix - 0.07 + 0.14 * tt, iy - 0.04 + 0.055 * np.sin(tt * 2.2) + 0.02 * tt
                ax.plot(px_, py_, color="#9DB4EA", lw=0.8, zorder=4, solid_capstyle="round")
                for k, (a_, b_) in enumerate(zip(px_, py_)):
                    ax.add_patch(plt.Circle((a_, b_), 0.011 + 0.004 * (k == 6), color=plt.cm.Blues(0.35 + 0.6 * k / 6), zorder=5))
            else:              # aircraft nodes, all linked
                pts = [(ix - 0.07, iy - 0.02), (ix - 0.02, iy + 0.055), (ix + 0.035, iy - 0.045), (ix + 0.07, iy + 0.025)]
                for i_ in range(len(pts)):
                    for j_ in range(i_ + 1, len(pts)):
                        ax.plot([pts[i_][0], pts[j_][0]], [pts[i_][1], pts[j_][1]], color="#9DB4EA", lw=0.6, zorder=4)
                for (a_, b_), c in zip(pts, [BD, B, "#6E8FDB", B]):
                    ax.add_patch(plt.Circle((a_, b_), 0.018, color=c, ec="white", lw=0.4, zorder=5))
            # dashed connector to the encoder card
            y_from, y_to = (cy_ - chh / 2, card_top + 0.005) if kind == "st" else (cy_ + chh / 2, card_bot - 0.03)
            ax.plot([ex0 + ew / 2, ex0 + ew / 2], [y_from, y_to], color=B, lw=0.8, ls=(0, (2, 1.5)), zorder=1.5)
            for yy_ in (y_from, y_to):
                ax.add_patch(plt.Circle((ex0 + ew / 2, yy_), 0.014, color=B, zorder=3.2))
    arrow(ex0 + ew + 0.13, mid, ex0 + ew + 0.25, mid) if v2 else arrow(ex0 + ew + 0.14, mid, ex0 + ew + 0.27, mid)
    # ---- trajectory representation: one token per aircraft
    tx0, tw, th = (2.57, 0.3, 0.14) if v2 else (2.72, 0.32, 0.14)
    toks = [("$h_1$", mid + 0.28, BD), ("$h_2$", mid + 0.1, B), (None, mid - 0.05, None), ("$h_N$", mid - 0.22, "#6E8FDB")]
    for lab, yy, c in toks:
        if lab is None:
            for k in range(3):
                ax.add_patch(plt.Circle((tx0 + tw / 2, yy + (k - 1) * 0.035), 0.009, color="#9CA3AF", zorder=5))
            continue
        shadow(tx0, yy - th / 2 + 0.015, tw, th, r=0.035, z=4.5, a=0.05)
        rbox(tx0, yy - th / 2, tw, th, c, "none", r=0.035, z=5)
        txt(tx0 + tw / 2, yy, lab, 6.2, "white", "bold", z=6)
    txt(tx0 + tw / 2, mid - 0.46, "Trajectory\nRepresentation", 5.1, BD, "bold")
    arrow(tx0 + tw + 0.06, mid, (3.17 if v2 else tx0 + tw + 0.2), mid, c=B)
    # ---- LLM
    lx0, lw_, lh = (3.22, 0.84, 0.58) if v2 else (3.3, 0.9, 0.58)
    stack(lx0, mid - lh / 2 - 0.03, lw_, lh, "#FFFAF6", "#FBE0CF", C, ("#FBE2D3", "#F8D3BE"))
    mlx, msz, tlx = (0.21, 0.25, 0.57) if v2 else (0.28, 0.3, 0.63)
    draw_svg(ax, "meta.svg", lx0 + mlx, mid - 0.03, msz, "#0668E1")
    txt(lx0 + tlx, mid - 0.03, "LLMs", 8.0, CD, "bold")
    # ---- question from above, answer to the right
    qx0, qw, qy, qh = (3.2, 1.95, 1.22, 0.32) if v2 else (2.72, 1.95, 1.2, 0.36)
    if v2:
        for (zx0, zx1, fc, ec, tc, tag) in ((-0.04, 3.03, "#F6F9FF", "#D3DEF6", BD, "Trajectory Encoding"),
                                            (3.09, W + 0.01, "#FFF9F5", "#F6D6C3", CD, "Language Reasoning")):
            rbox(zx0, -0.04, zx1 - zx0, H + 0.12, fc, ec, lw=0.7, r=0.1, z=0.1)
            tw_ = 0.075 * len(tag) * 0.62 + 0.2
            rbox(zx0 + 0.14, H + 0.08 - 0.08, tw_, 0.16, "white", ec, lw=0.7, r=0.08, z=0.3)
            txt(zx0 + 0.14 + tw_ / 2, H + 0.08, tag, 6.0, tc, "bold", z=0.4)
    shadow(qx0, qy + 0.01, qw, qh, r=0.13, z=2.5, a=0.035)
    rbox(qx0, qy, qw, qh, "white", "#C9CED6", lw=0.7, r=0.13, z=3)
    badge(qx0 + 0.02, qy + qh - 0.01, "Q", K1)
    txt(qx0 + qw / 2 + 0.04, qy + qh / 2, "“Give me a situation briefing: which runways\nare in use, and who lands next?”", 5.9, K1, style="italic")
    arrow(lx0 + lw_ / 2, qy - 0.04, lx0 + lw_ / 2, mid + lh / 2 + 0.1)
    ax0, aw, ah = (4.38, W - 0.06 - 4.38, 0.7) if v2 else (4.46, W - 0.06 - 4.46, 0.7)
    arrow(lx0 + lw_ + 0.14, mid, ax0 - 0.05, mid, c=C)
    shadow(ax0, mid - ah / 2 + 0.01, aw, ah, r=0.13, z=2.5, a=0.035)
    rbox(ax0, mid - ah / 2, aw, ah, "#FFF8F4", CE, lw=0.8, r=0.13, z=3)
    badge(ax0 + 0.02, mid + ah / 2 - 0.01, "A", C)
    txt(ax0 + 0.11, mid, "“13 aircraft: 9 for JFK,\n4 for EWR. Arrivals use\nEWR 22R and JFK 22L.\nAC8 lands next, on JFK\n22L in about 16 s.”", 5.5, K1, ha="left", style="italic")
    if check:
        return fig, ax
    fig.savefig(OUT / ("overview_v2.pdf" if v2 else "overview.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- main results
def results():
    cfg = [("Text, Llama\n(summary + geo.)", None, None), ("Traj. repr.\n(no T5)", "llama31_traj", "qwen3_traj"),
           ("Traj. repr.\n+ geo. (no T5)", "llama31_traj_geo", "qwen3_traj_geo"),
           ("Traj. repr.\n(T5)", "llama31_t5enc_traj", "qwen3_t5enc_traj"),
           ("Traj. repr.\n+ geo. (T5)", "llama31_t5enc_geo", "qwen3_t5enc_geo"),
           ("Traj. repr. + geo.\n+ summary (T5)", "llama31_t5enc_geo_summary", "qwen3_t5enc_geo_summary")]
    llama = [score("llama31_text_geo_summary")["macro_type"]] + [score(a)["macro_type"] for _, a, _ in cfg[1:]]
    qwen = [None] + [score(b)["macro_type"] for _, _, b in cfg[1:]]
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    xs = range(len(cfg))
    w = 0.38
    for i in xs:
        ax.bar(i - w / 2, llama[i], w, color=GREY if i == 0 else NAVY, label="Llama 3.1 8B" if i == 1 else None)
        ax.text(i - w / 2, llama[i] + 0.004, f"{llama[i]:.3f}", ha="center", va="bottom", fontsize=6.5)
        if qwen[i] is not None:
            ax.bar(i + w / 2, qwen[i], w, color=ORANGE, label="Qwen3 8B" if i == 1 else None)
            ax.text(i + w / 2, qwen[i] + 0.004, f"{qwen[i]:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(llama[0], color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(list(xs)); ax.set_xticklabels([c[0] for c in cfg], fontsize=7)
    ax.set_ylim(0.5, 0.75); ax.set_ylabel("Macro score (test days)", fontsize=7.5); ax.tick_params(axis="y", labelsize=7)
    ax.axvspan(0.5, 2.5, color="#F7F7F7", zorder=-1); ax.axvspan(2.5, 5.5, color=LBLUE, alpha=0.35, zorder=-1)
    ax.text(1.5, 0.742, "encoder without T5 alignment", ha="center", fontsize=6.8, color="#595959")
    ax.text(4.0, 0.742, "T5-aligned encoder", ha="center", fontsize=6.8, color=NAVY)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.2, 0.93), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "results.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- by question group
def groups():
    g = ["single", "pair", "risk", "scene", "situation"]
    runs = [("Text: summary + geometry", "llama31_text_geo_summary", "#A6A6A6"), ("Traj. repr. + geometry", "llama31_t5enc_geo", BLUE),
            ("Traj. repr. + geometry + summary", "llama31_t5enc_geo_summary", NAVY)]
    fig, ax = plt.subplots(figsize=(4.4, 2.35))
    w = 0.26
    for k, (name, run, c) in enumerate(runs):
        s = score(run)
        vals = [s["bucket"][b] for b in g] + [s["future"]["future"]]
        xs = [i + (k - 1) * w for i in range(len(vals))]
        ax.bar(xs, vals, w, color=c, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.set_xticks(range(6)); ax.set_xticklabels(["Single", "Pair", "Risk", "Scene", "Situation", "Next 2 min\n(all groups)"], fontsize=7)
    ax.set_ylim(0.3, 0.95); ax.set_ylabel("Score (Llama 3.1 8B)", fontsize=7.5); ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=6.4, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "groups.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- slot probe
def probe():
    cats = ["Qwen\nno T5 + geo.", "Qwen\nT5", "Qwen\nT5 + geo.", "Llama\nT5", "Llama\nT5 + geo."]
    kept, zero = [0.30, 0.79, 0.81, 0.79, 0.85], [0.23, 0.21, 0.19, 0.17, 0.15]
    fig, ax = plt.subplots(figsize=(3.0, 2.35))
    w = 0.38
    for i in range(len(cats)):
        ax.bar(i - w / 2, kept[i], w, color=NAVY, label="kept" if i == 0 else None)
        ax.bar(i + w / 2, zero[i], w, color="#F4B183", label="zeroed" if i == 0 else None)
        ax.text(i - w / 2, kept[i] + 0.015, f"{kept[i]:.2f}", ha="center", fontsize=5.8)
        ax.text(i + w / 2, zero[i] + 0.015, f"{zero[i]:.2f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=6.3)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Accuracy (67 probe questions)", fontsize=7); ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0, 1.12)
    ax.legend(title="trajectory tokens", title_fontsize=6.5, fontsize=6.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(OUT / "probe.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- v2 charts: palette of the overview figure
# Pastel fills with a darker edge of the same hue; Llama = blue, Qwen = coral, text baseline = grey.
P = {"llama": ("#9DB4EE", "#3B63C4"), "llama_l": ("#DCE5FA", "#8FA7E3"), "qwen": ("#F5B994", "#E0703A"),
     "qwen_l": ("#FBE3D5", "#EDAA84"), "text": ("#E5E7EB", "#9CA3AF"), "zero": ("#EEF0F3", "#B8BEC8")}
INK2, GRID = "#374151", "#E5E7EB"


def _style(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=7.2, color=INK2)
    ax.tick_params(axis="both", length=0, labelsize=6.8, colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#C9CED6"); ax.spines[sp].set_linewidth(0.6)
    ax.spines["left"].set_visible(False)


def _bar(ax, x, v, w, key, **kw):
    fc, ec = P[key]
    ax.bar(x, v, w, color=fc, edgecolor=ec, linewidth=0.8, **kw)


def results_v2():
    cfg = [("Text\n(Summary + Geo.)", None, None), ("Traj. Repr.", "llama31_traj", "qwen3_traj"),
           ("Traj. Repr.\n+ Geo.", "llama31_traj_geo", "qwen3_traj_geo"),
           ("Traj. Repr.", "llama31_t5enc_traj", "qwen3_t5enc_traj"),
           ("Traj. Repr.\n+ Geo.", "llama31_t5enc_geo", "qwen3_t5enc_geo"),
           ("Traj. Repr. + Geo.\n+ Summary", "llama31_t5enc_geo_summary", "qwen3_t5enc_geo_summary")]
    llama = [score("llama31_text_geo_summary")["macro_type"]] + [score(a)["macro_type"] for _, a, _ in cfg[1:]]
    qwen = [None] + [score(b)["macro_type"] for _, _, b in cfg[1:]]
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    w = 0.36
    for i in range(len(cfg)):
        t5 = i >= 3
        if i == 0:
            _bar(ax, i, llama[i], w, "text")
            ax.text(i, llama[i] + 0.004, f"{llama[i]:.3f}", ha="center", va="bottom", fontsize=6.2, color=INK2)
            continue
        _bar(ax, i - w / 2, llama[i], w, "llama" if t5 else "llama_l")
        _bar(ax, i + w / 2, qwen[i], w, "qwen" if t5 else "qwen_l")
        for x, v in ((i - w / 2, llama[i]), (i + w / 2, qwen[i])):
            ax.text(x, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, color=INK2,
                    weight="bold" if (t5 and i == 5) else "normal")
        if i in (3, 4):  # gain of T5 alignment over the same input without it
            for x, v, v0 in ((i - w / 2, llama[i], llama[i - 2]), (i + w / 2, qwen[i], qwen[i - 2])):
                ax.text(x, v - 0.005, f"+{v - v0:.3f}", ha="center", va="top", fontsize=5.4, color="#1B5E20", weight="bold")
    ax.hlines(llama[0], 0.3, 5.6, color="#9CA3AF", lw=0.8, ls=(0, (3, 2)), zorder=0.8)
    ax.text(5.62, llama[0] + 0.003, "Text\nBaseline", fontsize=5.6, color="#6B7280", ha="left", va="bottom", linespacing=1.0)
    ax.set_xticks(range(len(cfg))); ax.set_xticklabels([c[0] for c in cfg], fontsize=6.6)
    ax.set_xlim(-0.55, 5.95); ax.set_ylim(0.5, 0.765)
    _style(ax, "Macro Score (Test Days)")
    ax.axvspan(0.5, 2.5, color="#F7F8FA", zorder=0); ax.axvspan(2.5, 5.5, color="#F3F6FD", zorder=0)
    ax.text(1.5, 0.752, "Encoder without T5 Alignment", ha="center", fontsize=6.6, color="#6B7280", weight="bold")
    ax.text(4.0, 0.752, "T5-Aligned Encoder", ha="center", fontsize=6.6, color="#24418F", weight="bold")
    from matplotlib.patches import Patch
    hs = [Patch(fc=P["text"][0], ec=P["text"][1], lw=0.8, label="Text Only (Llama)"),
          Patch(fc=P["llama"][0], ec=P["llama"][1], lw=0.8, label="Llama 3.1 8B"),
          Patch(fc=P["qwen"][0], ec=P["qwen"][1], lw=0.8, label="Qwen3 8B")]
    ax.legend(handles=hs, fontsize=6.4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(OUT / "results_v2.pdf")
    plt.close(fig)


def groups_v2():
    g = ["single", "pair", "risk", "scene", "situation"]
    runs = [("Text: Summary + Geometry", "llama31_text_geo_summary", "text"), ("Traj. Repr. + Geometry", "llama31_t5enc_geo", "llama_l"),
            ("Traj. Repr. + Geometry + Summary", "llama31_t5enc_geo_summary", "llama")]
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    w = 0.27
    for k, (name, run, key) in enumerate(runs):
        s_ = score(run)
        vals = [s_["bucket"][b] for b in g] + [s_["future"]["future"]]
        xs = [i + (k - 1) * w for i in range(len(vals))]
        _bar(ax, xs, vals, w * 0.92, key, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.008, f"{v:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=5.0, color=INK2)
    ax.set_xticks(range(6)); ax.set_xticklabels(["Single", "Pair", "Risk", "Scene", "Situation", "Next 2 min\n(All Groups)"], fontsize=6.8)
    ax.set_ylim(0.3, 0.9)
    _style(ax, "Score (Llama 3.1 8B)")
    h_, l_ = ax.get_legend_handles_labels()
    ax.legend(h_, l_, fontsize=6.2, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(OUT / "groups_v2.pdf")
    plt.close(fig)


def probe_v2():
    cats = ["Qwen\nNo T5 + Geo.", "Qwen\nT5", "Qwen\nT5 + Geo.", "Llama\nT5", "Llama\nT5 + Geo."]
    kept, zero = [0.30, 0.79, 0.81, 0.79, 0.85], [0.23, 0.21, 0.19, 0.17, 0.15]
    keys = ["qwen_l", "qwen", "qwen", "llama", "llama"]
    fig, ax = plt.subplots(figsize=(2.7, 2.3))
    w = 0.36
    for i in range(len(cats)):
        _bar(ax, i - w / 2, kept[i], w, keys[i])
        _bar(ax, i + w / 2, zero[i], w, "zero")
        ax.text(i - w / 2, kept[i] + 0.015, f"{kept[i]:.2f}", ha="center", fontsize=5.6, color=INK2)
        ax.text(i + w / 2, zero[i] + 0.015, f"{zero[i]:.2f}", ha="center", fontsize=5.6, color="#6B7280")
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=6.0)
    ax.set_ylim(0, 1.1)
    _style(ax, "Accuracy (67 Probe Questions)")
    from matplotlib.patches import Patch
    hs = [Patch(fc=P["qwen"][0], ec=P["qwen"][1], lw=0.8, label="Kept (Qwen)"), Patch(fc=P["llama"][0], ec=P["llama"][1], lw=0.8, label="Kept (Llama)"),
          Patch(fc=P["zero"][0], ec=P["zero"][1], lw=0.8, label="Zeroed")]
    ax.legend(handles=hs, fontsize=5.9, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), handlelength=1.1, columnspacing=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "probe_v2.pdf")
    plt.close(fig)


def tokens():
    """Macro score vs median prompt length (Llama 3.1 tokenizer, Table of input formats): same score, fewer tokens."""
    from matplotlib.patches import FancyArrowPatch
    tok = {"traj": 887, "geo": 1892, "geo_summary": 3515, "text": 3464}
    runs = {"llama": {"traj": ("llama31_traj", "llama31_t5enc_traj"), "geo": ("llama31_traj_geo", "llama31_t5enc_geo"),
                      "geo_summary": (None, "llama31_t5enc_geo_summary")},
            "qwen": {"traj": ("qwen3_traj", "qwen3_t5enc_traj"), "geo": ("qwen3_traj_geo", "qwen3_t5enc_geo"),
                     "geo_summary": (None, "qwen3_t5enc_geo_summary")}}
    fig, ax = plt.subplots(figsize=(2.7, 2.3))
    for m, dx in (("llama", -120), ("qwen", 120)):
        fc, ec = P[m]; lfc, lec = P[m + "_l"]
        xs, ys = [], []
        for k, (a, b) in runs[m].items():
            x = tok[k] + dx
            y1 = score(b)["macro_type"]
            xs.append(x); ys.append(y1)
            if a:
                y0 = score(a)["macro_type"]
                ax.scatter(x, y0, s=26, fc=lfc, ec=lec, lw=0.8, zorder=3)
                ax.add_patch(FancyArrowPatch((x, y0 + 0.004), (x, y1 - 0.005), arrowstyle="-|>", mutation_scale=5, color=lec, lw=0.7, zorder=2))
            ax.scatter(x, y1, s=34, fc=fc, ec=ec, lw=0.9, zorder=4)
        ax.plot(xs, ys, color=ec, lw=0.8, alpha=0.6, zorder=1)
    yt = score("llama31_text_geo_summary")["macro_type"]
    ax.scatter(tok["text"], yt, s=40, marker="D", fc=P["text"][0], ec="#6B7280", lw=0.9, zorder=4)
    ax.annotate("Text Only", (tok["text"], yt), xytext=(-2, -12), textcoords="offset points", fontsize=5.8, color="#6B7280")
    yb = score("llama31_t5enc_geo")["macro_type"]
    ax.annotate("", xy=(tok["geo"] - 120, 0.727), xytext=(tok["text"], 0.727),
                arrowprops=dict(arrowstyle="-|>", color="#2E7D32", lw=0.8, mutation_scale=6))
    ax.text((tok["geo"] + tok["text"]) / 2, 0.731, "45% Fewer Tokens", ha="center", fontsize=5.8, color="#2E7D32", weight="bold")
    ax.set_xlim(500, 4000); ax.set_ylim(0.54, 0.745)
    ax.set_xticks([887, 1892, 3464]); ax.set_xticklabels(["887\nTraj.", "1,892\n+ Geo.", "3.5K\n+ Summary / Text"], fontsize=5.8)
    ax.set_xlabel("Median Prompt Tokens", fontsize=6.8, color=INK2)
    _style(ax, "Macro Score (Test Days)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", ms=5, mfc=P["llama"][0], mec=P["llama"][1], label="Llama, T5"),
          Line2D([], [], marker="o", ls="", ms=5, mfc=P["qwen"][0], mec=P["qwen"][1], label="Qwen, T5"),
          Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec="#9CA3AF", label="No T5")]
    ax.legend(handles=hs, fontsize=5.8, frameon=False, loc="lower right", handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "tokens.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    overview(); overview(v2=True); results(); groups(); probe()
    results_v2(); groups_v2(); probe_v2(); tokens()
    print("->", OUT)
