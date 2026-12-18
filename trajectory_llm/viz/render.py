"""Maps and the briefing video for the demo slides.

  python viz/render.py static 2026-08-20 2116 out.png          # one scene: last 2 min of every aircraft
  python viz/render.py video briefs.json out.mp4

Positions come from the day's scene files (x east / y north in NM from the airspace centre, altitude in ft) and are
drawn on an Esri light-grey basemap (inverse azimuthal-equidistant projection to lat/lon, then Web Mercator).
Arrivals are teal, departures orange; aircraft named in the current briefing get a red ring.
Video: one briefing every 60 s of traffic; each 60 s is played in SEG_S seconds with positions interpolated between
the 6-s track points; the briefing text types in; the question is not shown.
"""
import io
import json
import math
import re
import sys
import textwrap
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset as B  # noqa: E402
from scenes import get_scene  # noqa: E402

CENTER = (40.7033, -73.9400)
R_NM = 6371.0088 / 1.852
APTS = {"JFK": (7.35, -3.8), "LGA": (3.06, 4.44), "EWR": (-10.41, -0.64)}
ARR, DEP, HI, INK = "#0F7C90", "#D98E1E", "#D1495B", "#1B2A41"
plt.rcParams["animation.ffmpeg_path"] = "/usr/bin/ffmpeg"
from matplotlib import font_manager  # noqa: E402
for _f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):   # Arial (msttcorefonts), if installed
    font_manager.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["Arial", "Liberation Sans"]


def inv_aeqd(x, y):
    p0, l0 = map(math.radians, CENTER)
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = np.hypot(x, y)
    c = rho / R_NM
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.cos(c) * np.sin(p0) + np.where(rho > 0, y * np.sin(c) * np.cos(p0) / np.where(rho > 0, rho, 1), 0))
        lon = l0 + np.arctan2(x * np.sin(c), rho * np.cos(p0) * np.cos(c) - y * np.sin(p0) * np.sin(c))
    return np.degrees(lat), np.degrees(lon)


def merc_xy(x_nm, y_nm):
    lat, lon = inv_aeqd(x_nm, y_nm)
    return np.radians(lon) * 6378137.0, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0


def basemap(x0, x1, y0, y1, z=9):
    """Esri light grey tiles covering the Mercator box -> (image, extent)."""
    def lonlat(mx, my):
        return np.degrees(mx / 6378137.0), np.degrees(2 * np.arctan(np.exp(my / 6378137.0)) - np.pi / 2)
    def tile(lat, lon):
        n = 2 ** z
        return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    lo0, la0 = lonlat(x0, y0)
    lo1, la1 = lonlat(x1, y1)
    tx0, ty0 = tile(la1, lo0)
    tx1, ty1 = tile(la0, lo1)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{ty}/{tx}"
            req = urllib.request.Request(url, headers={"User-Agent": "research-figure-script/1.0"})
            t = Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=30).read())).convert("RGB").resize((256, 256))
            img.paste(t, ((tx - tx0) * 256, (ty - ty0) * 256))
    n = 2 ** z
    ex0, ex1 = (tx0 / n * 360 - 180), ((tx1 + 1) / n * 360 - 180)
    ey1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty0 / n))))
    ey0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty1 + 1) / n))))
    mx0, my0 = np.radians(ex0) * 6378137.0, np.log(np.tan(np.pi / 4 + np.radians(ey0) / 2)) * 6378137.0
    mx1, my1 = np.radians(ex1) * 6378137.0, np.log(np.tan(np.pi / 4 + np.radians(ey1) / 2)) * 6378137.0
    return np.asarray(img), (mx0, mx1, my0, my1)


def frame_box(points_xy, aspect, pad=0.08):
    """Mercator box around points with the given width/height aspect."""
    xs, ys = points_xy[:, 0], points_xy[:, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2


def place_labels(ax, pts, texts, colors, fontsize, avoid=()):
    """Greedy placement: for each point try 8 offsets, keep the first box that hits no other label or dot."""
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    pp = to_px(np.asarray(pts))
    dots = np.vstack([pp] + [to_px(np.asarray(a)) for a in avoid if len(a)]) if avoid else pp
    cw, chh = fontsize * 0.62 * fig.dpi / 72, fontsize * 1.35 * fig.dpi / 72
    placed = []
    bbox = ax.get_window_extent()
    order = np.argsort(pp[:, 1])[::-1]
    for i in order:
        (px, py), t = pp[i], texts[i]
        w = len(t) * cw
        best = None
        for dx, dy in [(9, 4), (9, -chh - 4), (-w - 9, 4), (-w - 9, -chh - 4), (-w / 2, 10), (-w / 2, -chh - 12),
                       (14, 16), (-w - 14, 16), (14, -chh - 18), (-w - 14, -chh - 18)]:
            box = (px + dx, py + dy, px + dx + w, py + dy + chh)
            if box[0] < bbox.x0 + 2 or box[2] > bbox.x1 - 2 or box[1] < bbox.y0 + 2 or box[3] > bbox.y1 - 2:
                continue
            hit = any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed)
            hit = hit or any(box[0] - 3 < d[0] < box[2] + 3 and box[1] - 3 < d[1] < box[3] + 3 for d in dots)
            if not hit:
                best = (dx, dy, box)
                break
        if best is None:
            best = (9, 4, (px + 9, py + 4, px + 9 + w, py + 4 + chh))
        dx, dy, box = best
        placed.append(box)
        ax.annotate(t, xy=pts[i], xytext=(dx * 72 / fig.dpi, dy * 72 / fig.dpi), textcoords="offset points",
                    fontsize=fontsize, weight="bold", color=colors[i], va="bottom", ha="left", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def draw_airports(ax, fs):
    for k, (x, y) in APTS.items():
        mx, my = merc_xy([x], [y])
        ax.plot(mx, my, marker="s", ms=6, color=INK, zorder=4)
        ax.annotate(k, (mx[0], my[0]), xytext=(5, -11), textcoords="offset points", fontsize=fs, weight="bold", color=INK, zorder=4)


def static(date, idx, out):
    day = B.load_day(date)
    sc = get_scene(day, idx)
    obs = sc["obs"][..., :3]
    a = sc["aircraft"]
    tr = [merc_xy(o[:, 0], o[:, 1]) for o in obs]
    allp = np.vstack([np.c_[x, y] for x, y in tr] + [np.c_[merc_xy(*np.array(list(APTS.values())).T)]])
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=200)
    box = frame_box(allp, 7.2 / 6.0)
    img, ext = basemap(*box)
    ax.imshow(img, extent=ext, origin="upper", zorder=0)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9AA5B1")
    draw_airports(ax, 9)
    pts, texts, cols = [], [], []
    for (mx, my), r, o in zip(tr, a.itertuples(), obs):
        c = ARR if r.side == "arr" else DEP
        ax.plot(mx, my, color=c, lw=2.2, zorder=3, solid_capstyle="round", alpha=0.9)
        ax.plot(mx[-1], my[-1], marker="o", ms=6.5, color=c, mec="white", mew=1.1, zorder=5)
        pts.append((mx[-1], my[-1])); texts.append(f"AC{r.ac} {o[-1, 2]:,.0f} ft"); cols.append(c)
    fig.tight_layout(pad=0.2)
    place_labels(ax, pts, texts, cols, 8.5)
    ax.text(0.01, 0.99, f"{date} {local(sc['t0'])} (test day) · last 2 min · dot = now", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    leg = [plt.Line2D([], [], color=ARR, lw=2.5, label="arrival"), plt.Line2D([], [], color=DEP, lw=2.5, label="departure")]
    ax.legend(handles=leg, loc="lower left", fontsize=8, frameon=True, framealpha=0.85)
    ax.text(0.99, 0.01, "Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color="#5C6B73", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    fig.savefig(out, dpi=200)
    print("saved", out)


def local(t0):
    import datetime
    return (datetime.datetime.utcfromtimestamp(t0) - datetime.timedelta(hours=4)).strftime("%H:%M:%S EDT")


def brief_text(ans, limit=230):
    """First sentences of an answer (its conclusion), up to about `limit` characters."""
    sents = re.split(r"(?<=[.!?])\s+", ans.strip())
    out = ""
    for s in sents:
        if out and len(out) + len(s) > limit:
            break
        out = (out + " " + s).strip()
    return out


def video(briefs_json, out, seg_s=7.0, fps=15, questions=None, model="Llama 3.1-8B"):
    """questions: the question used for each briefing in turn (rotating); answers must be in briefs_json."""
    briefs = {int(b["scene_id"][11:]): b for b in json.load(open(briefs_json))}
    idxs = sorted(i for i in briefs if 2100 <= i <= 2118)
    date = briefs[idxs[0]]["scene_id"][:10]
    day = B.load_day(date)
    scenes = {i: get_scene(day, i) for i in idxs + [idxs[-1] + 2]}
    # tracks per flight: time -> (x, y, alt), from every loaded scene (6-s grid)
    tracks = {}
    for sc in scenes.values():
        times = sc["t0"] + np.arange(-120, 1, 6)
        for r, o in zip(sc["aircraft"].itertuples(), sc["obs"][..., :3]):
            d = tracks.setdefault(r.flight_id, {"side": r.side, "pts": {}})
            for t, p in zip(times, o):
                if np.isfinite(p).all():
                    d["pts"][int(t)] = p
    for d in tracks.values():
        ts = np.array(sorted(d["pts"]))
        d["t"] = ts
        d["p"] = np.array([d["pts"][t] for t in ts])
        d["m"] = np.c_[merc_xy(d["p"][:, 0], d["p"][:, 1])]
    pos = np.vstack([d["m"] for d in tracks.values()])
    lo, hi = np.percentile(pos, 2, axis=0), np.percentile(pos, 98, axis=0)
    pos = pos[(pos >= lo).all(1) & (pos <= hi).all(1)]
    allp = np.vstack([pos, np.c_[merc_xy(*np.array(list(APTS.values())).T)]])
    W, Hh = 12.8, 7.2
    fig = plt.figure(figsize=(W, Hh), dpi=100)
    axm = fig.add_axes([0.01, 0.02, 0.58, 0.96])
    box = frame_box(allp, (0.58 * W) / (0.96 * Hh), pad=0.06)
    img, ext = basemap(*box)
    axt = fig.add_axes([0.61, 0.02, 0.38, 0.96]); axt.axis("off")
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=3500, extra_args=["-pix_fmt", "yuv420p"])
    n_seg = int(seg_s * fps)
    with writer.saving(fig, out, dpi=100):
        for k, i in enumerate(idxs):
            b = briefs[i]
            q = questions[k % len(questions)]
            text = brief_text(b["answers"][q], 300)
            named = {int(m) for m in re.findall(r"AC(\d+)", text)}
            acmap = {a["flight_id"]: a["ac"] for a in b["aircraft"]}
            for f in range(n_seg):
                tau = b["t0"] + 60.0 * f / n_seg
                axm.cla(); axt.cla(); axt.axis("off")
                axm.imshow(img, extent=ext, origin="upper", zorder=0)
                axm.set_xlim(box[0], box[1]); axm.set_ylim(box[2], box[3]); axm.set_xticks([]); axm.set_yticks([])
                draw_airports(axm, 9)
                pts, texts, cols = [], [], []
                for fid, d in tracks.items():
                    t = d["t"]
                    if tau < t[0]:
                        continue
                    if tau > t[-1] + 3:                 # landed / left: keep the briefing's aircraft, faded, at its last point
                        ac = acmap.get(fid)
                        if ac is None:
                            continue
                        lx, ly = d["m"][-1]
                        c = ARR if d["side"] == "arr" else DEP
                        axm.plot(lx, ly, marker="o", ms=6, color=c, alpha=0.45, mec="white", mew=1.0, zorder=5)
                        if ac in named:
                            axm.plot(lx, ly, marker="o", ms=17, mfc="none", mec=HI, mew=2.2, zorder=6)
                        pts.append((lx, ly)); texts.append(f"AC{ac} {'landed' if d['side'] == 'arr' else 'left'}")
                        cols.append(HI if ac in named else "#8AA1B1")
                        continue
                    sel = (t >= tau - 120) & (t <= tau)
                    hx = np.interp(tau, t, d["m"][:, 0]); hy = np.interp(tau, t, d["m"][:, 1])
                    tx = np.r_[d["m"][sel, 0], hx]; ty = np.r_[d["m"][sel, 1], hy]
                    c = ARR if d["side"] == "arr" else DEP
                    axm.plot(tx, ty, color=c, lw=2.0, alpha=0.85, zorder=3, solid_capstyle="round")
                    axm.plot(hx, hy, marker="o", ms=6, color=c, mec="white", mew=1.0, zorder=5)
                    ac = acmap.get(fid)
                    if ac is not None:
                        if ac in named:
                            axm.plot(hx, hy, marker="o", ms=17, mfc="none", mec=HI, mew=2.2, zorder=6)
                        alt = np.interp(tau, t, d["p"][:, 2])
                        pts.append((hx, hy)); texts.append(f"AC{ac} {alt / 100:,.0f}"); cols.append(HI if ac in named else c)
                place_labels(axm, pts, texts, cols, 8)
                axm.text(0.99, 0.01, "Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors · labels: AC, flight level",
                         transform=axm.transAxes, ha="right", va="bottom", fontsize=6.5, color="#5C6B73",
                         bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
                # right panel
                T = dict(transform=axt.transAxes)
                axt.text(0.02, 0.97, "Live traffic briefing", fontsize=20, weight="bold", color=INK, va="top", **T)
                axt.text(0.02, 0.905, f"{model} + trajectory encoder · held-out test day", fontsize=11, color="#5C6B73", va="top", **T)
                axt.text(0.02, 0.82, local(int(tau)), fontsize=30, weight="bold", color=ARR, va="top", **T)
                axt.text(0.02, 0.715, "Aug 20, 2026 · New York area (JFK · LGA · EWR) · traffic ×9", fontsize=10, color="#5C6B73", va="top", **T)
                axt.add_patch(plt.Rectangle((0.0, 0.17), 1.0, 0.48, transform=axt.transAxes, fc="#EEF2F6", ec="none"))
                axt.text(0.04, 0.62, f"Briefing · {local(b['t0'])[:5]}", fontsize=12, weight="bold", color=HI, va="top", **T)
                shown = text[: int(len(text) * min(1.0, (f + 1) / (fps * 2.2)))]
                axt.text(0.04, 0.56, "\n".join(textwrap.wrap(shown, 50)), fontsize=12.5, color=INK, va="top", linespacing=1.45, **T)
                axt.text(0.02, 0.145, "A new briefing every 60 s of traffic, generated from the\nencoder tokens and the scene text. "
                         "Circled = aircraft named\nin the briefing.", fontsize=9.5, color="#5C6B73", va="top", **T)
                axt.plot([0.02, 0.98], [0.035, 0.035], color="#DDE3EA", lw=4, transform=axt.transAxes, solid_capstyle="round")
                axt.plot([0.02, 0.02 + 0.96 * (k + f / n_seg) / len(idxs)], [0.035, 0.035], color=ARR, lw=4,
                         transform=axt.transAxes, solid_capstyle="round")
                writer.grab_frame()
                if k == 0 and f == int(fps * 3):
                    fig.savefig(str(out).replace(".mp4", "_poster.png"), dpi=100)
            print(f"segment {k + 1}/{len(idxs)} done", flush=True)
    print("saved", out)


if __name__ == "__main__":
    if sys.argv[1] == "static":
        static(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        video(sys.argv[2], sys.argv[3], questions=json.load(open(sys.argv[4])))
