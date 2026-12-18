"""t-SNE of the per-aircraft trajectory representation h_i (T5-aligned encoder) on the test days.

  CUDA_VISIBLE_DEVICES="" python report/make_embed.py compute   # encoder (CPU) + t-SNE -> report/fig_data_embedding.npz
  python report/make_embed.py plot                              # -> report/figs/embedding.pdf (from the npz only)

Scenes are sampled evenly over the two test days (Aug 6, 20); one point per aircraft per scene.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "viz"))
CACHE = ROOT / "report" / "fig_data_embedding.npz"
OUT = ROOT / "report" / "figs"
ENC = ROOT / "checkpoints/enc_t5align_full/best.pt"
TEST_DAYS = ["2026-08-06", "2026-08-20"]
SCENES_PER_DAY = 120


def compute():
    import torch
    import build_dataset as B
    from llm.model import load_encoder
    from scenes import get_scene
    from sklearn.manifold import TSNE

    torch.set_num_threads(8)
    t0 = time.time()
    enc, norm = load_encoder(ENC, "cpu")
    H, side, apt, alt, t_rwy, day_id = [], [], [], [], [], []
    n_sc = 0
    for di, date in enumerate(TEST_DAYS):
        day = B.load_day(date)
        for i in np.linspace(0, len(day.scenes) - 1, SCENES_PER_DAY).astype(int):
            sc = get_scene(day, int(i))
            obs = sc["obs"][..., :3]
            if np.isnan(obs).any():
                continue
            x = (obs.astype(np.float32) - norm[0]) / (norm[1] - norm[0])
            with torch.no_grad():
                agent, _, _ = enc.encode(torch.from_numpy(x)[None])
            a = sc["aircraft"]
            H.append(agent[0].float().numpy())
            side += list(a.side.astype(str)); apt += list(a.airport.astype(str))
            alt += list(obs[:, -1, 2]); t_rwy += list(a.land_in_s.to_numpy(float)); day_id += [di] * len(a)
            n_sc += 1
        print(date, n_sc, f"{time.time() - t0:.0f}s", flush=True)
    H = np.concatenate(H)
    print("aircraft", len(H), "dim", H.shape[1], flush=True)
    xy = TSNE(n_components=2, perplexity=40, init="pca", random_state=0).fit_transform(H)
    np.savez_compressed(CACHE, xy=xy.astype(np.float32), side=np.array(side), airport=np.array(apt), alt=np.array(alt, np.float32),
                        t_rwy=np.array(t_rwy, np.float32), day=np.array(day_id), scenes=n_sc)
    print("->", CACHE, f"{time.time() - t0:.0f}s total")


def plot():
    """Clean t-SNE panels in the style of representation-learning papers: no frames or background, small translucent
    points in the paper's semantic colours (Fig. 1/2), a perceptually uniform sequential map for altitude."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    d = np.load(CACHE)
    xy, side, apt, alt = d["xy"], d["side"], d["airport"], d["alt"]
    K1, K2 = "#1F2937", "#4B5563"
    ARR, DEP = "#0F7C90", "#D98E1E"                       # same as Fig. 1 / Fig. 2
    APT = {"KJFK": ("JFK", "#3B63C4"), "KEWR": ("EWR", "#E0703A"), "KLGA": ("LGA", "#8467C2")}
    cmap = LinearSegmentedColormap.from_list("crest", ["#C7E6C1", "#7CC3A6", "#3E9D9F", "#2C7299", "#2A4785", "#25265E"])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(xy))                      # random draw order: no colour sits on top by construction

    fig, axs = plt.subplots(1, 3, figsize=(5.5, 2.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.12, wspace=0.04)
    kw = dict(s=1.4, linewidths=0, rasterized=True)

    def frame(ax, title):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7, weight="bold", color=K1, pad=2)
        ax.set_aspect("equal", adjustable="datalim")

    def legend(ax, items):
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, color=c, label=l) for l, c in items], fontsize=5.8, frameon=False,
                  loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(items), handletextpad=0.1, columnspacing=1.1, borderaxespad=0.1,
                  labelcolor=K2)

    ax = axs[0]
    c = np.where(side == "arr", ARR, DEP)
    ax.scatter(xy[order, 0], xy[order, 1], c=c[order], alpha=0.55, **kw)
    frame(ax, "Flight Type"); legend(ax, [("Arrival", ARR), ("Departure", DEP)])

    ax = axs[1]
    o2 = np.argsort(alt)                                  # high altitudes drawn last
    vmax = np.percentile(alt, 98)
    sc = ax.scatter(xy[o2, 0], xy[o2, 1], c=alt[o2], cmap=cmap, vmin=0, vmax=vmax, alpha=0.75, **kw)
    frame(ax, "Altitude")
    cax = ax.inset_axes([0.27, -0.06, 0.46, 0.028])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    top = int(vmax // 1000 * 1000)
    cb.set_ticks([0, top]); cb.set_ticklabels(["0 ft", f"{top:,} ft"]); cb.ax.tick_params(labelsize=5.4, length=0, pad=1.5, labelcolor=K2)
    cb.outline.set_visible(False); cb.solids.set_rasterized(True)

    ax = axs[2]
    c = np.array([APT.get(a, ("", "#C7CCD4"))[1] for a in apt])
    ax.scatter(xy[order, 0], xy[order, 1], c=c[order], alpha=0.55, **kw)
    frame(ax, "Airport"); legend(ax, list(APT.values()))
    fig.savefig(OUT / "embedding.pdf", dpi=400)
    print("->", OUT / "embedding.pdf", f"({len(xy)} aircraft, {int(d['scenes'])} scenes)")


if __name__ == "__main__":
    {"compute": compute, "plot": plot}[sys.argv[1]]()
