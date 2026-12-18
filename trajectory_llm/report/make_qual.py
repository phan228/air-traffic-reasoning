"""Qualitative comparison for the report: the same test question answered by the text-only Llama run
(summary + geometry) and by the trajectory-representation Llama run (T5-aligned encoder + geometry + summary).

  ~/miniconda3/envs/myenv/bin/python report/make_qual.py   # -> report/figs/qualitative.pdf, report/fig_data_qualitative.json

Examples were picked from evaluation/runs/llama31_{text,t5enc}_geo_summary_test.jsonl (scores) and
preds/*_test.jsonl (answers); questions are the GPT-4.1-mini rewrites the models saw (teacher/aug_20k_ok.jsonl).
Two cases where only the trajectory representation is right (scene, situation) and one pair case where only the
text prompt is right, to reflect the group results. Truths were checked against the scene data (build_dataset).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for f in (Path.home() / ".local/share/fonts/arial").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figs"
DATA = ROOT / "report" / "fig_data_qualitative.json"

RUN_TEXT, RUN_TRAJ = "llama31_text_geo_summary", "llama31_t5enc_geo_summary"
PICKS = [("2026-08-06_0412_03_B2-1", "Scene"), ("2026-08-20_1028_05_B1-1", "Situation (Next 2 min)"),
         ("2026-08-20_1768_02_A3-1", "Pair")]

K1, KM, NE = "#1F2937", "#6B7280", "#D5D9E0"
B, BD, BF = "#3B63C4", "#24418F", "#EEF3FD"
OK, BAD = "#2E7D32", "#C62828"


def collect():
    ev = lambda f: {r["qa_id"]: r for r in map(json.loads, open(ROOT / "results" / f"{f}_test.jsonl"))}
    T, R = ev(RUN_TEXT), ev(RUN_TRAJ)
    Q = {}
    for line in open(ROOT / "teacher/aug_20k_ok.jsonl"):
        r = json.loads(line)
        Q[r["qa_id"]] = r
    rows = []
    for qid, group in PICKS:
        date, idx = qid.split("_")[0], int(qid.split("_")[1])
        rows.append({"qa_id": qid, "group": group, "scene_date": date, "scene_idx": idx, "type": T[qid]["type"],
                     "question": Q[qid]["question"], "truth": Q[qid]["answer_rule"],
                     "text_answer": T[qid]["conclusion"], "text_score": T[qid]["score"],
                     "traj_answer": R[qid]["conclusion"], "traj_score": R[qid]["score"]})
    return rows


def figure(rows):
    """Three cards; question / truth / answers are aligned across cards, text wrapped by measured width."""
    from matplotlib.font_manager import FontProperties
    W = 5.5
    gap, x0, pad = 0.08, 0.02, 0.08
    cw = (W - 2 * x0 - 2 * gap) / 3
    fig = plt.figure(figsize=(W, 2.0))
    rend = fig.canvas.get_renderer()

    def wrap(s, fs, maxw, weight="normal", style="normal"):
        prop = FontProperties(family="Arial", size=fs, weight=weight, style=style)
        width = lambda t: rend.get_text_width_height_descent(t, prop, ismath=False)[0] / fig.dpi
        import re
        s = re.sub(r"(\d) (min|s|ft|NM|kt)\b", "\\1\u00a0\\2", s)      # keep numbers with their units
        s = re.sub(r"\bmin (\d)", "min\u00a0\\1", s)
        lines, cur = [], ""
        for w in s.split(" "):
            if cur and width(cur + " " + w) > maxw:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        return lines + [cur]

    LH = lambda fs: fs / 72 * 1.22                      # line height in inches
    qfs, tfs, afs = 5.6, 5.0, 5.0
    tw = cw - 2 * pad
    Ql = [wrap(r["question"], qfs, tw, "bold") for r in rows]
    Tl = [wrap("Truth: " + r["truth"], tfs, tw, style="italic") for r in rows]
    Al = [[wrap(r[k], afs, tw - 0.1) for k in ("text_answer", "traj_answer")] for r in rows]
    nQ, nT = max(map(len, Ql)), max(map(len, Tl))
    nA = [max(len(a[j]) for a in Al) for j in range(2)]
    head, hq, ht = 0.17, nQ * LH(qfs) + 0.06, nT * LH(tfs) + 0.07
    ah = [0.12 + n * LH(afs) + 0.03 for n in nA]
    H = 0.02 + head + hq + ht + ah[0] + 0.05 + ah[1] + 0.06 + 0.02
    fig.set_size_inches(W, H)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.6, r=0.05, z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

    def mark(x, y, good):
        ax.add_patch(plt.Circle((x, y), 0.043, color=OK if good else BAD, zorder=6))
        ax.text(x, y - 0.004, "\u2713" if good else "\u2717", fontfamily="DejaVu Sans", fontsize=5.0, weight="bold",
                color="white", ha="center", va="center", zorder=7)

    for i, r in enumerate(rows):
        x = x0 + i * (cw + gap)
        rbox(x, 0.02, cw, H - 0.04, "white", NE, lw=0.7, r=0.07, z=1)
        y = H - 0.02 - 0.1
        ax.text(x + pad, y, r["group"].upper(), fontsize=5.0, weight="bold", color=BD, ha="left", va="center")
        y = H - 0.02 - head
        ax.text(x + pad, y, "\n".join(Ql[i]), fontsize=qfs, weight="bold", color=K1, ha="left", va="top", linespacing=1.22)
        y -= hq
        ax.text(x + pad, y, "\n".join(Tl[i]), fontsize=tfs, color=KM, ha="left", va="top", linespacing=1.22, style="italic")
        y -= ht
        for j, (label, key, fc, ec, lc) in enumerate((("Text Only", "text", "#F3F4F6", NE, KM),
                                                     ("Traj. Repr.", "traj", BF, "#B9C9EF", BD))):
            rbox(x + 0.05, y - ah[j], cw - 0.1, ah[j], fc, ec, lw=0.5, r=0.04, z=2)
            ax.text(x + pad + 0.02, y - 0.065, label, fontsize=4.9, weight="bold", color=lc, ha="left", va="center", zorder=5)
            mark(x + cw - 0.12, y - 0.07, r[key + "_score"] == 1)
            ax.text(x + pad + 0.02, y - 0.12, "\n".join(Al[i][j]), fontsize=afs, color=K1, ha="left", va="top",
                    linespacing=1.22, zorder=5)
            y -= ah[j] + 0.05
    fig.savefig(OUT / "qualitative.pdf")
    plt.close(fig)


if __name__ == "__main__":
    rows = collect()
    DATA.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    figure(rows)
    print("->", OUT / "qualitative.pdf", DATA)
