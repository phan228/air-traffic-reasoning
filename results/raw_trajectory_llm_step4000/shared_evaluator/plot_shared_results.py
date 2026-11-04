"""Create shareable charts from Seokbin's evaluator summary JSON files."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
VAL = json.loads((HERE / "raw_val_task.summary.json").read_text())
TEST = json.loads((HERE / "raw_test_task.summary.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def bucket_chart():
    names = ["Single", "Pair", "Risk", "Scene", "Situation", "Probe"]
    keys = [s.lower() for s in names]
    x = np.arange(len(keys))
    width = 0.37
    fig, ax = plt.subplots(figsize=(10, 5.3))
    a = ax.bar(x - width / 2, [100 * VAL["bucket"][k] for k in keys], width,
               label="Validation", color="#5B8DB8")
    b = ax.bar(x + width / 2, [100 * TEST["bucket"][k] for k in keys], width,
               label="Test", color="#E68B43")
    for bars in (a, b):
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Raw trajectory model — shared evaluator by question bucket")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(0.01, -0.01, "Macro average over question types within each bucket; five free-text types excluded.",
             fontsize=9, color="#555555")
    save(fig, "shared_score_by_bucket")


def type_chart():
    # Filter small cells to keep the chart useful for comparing question types.
    types = [t for t, n in TEST["n_type"].items() if n >= 10]
    types = sorted(types, key=lambda t: TEST["type"][t])[:20]
    labels = [f"{t}  (n={TEST['n_type'][t]})" for t in types]
    values = [100 * TEST["type"][t] for t in types]
    fig, ax = plt.subplots(figsize=(9, 8.6))
    bars = ax.barh(labels, values, color="#C65D58")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Test score (%)")
    ax.set_title("Lowest-scoring question types — raw trajectory model")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(0.01, -0.01, "Types with at least 10 test questions; scores may include partial credit for multi-field answers.",
             fontsize=9, color="#555555")
    save(fig, "shared_lowest_test_types")


if __name__ == "__main__":
    bucket_chart()
    type_chart()
