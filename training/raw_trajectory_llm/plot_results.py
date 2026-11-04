"""Create publication-ready PNG and PDF figures from evaluation metrics."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#245A81"
ORANGE = "#D88635"
GRID = "#D9E1E7"


def save(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def validation_curve(folder):
    points = {}
    for name in ("training_history_v1.jsonl", "training_history_v2.jsonl"):
        for line in (folder / name).open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("event") == "validation" and np.isfinite(row["token_nll"]):
                # v2 replaces the failed v1 continuation after step 800.
                if name.endswith("v2.jsonl") or row["step"] <= 800:
                    points[row["step"]] = row["token_nll"]
    x = np.array(sorted(points))
    y = np.array([points[k] for k in x])
    best = np.argmin(y)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")
    for ax in axes:
        ax.plot(x, y, color=BLUE, linewidth=2.1, marker="o", markersize=3)
        ax.scatter([x[best]], [y[best]], color=ORANGE, s=58, zorder=4)
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Validation NLL per answer token")
    axes[0].set_title("Full training trajectory")
    axes[0].annotate(f"Start {y[0]:.3f}", (x[0], y[0]), xytext=(20, -22), textcoords="offset points")
    axes[1].set_xlim(2000, 4050)
    axes[1].set_ylim(0.57, 0.64)
    axes[1].set_title("Late training detail")
    axes[1].annotate(f"Best: step {x[best]:,}\nNLL {y[best]:.4f}",
                     (x[best], y[best]), xytext=(-115, 28), textcoords="offset points",
                     arrowprops={"arrowstyle": "->", "color": ORANGE}, fontsize=9)
    fig.suptitle("Raw trajectory LoRA: validation loss", fontsize=14, fontweight="bold")
    save(fig, folder, "validation_loss")


def wilson(correct, n):
    if not n: return (0, 0)
    z = 1.96
    p = correct / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return center - half, center + half


def bucket_accuracy(folder, metrics):
    records = {r["group"]: r for r in metrics["split_bucket"]}
    buckets = ["single", "pair", "risk", "situation", "scene", "probe"]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.3), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    positions = np.arange(len(buckets))
    width = 0.35
    for offset, split, color in [(-width/2, "val", BLUE), (width/2, "test", ORANGE)]:
        rows = [records.get(f"{split} / {b}",
                            {"accuracy": None, "scored": 0, "correct": 0, "coverage": 0})
                for b in buckets]
        vals = [r["accuracy"] * 100 if r["accuracy"] is not None else np.nan for r in rows]
        bars = axes[0].bar(positions + offset, vals, width, label=split.title(), color=color)
        for bar, row in zip(bars, rows):
            if row["scored"]:
                low, high = wilson(row["correct"], row["scored"])
                axes[0].errorbar(bar.get_x() + bar.get_width()/2, row["accuracy"]*100,
                                 yerr=[[max(0, 100*(row["accuracy"]-low))],
                                       [max(0, 100*(high-row["accuracy"]))]],
                                 color="#263238", capsize=2, fmt="none", linewidth=1)
                axes[0].text(bar.get_x() + bar.get_width()/2, 2,
                             f"{row['correct']}/{row['scored']}", ha="center", va="bottom",
                             rotation=90, color="white", fontsize=8)
        axes[1].bar(positions + offset, [r["coverage"] * 100 for r in rows], width, color=color)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Primary fact accuracy (%)")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color=GRID)
    axes[0].set_axisbelow(True)
    axes[0].set_title("Correct / scored shown inside bars; whiskers are 95% Wilson intervals", fontsize=10)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Coverage (%)")
    axes[1].set_xticks(positions, [b.title() for b in buckets])
    axes[1].grid(axis="y", color=GRID)
    axes[1].set_axisbelow(True)
    fig.suptitle("Raw trajectory LoRA: structured answer accuracy by question bucket",
                 fontsize=13, fontweight="bold")
    save(fig, folder, "accuracy_by_bucket")


def type_accuracy(folder, metrics):
    rows = [r for r in metrics["split_type"]
            if r["group"].startswith("test / ") and r["scored"] >= 15]
    rows = sorted(rows, key=lambda r: (-r["scored"], r["group"]))[:22]
    rows = sorted(rows, key=lambda r: r["accuracy"])
    names = [r["group"].split(" / ", 1)[1] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.9, max(5, len(rows)*0.36 + 1.1)), layout="constrained")
    ax.barh(y, [100*r["accuracy"] for r in rows], color=BLUE)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Test primary fact accuracy (%)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for i, r in enumerate(rows):
        ax.text(100*r["accuracy"] + 1, i, f"{r['correct']}/{r['scored']}",
                va="center", fontsize=8)
    ax.set_title("Most frequent scorable question types on the internal test set",
                 fontsize=13, fontweight="bold")
    save(fig, folder, "test_accuracy_by_type")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    metrics = json.loads((args.folder / "metrics.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    validation_curve(args.folder)
    bucket_accuracy(args.folder, metrics)
    type_accuracy(args.folder, metrics)


if __name__ == "__main__":
    main()
