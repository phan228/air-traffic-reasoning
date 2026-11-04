"""Write a readable Markdown summary of the raw trajectory evaluation."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def percent(x):
    return f"{100*x:.1f}%"


def wilson(correct, n):
    z = 1.96
    p = correct / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return center - half, center + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    metrics = json.loads((folder / "metrics.json").read_text())
    by_split = {r["group"]: r for r in metrics["split"]}
    by_bucket = {r["group"]: r for r in metrics["split_bucket"]}
    by_future = {r["group"]: r for r in metrics["split_future"]}
    rows = [json.loads(line) for line in (folder / "scored_predictions.jsonl").open()]
    capped = Counter(r["split"] for r in rows if not r["eos"])
    unknown_ac = Counter(r["split"] for r in rows if r["unknown_aircraft_ids"])
    lines = [
        "# Raw trajectory LoRA evaluation — step 4,000",
        "",
        "## Method",
        "",
        "The step 4,000 adapter was selected using the lowest sampled validation NLL during training. "
        "Greedy decoding generated up to 192 answer tokens for every example in the full internal validation "
        "and test splits. The split is by day, with no scene overlap.",
        "",
        "**Primary fact accuracy** compares an answer's extracted structured fact with the dataset's `value` field. "
        "An example is included only when the same extractor correctly recovers the value from the reference answer. "
        "Coverage is the fraction included. Some compound answers have additional claims that this metric does not "
        "check. Questions without a structured value are excluded. Token F1 measures wording overlap with the "
        "reference; it is not an accuracy score.",
        "",
        "## Overall results",
        "",
        "| Split | Correct / scored | Accuracy | 95% Wilson interval | Coverage | Token F1 | Reached 192-token cap | Unknown aircraft IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("val", "test"):
        r = by_split[split]
        low, high = wilson(r["correct"], r["scored"])
        lines.append(f"| {split.title()} | {r['correct']}/{r['scored']} | {percent(r['accuracy'])} | "
                     f"{percent(low)}–{percent(high)} | {percent(r['coverage'])} "
                     f"({r['scored']}/{r['total']}) | {r['mean_token_f1']:.3f} | "
                     f"{capped[split]}/{r['total']} | {unknown_ac[split]}/{r['total']} |")
    lines += ["", "## Accuracy by question bucket", "",
              "| Bucket | Validation correct / scored | Validation accuracy | Test correct / scored | Test accuracy | Test coverage |",
              "|---|---:|---:|---:|---:|---:|"]
    for bucket in ("single", "pair", "risk", "situation", "scene", "probe"):
        val, test = by_bucket[f"val / {bucket}"], by_bucket[f"test / {bucket}"]
        lines.append(f"| {bucket.title()} | {val['correct']}/{val['scored']} | "
                     f"{percent(val['accuracy']) if val['accuracy'] is not None else '—'} | "
                     f"{test['correct']}/{test['scored']} | "
                     f"{percent(test['accuracy']) if test['accuracy'] is not None else '—'} | "
                     f"{percent(test['coverage'])} |")
    lines += ["", "## Current and future questions", "",
              "| Split | Question group | Correct / scored | Accuracy | Coverage |",
              "|---|---|---:|---:|---:|"]
    for split in ("val", "test"):
        for kind in ("current", "future"):
            r = by_future[f"{split} / {kind}"]
            lines.append(f"| {split.title()} | {kind.title()} | {r['correct']}/{r['scored']} | "
                         f"{percent(r['accuracy']) if r['accuracy'] is not None else '—'} | "
                         f"{percent(r['coverage'])} |")
    test_types = {r["group"].split(" / ", 1)[1]: r for r in metrics["split_type"]
                  if r["group"].startswith("test / ")}
    lines += [
        "", "## Main findings", "",
        f"- Test primary-fact accuracy was {percent(by_split['test']['accuracy'])}; validation was "
        f"{percent(by_split['val']['accuracy'])}. Their 95% intervals overlap, so the difference should not be "
        "interpreted as a clear gain on test.",
        f"- Multi-aircraft reasoning was hardest: risk questions scored "
        f"{percent(by_bucket['test / risk']['accuracy'])} and pair questions "
        f"{percent(by_bucket['test / pair']['accuracy'])}, compared with "
        f"{percent(by_bucket['test / scene']['accuracy'])} for scene questions.",
        f"- Test current and future questions were similar at "
        f"{percent(by_future['test / current']['accuracy'])} and "
        f"{percent(by_future['test / future']['accuracy'])}, respectively.",
        f"- The extrapolated closest-approach question type E1-1 scored "
        f"{test_types['E1-1']['correct']}/{test_types['E1-1']['scored']} for its distance-and-time fact. "
        "The model often produced plausible prose with incorrect numbers.",
        "- The probe bucket's 100% result applies only to the scorable subset, mainly negative-control questions. "
        "Its coverage is low and does not establish 100% performance on all probe questions.",
    ]
    lines += [
        "", "## Interpretation and limits", "",
        "- The reported accuracy covers the primary structured fact. Extra numbers and explanations can still be wrong, "
        "even when that fact is correct. Review `errors.csv` and `scored_predictions.jsonl` for examples.",
        "- Parser coverage varies by bucket. The situation and probe buckets contain many open-ended or negated-premise "
        "questions that are not automatically scored.",
        "- These are internal August 2026 validation and test days from the supplied training-day dataset. The separate "
        "official holdout days described in the source README were not supplied.",
        "- No raw-trajectory zero-shot, text-summary, or image baseline results are included here, so these numbers "
        "do not establish a gain over those baselines.",
        "- Windows Task Scheduler returned a nonzero launcher result after generation. All four worker files contained "
        "their expected record counts, every JSON record parsed, and all 3,244 IDs matched the split files; no worker "
        "runtime error appeared in their logs. The reported metrics use these complete outputs.",
        "", "## Files", "",
        "- `validation_loss.png` and `.pdf`: training validation NLL.",
        "- `accuracy_by_bucket.png` and `.pdf`: bucket accuracy and scorer coverage.",
        "- `test_accuracy_by_type.png` and `.pdf`: most frequent scorable test question types.",
        "- `metrics.json`: complete aggregate metrics by split, bucket, type, and future/current status.",
        "- `scored_predictions.jsonl`: every generated answer, reference answer, extracted fact, and score.",
        "- `errors.csv`: automatically scored mistakes for manual review.",
        "- `predictions-gpu*.jsonl`: raw generated answers from the four GPU workers.",
        "",
    ]
    (folder / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
