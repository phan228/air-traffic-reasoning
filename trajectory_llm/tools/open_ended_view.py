"""Side-by-side page of the open-ended (free-text) test answers, for reading them by eye.

The free-text types (C-1, C-2, C-3, A1-7, B1-7) have no single value, so evaluation.extract does not
score them. This writes one self-contained HTML page (template: open_ended_view.html) with, for each
such test question: the question, the rule answer (answer_rule, computed from the data; for future
questions from what happened next), the GPT teacher answer, the greedy answer of every run, and the
scene text of the test file.

A run is a checkpoint name: its answers are read from <preds-dir>/<run>_test.jsonl (llm.predict) and
its configuration from <ckpt-dir>/<run>/best/run.json (a llm.text_only run has "encoder": null and is
shown as "no encoder"). A run without a prediction file yet is listed as pending, with no answers.

    python -m evaluation.open_ended_view \
        --runs llama31_traj llama31_traj_geo llama31_traj_geo_summary llama31_text_geo_summary \
        --out evaluation/runs/open_ended_test.html
"""
import argparse
import datetime
import json
import re
from pathlib import Path

# type -> (short name, scope); order is the page order
FREE_TEXT = {
    "C-1": ("Traffic right now", "whole scene · observed"),
    "C-2": ("Next 2 minutes", "whole scene · future"),
    "C-3": ("What to watch", "whole scene · observed"),
    "A1-7": ("One aircraft, past 2 min", "one aircraft · observed"),
    "B1-7": ("One aircraft, next 2 min", "one aircraft · future"),
}
TEMPLATE = Path(__file__).resolve().parent / "open_ended_view.html"
QUESTION = re.compile(r"\n\nQuestion:\s*(.+?)\s*$", re.S)
AIRCRAFT_LINE = re.compile(r"^AC\d+ \(", re.M)


def load_run(name: str, preds_dir: Path, ckpt_dir: Path) -> tuple[dict, dict]:
    """Run description for the page, and its answers by question id."""
    pred = preds_dir / f"{name}_test.jsonl"
    answers = {}
    if pred.exists():
        for line in pred.open():
            r = json.loads(line)
            answers[r.get("id") or r["qa_id"]] = r["answer"]
    config = {}
    run_json = ckpt_dir / name / "best" / "run.json"
    if run_json.exists():
        d = json.loads(run_json.read_text())
        a = d.get("args", {})
        excl = Path(a["exclude_ids"]) if a.get("exclude_ids") else None
        config = {
            "llm": a.get("llm"),
            "encoder": Path(a["encoder"]).parent.name if a.get("encoder") else None,
            "geometry": bool(a.get("geometry")),
            "text": a.get("text") or "encoder",          # runs before --text existed had no scene text
            "excluded": len(excl.read_text().split()) if excl and excl.exists() else 0,
            "val_loss": d.get("val_loss"),
            "step": d.get("step"),
        }
    return {"name": name, "pred": str(pred), "has_preds": pred.exists(), "config": config}, answers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="share/aug_teacher_20k/internal_split_raw16k/summary_test.jsonl")
    ap.add_argument("--runs", nargs="+", default=["llama31_traj", "llama31_traj_geo", "llama31_traj_geo_summary",
                                                  "llama31_text_geo_summary"])
    ap.add_argument("--preds-dir", default="preds")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out", default="evaluation/runs/open_ended_test.html")
    a = ap.parse_args()

    runs, answers = [], []
    for name in a.runs:
        info, ans = load_run(name, Path(a.preds_dir), Path(a.ckpt_dir))
        runs.append(info)
        answers.append(ans)

    order = {t: i for i, t in enumerate(FREE_TEXT)}
    questions = []
    for line in open(a.test):
        r = json.loads(line)
        if r["type"] not in FREE_TEXT:
            continue
        user = r["prompt"][-1]["content"]
        m = QUESTION.search(user)
        scene = user[:m.start()] if m else user
        questions.append({
            "id": r["id"],
            "type": r["type"],
            "future": bool(r["future"]),
            "question": m.group(1) if m else r.get("question_rule", ""),
            "rule": r.get("answer_rule"),
            "gpt": r["completion"][0]["content"],
            "answers": [ans.get(r["id"]) for ans in answers],
            "n_ac": len(AIRCRAFT_LINE.findall(scene)),
            "scene": scene,
        })
    questions.sort(key=lambda q: (order[q["type"]], q["id"]))

    data = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "test": a.test,
        "types": [{"code": t, "name": n, "scope": s} for t, (n, s) in FREE_TEXT.items()],
        "runs": runs,
        "questions": questions,
    }
    template = TEMPLATE.read_text()
    assert template.count("__DATA__") == 1, "template must hold one __DATA__ placeholder"
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")   # keep </script> out of the JSON
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__DATA__", payload))

    print(f"{len(questions)} free-text questions -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    for run, ans in zip(runs, answers):
        n = sum(q["id"] in ans for q in questions)
        print(f"  {run['name']}: {n}/{len(questions)} answered" + ("" if run["has_preds"] else " (no prediction file yet)"))


if __name__ == "__main__":
    main()
