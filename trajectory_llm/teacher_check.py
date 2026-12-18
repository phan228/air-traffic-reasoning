"""Check teacher responses. Only those that pass are kept as teacher questions and answers.

Rejected if any check fails:
  parse     not JSON, or question/answer/value is missing
  value     value differs from the original (the teacher must not change the answer)
  ac        an AC number not in the scene appears (numbers in the original question/answer are allowed: E5-1's missing aircraft)
  future    uses a number that exists only in evidence.fut, i.e. evidence the student model cannot see
  unknown   a number that comes from nowhere (with --allow-unknown it passes but is flagged)
  word      uses words like 'evidence' or 'JSON'
  question  the rewritten question has an AC number, number or time condition not in the original question
            (leaks the answer or changes the scope)

Numbers must come from the original question/answer, value, evidence.obs, the system prompt (airports, runways)
or reference values (2 min, 3 NM, 1,000 ft …). Rounding is allowed (3,175 → 3,200, 16.0 → 16, -1,396 fpm → 1,400 fpm).

    python teacher_check.py data/datasets/aug_train/qa.jsonl teacher/pilot_responses.jsonl --out teacher/pilot
      → teacher/pilot_ok.jsonl, teacher/pilot_rejected.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from teacher import SYSTEM_PROMPT
from teacher_run import cost

NUM = re.compile(r"(?<![A-Za-z])-?\d[\d,]*(?:\.\d+)?")
AC = re.compile(r"\bAC(\d+)\b")
DUR = re.compile(r"(\d+) min (\d+) s")
WORDS = re.compile(r"\b(evidence|json)\b", re.I)
# Only forward-looking time conditions count. "per minute", "do next", "last two minutes" do not add a new time condition.
TIMEFRAME = re.compile(r"\b(within|in the next|over the next|next (?:\d+|two|few|couple))\b", re.I)
CONSTANTS = {0, 1, 2, 3, 4, 5, 6, 10, 30, 60, 90, 120, 1000, 2.5}


def numbers(text: str) -> list[float]:
    text = AC.sub(" ", text)                         # AC numbers are checked separately
    return [float(m.replace(",", "")) for m in NUM.findall(text) if m.replace(",", "").strip("-")]


def flat_numbers(o) -> set[float]:
    """All numbers in the JSON, including numbers inside strings ('16.0 NM southwest', 'AC23 minus AC38 = -2975')."""
    out = set()
    if isinstance(o, bool) or o is None:
        return out
    if isinstance(o, (int, float)):
        out.add(float(o))
    elif isinstance(o, str):
        out.update(numbers(o))
    elif isinstance(o, dict):
        for k, v in o.items():
            out |= flat_numbers(k) if isinstance(k, str) and k[:1] in "-0123456789" else set()
            out |= flat_numbers(v)
    elif isinstance(o, list):
        for v in o:
            out |= flat_numbers(v)
    return out


def durations(text: str) -> set[float]:
    """Lets it pass when the teacher rewrites '1 min 30 s' as '90 seconds'."""
    return {int(m) * 60 + int(s) for m, s in DUR.findall(text)}


def near(n: float, pool: set[float]) -> bool:
    n = abs(n)
    for a in pool:
        a = abs(a)
        if n == a or abs(n - a) <= 0.02 * a:
            return True
        if n in (round(a), round(a, 1), round(a, -1), round(a, -2)) or (a >= 2000 and n == round(a, -3)):
            return True
    return False


SYSTEM_NUMBERS = set(numbers(SYSTEM_PROMPT))


def check(q: dict, content: str, n_ac: int, allow_unknown: bool) -> tuple[list[str], dict | None]:
    try:
        t = json.loads(content)
        if not all(k in t for k in ("question", "answer", "value")):
            raise ValueError
    except (ValueError, TypeError):
        return ["parse"], None
    reasons = []
    if json.dumps(t["value"], sort_keys=True) != json.dumps(q["value"], sort_keys=True):
        reasons.append("value")
    text = f"{t['question']} {t['answer']}"
    orig = f"{q['question']} {q['answer']}"
    ok_ac = set(range(1, n_ac + 1)) | {int(x) for x in AC.findall(orig)}
    if any(int(x) not in ok_ac for x in AC.findall(text)):
        reasons.append("ac")
    allowed = (set(numbers(orig)) | flat_numbers(q["value"]) | flat_numbers(q["evidence"].get("obs"))
               | SYSTEM_NUMBERS | CONSTANTS | durations(orig))
    fut = flat_numbers(q["evidence"].get("fut"))
    unknown = []
    for n in numbers(text):
        if near(n, allowed):
            continue
        if near(n, fut):
            reasons.append("future")
            break
        unknown.append(n)
    if unknown and not allow_unknown:
        reasons.append("unknown")
    if WORDS.search(t["answer"]):
        reasons.append("word")
    tq, oq = t["question"], q["question"]
    if (set(AC.findall(tq)) - set(AC.findall(oq))
            or any(not near(n, set(numbers(oq)) | CONSTANTS) for n in numbers(tq))
            or (TIMEFRAME.search(tq) and not TIMEFRAME.search(oq))):
        reasons.append("question")
    return reasons, {"question": t["question"], "answer": t["answer"], "unknown_numbers": unknown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qa_jsonl", help="qa.jsonl of the dataset the requests were built from (also reads scenes.jsonl in the same folder)")
    ap.add_argument("responses")
    ap.add_argument("--out", required=True, help="output prefix. <out>_ok.jsonl, <out>_rejected.jsonl")
    ap.add_argument("--allow-unknown", action="store_true")
    ap.add_argument("--model", default="gpt-4.1-mini", help="for cost calculation")
    a = ap.parse_args()

    with open(a.qa_jsonl) as f:
        qa = {q["qa_id"]: q for q in map(json.loads, f)}
    with open(Path(a.qa_jsonl).parent / "scenes.jsonl") as f:
        n_ac = {s["scene_id"]: s["n_ac"] for s in map(json.loads, f)}
    resp = {}
    with open(a.responses) as f:
        for r in map(json.loads, f):
            if "content" in r or r["custom_id"] not in resp:      # a success takes priority over a failure record
                resp[r["custom_id"]] = r

    why, by_bucket, ok, bad = Counter(), Counter(), [], []
    prompt = completion = 0
    for cid, r in resp.items():
        q = qa[cid]
        if "content" not in r:
            reasons, t = ["api_error"], None
        else:
            prompt += r["usage"]["prompt"]
            completion += r["usage"]["completion"]
            reasons, t = check(q, r["content"], n_ac[q["scene_id"]], a.allow_unknown)
        why.update(reasons)
        by_bucket[(q["bucket"], not reasons)] += 1
        base = {"qa_id": cid, "scene_id": q["scene_id"], "type": q["type"], "bucket": q["bucket"],
                "future": q["future"], "value": q["value"],
                "question_rule": q["question"], "answer_rule": q["answer"]}
        if reasons:
            bad.append({**base, "reasons": reasons, "teacher": t or r.get("content") or r.get("error")})
        else:
            ok.append({**base, "question": t["question"], "answer": t["answer"],
                       "unknown_numbers": t["unknown_numbers"]})

    for name, rows in (("ok", ok), ("rejected", bad)):
        with open(f"{a.out}_{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len(resp)
    print(f"responses {n:,} · passed {len(ok):,} ({len(ok) / max(n, 1):.0%}) · rejected {len(bad):,}")
    print("rejection reasons:", dict(why.most_common()) or "-")
    for b in sorted({b for b, _ in by_bucket}):
        t, p = by_bucket[(b, True)] + by_bucket[(b, False)], by_bucket[(b, True)]
        if t:
            print(f"  {b:6s} passed {p}/{t}")
    print(f"tokens input {prompt:,} output {completion:,} · {cost(a.model, prompt, completion)}")
    print(f"→ {a.out}_ok.jsonl, {a.out}_rejected.jsonl")


if __name__ == "__main__":
    main()
