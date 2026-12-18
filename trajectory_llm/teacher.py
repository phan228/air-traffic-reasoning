"""rule-based QA → teacher LLM requests. Answers stay fixed; the teacher only rewrites questions and explains from observed evidence.

The teacher is not given trajectory coordinates. Asking it to compute trends from number tables is error-prone
and costs over 10x more tokens. It is given the evidence computed by the rule-based stage instead.
Only evidence.obs may be used as evidence; evidence.fut is for checking the answer (README §11).

    python teacher.py data/examples/teacher_examples.jsonl --show 2
    python teacher.py data/datasets/aug_train/qa.jsonl --sample 200 --out teacher/pilot_requests.jsonl
    python teacher.py data/datasets/aug_train/qa.jsonl --sample 20000 --out teacher/requests_20k.jsonl

With the same --seed, --sample 200 equals the first 200 of --sample 20000. If the full run appends to the
pilot response file, the 200 already received are not sent again (teacher_run.py).
Requests are sent by teacher_run.py; responses are checked by teacher_check.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geo import APT_XY, RWY_ENDS
from qa import APT

MODEL = "gpt-4.1-mini"


def airspace_text() -> str:
    """Coordinate system, airport positions, runway thresholds and landing directions (true north). Same frame as
    evidence xy_nm, so the teacher can describe geometry such as 'parallel to the 13L final approach path' or downwind."""
    apts = ", ".join(f"{APT[k]} ({v[0]:.1f}, {v[1]:.1f})" for k, v in APT_XY.items())
    rwys = "; ".join(
        f"{APT[apt]}: " + ", ".join(f"{r.rwy} ({r.x:.1f}, {r.y:.1f}) {r.hdg:03.0f}°"
                                    for r in g.sort_values("rwy").itertuples())
        for apt, g in RWY_ENDS.groupby("airport", sort=False))
    return (f"Coordinates: x east and y north, in NM from the centroid of the three airports. "
            f"Airports: {apts}.\nRunway thresholds (x, y) and landing course in degrees true: {rwys}.")


SYSTEM_PROMPT = f"""You turn rule-based air traffic question-answer pairs into natural training examples for a smaller model. The scene is the New York terminal area (JFK, LGA, EWR). Aircraft are named AC1, AC2, and so on.

Each input is a JSON object:
- question, answer: the rule-based pair. The answer is correct.
- value: the structured ground truth. Copy it unchanged.
- future: true if the question is about the next 2 minutes.
- kinematic: for future questions, true if continuing the current track, speed and vertical rate already gives this outcome; false if it does not.
- evidence.obs: facts measured from the last 2 minutes of tracks. These are the only facts you may use as reasons.
- evidence.fut: what actually happened afterwards. Use it only to understand the answer. Never use it as a reason, and do not add future details that the question does not ask for.

Write:
1. "question": the same question with different wording. Change only the wording:
   - keep the same aircraft, the same time frame and the same kind of answer (a category, a number, an aircraft, a list or a description);
   - do not add aircraft, numbers, time limits, options or anything that hints at the answer;
   - do not narrow or widen what is asked (an open question such as "What's going on?" stays open);
   - keep a similar tone: a short casual question stays short and casual.
2. "answer": first state the answer, consistent with value and with the given answer. Then explain why in 1 to 3 sentences, using numbers from evidence.obs exactly as given (ft, kt, fpm, NM, degrees). Do not compute new numbers such as differences, ratios or unit conversions. For a future question, explain which observations make the outcome plausible, and do not add future times or values beyond those in the given answer. If kinematic is false and the observations give no clear cue, say that the cue is weak; do not invent one. Every reason must point to a specific observation; leave out general statements such as "consistent with the observed data". Do not repeat facts that the given answer already states; add only further observations that support it, and if there is nothing to add, keep the given answer as it is.
3. "value": copied unchanged.

Rules: use correct aviation terms. Do not invent clearances, pilot intentions, wind, weather or procedures that the evidence does not support. Do not mention "evidence", "data" or "JSON" in the text.

{airspace_text()}

Return only JSON: {{"question": "...", "answer": "...", "value": ...}}"""


def strip_empty(o):
    """Drops nulls and empty lists to save tokens."""
    if isinstance(o, dict):
        return {k: strip_empty(v) for k, v in o.items() if v not in (None, [], {})}
    if isinstance(o, list):
        return [strip_empty(v) for v in o]
    return o


def payload(q: dict) -> dict:
    p = {"question": q["question"], "answer": q["answer"], "value": q["value"], "future": q["future"]}
    if q["future"] and q.get("cv_match") is not None:
        p["kinematic"] = q["cv_match"]
    p["evidence"] = strip_empty(q["evidence"])
    return p


def request_body(q: dict, model: str = MODEL) -> dict:
    return {"model": model, "temperature": 0.7, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": json.dumps(payload(q), ensure_ascii=False)}]}


def batch_line(q: dict, model: str = MODEL) -> dict:
    """One Batch API line. custom_id reattaches the result to the original QA."""
    return {"custom_id": q.get("qa_id") or f"{q['scene_id']}_{q['type']}", "method": "POST",
            "url": "/v1/chat/completions", "body": request_body(q, model)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qa_jsonl")
    ap.add_argument("--show", type=int, help="print this many requests from the start, for people to read")
    ap.add_argument("--out", help="Batch API input jsonl")
    ap.add_argument("--n", type=int, help="only this many from the start")
    ap.add_argument("--sample", type=int, help="this many at random (keeps the train group ratios)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    with open(a.qa_jsonl) as f:
        qas = [json.loads(l) for l in f]
    qas = [q for q in qas if "evidence" in q][: a.n]
    if a.sample:
        idx = np.random.default_rng(a.seed).permutation(len(qas))[: a.sample]
        qas = [qas[i] for i in idx]

    if a.show:
        print(f"===== system ({len(SYSTEM_PROMPT):,} chars) =====\n{SYSTEM_PROMPT}\n")
        for q in qas[: a.show]:
            u = json.dumps(payload(q), ensure_ascii=False, indent=1)
            print(f"===== user: {q['type']} ({len(u):,} chars) =====\n{u}\n")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            for q in qas:
                f.write(json.dumps(batch_line(q, a.model), ensure_ascii=False) + "\n")
        print(f"{len(qas):,} requests → {a.out}")


if __name__ == "__main__":
    main()
