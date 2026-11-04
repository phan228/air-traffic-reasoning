"""Score generated answers against rule-derived values, with parser coverage checks.

This is a conservative automatic metric: an example is scored only when the
same extractor recovers its structured value from the reference answer.
Open-ended questions without a structured value are reported separately.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


AIRCRAFT = re.compile(r"\bAC\s*(\d+)\b", re.I)
NUMBER = r"\d[\d,]*(?:\.\d+)?"


def head(text):
    text = text.strip().replace("\ufffd", "")
    text = re.split(r"\b(?:This is supported|This is because|This follows|The observations show|The data show)\b", text, maxsplit=1, flags=re.I)[0]
    return text[:600]


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", head(text), maxsplit=1)[0]


def ac_ids(text):
    return [int(x) for x in AIRCRAFT.findall(text)]


def quantity(text, unit):
    match = re.search(rf"({NUMBER})\s*(?:{unit})(?=\W|$)", text, flags=re.I)
    return float(match.group(1).replace(",", "")) if match else None


def time_seconds(text):
    text = text.lower()
    match = re.search(r"(\d+)\s*(?:min(?:ute)?s?)\s*(?:and\s*)?(\d+)\s*(?:s(?:ec(?:ond)?)?s?)\b", text)
    if match:
        return int(match.group(1)) * 60 + int(match.group(2))
    match = re.search(r"(\d+)\s*(?:min(?:ute)?s?)\b", text)
    if match:
        return int(match.group(1)) * 60
    match = re.search(r"(\d+)\s*(?:s(?:ec(?:ond)?)?s?)\b", text)
    return int(match.group(1)) if match else None


def yes_no(text):
    text = first_sentence(text).lower().strip()
    if re.match(r"^(?:no\b|none\b|not\b|there (?:is|are) no\b)", text):
        return "no"
    if re.match(r"^(?:yes\b|there (?:is|are)\b)", text):
        return "yes"
    return None


def classify(t, text):
    s = first_sentence(text).lower()
    if t == "A1-1":
        if re.search(r"descend|losing altitude", s): return "descending"
        if re.search(r"climb|gaining altitude", s): return "climbing"
        if re.search(r"level|maintain(?:ing)? (?:its |the )?altitude|constant altitude", s): return "level"
    elif t == "A1-2":
        if re.search(r"decelerat|slow(?:ing)? down|decreas(?:ing|e).*speed", s): return "decelerating"
        if re.search(r"accelerat|speed(?:ing)? up|increas(?:ing|e).*speed", s): return "accelerating"
        if re.search(r"constant|stead|maintain(?:ing)?.*speed|holding.*speed", s): return "constant"
    elif t == "A1-3":
        if re.search(r"straight|no turn|maintain(?:ing)?.*(?:heading|track)", s): return "straight"
        if re.search(r"turn(?:ing)? left|left turn", s): return "left"
        if re.search(r"turn(?:ing)? right|right turn", s): return "right"
    elif t == "A3-2":
        if re.search(r"closer|closing|converg", s): return "converging"
        if re.search(r"farther|further apart|diverg|moving apart", s): return "diverging"
        if re.search(r"steady|constant|neither|same|unchanged", s): return "steady"
    elif t == "A3-5":
        if "cross" in s: return "crossing"
        if "opposit" in s or "toward each other" in s: return "opposite"
        if re.search(r"same|similar|parallel", s): return "same"
    elif t in {"A4-2", "B1-4", "B1-5"}:
        return yes_no(text)
    elif t == "B1-1":
        if re.search(r"turn(?:ing)? left|left turn", s): return "left"
        if re.search(r"turn(?:ing)? right|right turn", s): return "right"
        if re.search(r"^(?:no\b)|straight|same (?:heading|track)|hold(?:ing)? (?:its |the )?(?:heading|track)|stay close", s): return "none"
    elif t == "B1-2":
        if re.search(r"level off|stop climb|reach.*(?:altitude|ft) and (?:level|hold)", s): return "level off"
        if re.search(r"keep climb|continue climb|still climb|will climb|keep descend|continue descend|still descend|will descend", s): return "keep"
    elif t == "B1-6":
        if re.search(r"slow down|decelerat|decreas.*speed", s): return "slow down"
        if re.search(r"speed up|accelerat|increas.*speed", s): return "speed up"
        if re.search(r"keep|maintain|steady|constant|same speed", s): return "keep"
    elif t == "B3-1":
        if re.search(r"closer|closing|converg", s): return "closer"
        if re.search(r"farther|further apart|diverg|separat", s): return "farther"
    elif t == "SIT1":
        if "intercept" in s or "join the final" in s: return "intercepting"
        if "downwind" in s: return "downwind"
        if "base" in s: return "base"
        if "final" in s: return "final"
        if "inbound" in s: return "inbound"
    elif t == "SIT2":
        if re.search(r"turn.*(?:runway|final|approach)", s): return "turn toward the runway"
        if re.search(r"land|touch down", s): return "land"
        if re.search(r"level off", s): return "level off"
        if re.search(r"leave the (?:\d+\s*nm\s*)?area|exit the area|depart the area", s): return "leave the area"
        if re.search(r"turn", s): return "turn"
        if re.search(r"continue|keep|hold|maintain", s): return "continue"
    elif t == "SIT4":
        s = head(text).lower()
        if re.search(r"not catching up|not closing|isn't catching up", s): return "opening"
        if re.search(r"closing|closer|catching up|decreas", s): return "closing"
        if re.search(r"opening|widening|farther|increas", s): return "opening"
        if re.search(r"steady|constant|unchanged|same", s): return "steady"
    return None


CLASS_TYPES = {"A1-1", "A1-2", "A1-3", "A3-2", "A3-5", "A4-2",
               "B1-1", "B1-2", "B1-4", "B1-5", "B1-6", "B3-1",
               "SIT1", "SIT2"}
SINGLE_AC = {"A2-1", "A2-2", "A3-3", "B2-1", "B3-5"}
COUNT_TYPES = {"A2-3", "B2-2", "E2-2"}
TIME_TYPES = {"A4-1", "D2", "E1-2"}
DISTANCE_TYPES = {"B3-2"}
PAIR_TYPES = {"R1", "R2", "R5"}
LIST_TYPES = {"A2-4", "D3", "E5-3", "S3"}
RISK_PAIR_TYPES = {"A3-6", "B3-4"}


def extract(t, text, value, question):
    s = first_sentence(text)
    hs = head(text)
    ids = ac_ids(s)
    if t in CLASS_TYPES:
        return classify(t, text)
    if t in SINGLE_AC:
        return ids[0] if ids else None
    if t in COUNT_TYPES:
        if yes_no(text) == "no" or re.match(r"none\b", s, re.I): return 0
        m = re.match(r"\s*(\d+)\b", s)
        if m: return int(m.group(1))
        m = re.match(r"\s*(one|two|three|four|five|six|seven|eight|nine|ten)\b", s, re.I)
        if m: return ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten").index(m.group(1).lower()) + 1
        if re.search(r"\b(?:the only|is the only)\b", s, re.I): return 1
        m = re.search(r"\b(\d+)\s+(?:aircraft|planes?)\b", s, re.I)
        return int(m.group(1)) if m else None
    if t in TIME_TYPES:
        return time_seconds(s)
    if t == "B1-3":
        return quantity(s, r"ft|feet")
    if t in DISTANCE_TYPES:
        return quantity(s, r"NM|nautical miles?")
    if t == "A1-5":
        dist = quantity(s, r"NM|nautical miles?")
        dirs = re.findall(r"\b(?:north|south|east|west|northeast|northwest|southeast|southwest)\b", s, re.I)
        return (dist, dirs[0].lower()) if dist is not None and dirs else None
    if t == "A1-4":
        alt = quantity(s, r"ft|feet")
        speed = quantity(s, r"kt|knots?")
        track = quantity(s, r"°|degrees?")
        return (alt, speed, track) if None not in (alt, speed, track) else None
    if t == "A3-1":
        dist = quantity(s, r"NM|nautical miles?")
        if re.search(r"same altitude|about the same altitude|level with", s, re.I):
            vertical = 0.0
        else:
            vertical = quantity(s, r"ft|feet")
            if vertical is not None and re.search(r"\bbelow\b", s, re.I):
                vertical = -vertical
        return (dist, vertical) if None not in (dist, vertical) else None
    if t in PAIR_TYPES:
        return tuple(sorted(ids[:2])) if len(ids) >= 2 else None
    if t in LIST_TYPES:
        # Restrict to the reference's explicit list length; some source answers say "and N more".
        if isinstance(value, list) and not value:
            return [] if yes_no(text) == "no" or re.match(r"none\b", s, re.I) else None
        return ids[:len(value)] if ids else None
    if t in RISK_PAIR_TYPES:
        if isinstance(value, list) and not value:
            return [] if yes_no(text) == "no" else None
        return tuple(sorted(ids[:2])) if len(ids) >= 2 else None
    if t == "R3":
        if not value:
            return [] if yes_no(text) == "no" else None
        asked = ac_ids(question)
        others = [x for x in ids if x not in asked[:1]]
        return others[:len(value)] if others else None
    if t == "R4":
        pairs = re.findall(r"\bAC\s*(\d+)\s+and\s+AC\s*(\d+)\b", hs, re.I)
        return [tuple(sorted(map(int, p))) for p in pairs[:len(value)]] if pairs else None
    if t == "S1":
        m = re.search(r"(?:landing on|using|runways?\s+(?:are\s+)?(?:being used\s+)?|assigned to)\s+(?:runway\s+)?([\dLRC\s,and]+)", s, re.I)
        if not m: return None
        return sorted(set(re.findall(r"\b(?:0?[1-9]|[12]\d|3[0-6])[LRC]?\b", m.group(1), re.I))) or None
    if t == "S2":
        m = re.search(r"\b(?:JFK|LGA|EWR)\b", s)
        return m.group(0) if m else None
    if t == "D7":
        m = re.search(r"\b(?:ZUBAX|TALLI|SOITE|DOGRS|SORRY|KW57A|BEDYA)\b", s, re.I)
        return m.group(0).upper() if m else None
    if t == "E5-1":
        return "absent" if re.search(r"\bno\b.*\bAC\d+|\bAC\d+\b.*\b(?:not|doesn't|isn't)\b.*\b(?:scene|present)", s, re.I) else None
    if t == "E5-2":
        return None  # Negated premises vary too much for a reliable keyword scorer.
    if t == "D4":
        gap = time_seconds(s)
        return (ids[0], gap) if ids and gap is not None else None
    if t == "E1-1":
        dist, when = quantity(s, r"NM|nautical miles?"), time_seconds(s)
        return (dist, when) if None not in (dist, when) else None
    if t == "E2-1":
        clock = re.search(r"\b(1[0-2]|[1-9])\s*o['’]?clock\b", s, re.I)
        dist = quantity(s, r"NM|miles?")
        return (int(clock.group(1)), dist) if clock and dist is not None else None
    if t == "SIT3":
        ahead = re.search(r"\bAC\s*(\d+)\b\s+(?:is\s+)?(?:ahead|leading|first)", s, re.I)
        first = int(ahead.group(1)) if ahead else (ids[0] if ids else None)
        gap = time_seconds(s)
        return (first, gap) if first is not None and gap is not None else None
    if t == "SIT4":
        trend = classify(t, text)
        return (ids[1], trend) if len(ids) >= 2 and trend else None
    return None


def expected(t, value):
    if t == "E5-1": return "absent"
    if t == "E5-2": return "false premise"
    if t == "A1-4": return (value["alt_ft"], value["gs_kt"], value["trk_deg"])
    if t == "A1-5": return (value["dist_nm"], value["dir"])
    if t == "A3-1": return (value["d_nm"], value["dv_ft"])
    if t in RISK_PAIR_TYPES:
        return [] if not value else tuple(sorted(value[0]))
    if t in PAIR_TYPES: return tuple(sorted(value))
    if t == "R4": return [tuple(sorted(p)) for p in value]
    if t == "D4": return (value["leader"], value["gap_s"])
    if t == "E1-1": return (value["d_nm"], value["t_s"])
    if t == "E2-1": return (value["clock"], value["d_nm"])
    if t == "SIT3": return (value["first"], value["gap_s"])
    if t == "SIT4": return (value["leader"], value["trend"])
    if t == "S1": return sorted(value)
    return value


def equal(t, got, want):
    if got is None: return False
    if t == "A1-4":
        return all(abs(a - b) <= tol for a, b, tol in zip(got, want, (100, 10, 10)))
    if t == "A1-5": return abs(got[0] - want[0]) <= 0.5 and got[1] == want[1]
    if t == "A3-1": return abs(got[0] - want[0]) <= 0.5 and abs(got[1] - want[1]) <= 100
    if t == "B3-2": return abs(got - want) <= 0.5
    if t == "E1-1": return abs(got[0] - want[0]) <= 0.5 and abs(got[1] - want[1]) <= 15
    if t == "E2-1": return got[0] == want[0] and abs(got[1] - want[1]) <= 1.0
    if t == "B1-3": return abs(got - want) <= 150
    if t == "A4-1": return abs(got - want) <= 3
    if t == "D4": return got[0] == want[0] and abs(got[1] - want[1]) <= 15
    if t == "SIT3": return got[0] == want[0] and abs(got[1] - want[1]) <= 15
    if t in TIME_TYPES: return abs(got - want) <= 15
    if t == "S1": return sorted(got) == sorted(want)
    if t in {"A2-4", "E5-3"}: return sorted(got) == sorted(want)
    return got == want


def token_f1(prediction, reference):
    def tokens(s): return re.findall(r"[a-z0-9]+", s.lower())
    a, b = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((a & b).values())
    precision = overlap / sum(a.values()) if a else 0
    recall = overlap / sum(b.values()) if b else 0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def summarize(rows, key):
    groups = defaultdict(list)
    for row in rows: groups[row[key]].append(row)
    output = []
    for name, group in sorted(groups.items(), key=lambda item: str(item[0])):
        scored = [r for r in group if r["scored"]]
        output.append({"group": name, "total": len(group), "scored": len(scored),
                       "coverage": len(scored) / len(group),
                       "correct": sum(r["correct"] for r in scored),
                       "accuracy": sum(r["correct"] for r in scored) / len(scored) if scored else None,
                       "mean_token_f1": sum(r["token_f1"] for r in group) / len(group)})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True,
                        help="Folder with raw_val.jsonl and raw_test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Debug on in-progress prediction files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for path in sorted(args.predictions.glob("predictions-gpu*.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            key = (row["split"], row["id"])
            if key in predictions: raise ValueError(f"Duplicate prediction: {key}")
            predictions[key] = row
    rows = []
    for split in ("val", "test"):
        for line in (args.source / f"raw_{split}.jsonl").open(encoding="utf-8"):
            truth = json.loads(line)
            key = (split, truth["id"])
            if key not in predictions:
                if args.allow_partial: continue
                raise ValueError(f"Missing prediction: {key}")
            p = predictions[key]
            ref = truth["completion"][0]["content"]
            question = truth["question_rule"]
            t, value = truth["type"], truth["value"]
            want = expected(t, value)
            extracted_ref = extract(t, ref, value, question)
            scored = equal(t, extracted_ref, want)
            extracted_pred = extract(t, p["prediction"], value, question)
            correct = equal(t, extracted_pred, want) if scored else None
            user_text = truth["prompt"][-1]["content"]
            scene_text, separator, asked_text = user_text.rpartition("\n\nQuestion:")
            if not separator: raise ValueError(f"Question boundary missing: {truth['id']}")
            allowed_ac = set(ac_ids(scene_text)) | set(ac_ids(asked_text))
            unknown_ac = sorted(set(ac_ids(p["prediction"])) - allowed_ac)
            rows.append({
                "split": split, "id": truth["id"], "scene_id": truth["scene_id"],
                "type": t, "bucket": truth["bucket"], "future": truth["future"],
                "scored": scored, "correct": correct, "value": value,
                "extracted_reference": extracted_ref, "extracted_prediction": extracted_pred,
                "reference": ref, "prediction": p["prediction"],
                "token_f1": token_f1(p["prediction"], ref),
                "prompt_tokens": p["prompt_tokens"], "generated_tokens": p["generated_tokens"],
                "eos": p["eos"],
                "unknown_aircraft_ids": unknown_ac,
            })
    expected_n = {"val": 1631, "test": 1613}
    for split, count in expected_n.items():
        if not args.allow_partial and sum(row["split"] == split for row in rows) != count:
            raise ValueError(f"Unexpected {split} count")
    with (args.output / "scored_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "errors.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["split", "id", "type", "bucket", "future", "value",
                  "extracted_prediction", "reference", "prediction"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["scored"] and not row["correct"]:
                writer.writerow({key: json.dumps(row[key], ensure_ascii=False)
                                 if key in {"value", "extracted_prediction"} else row[key]
                                 for key in fields})
    metrics = {key: summarize(rows, key) for key in ("split", "bucket", "type", "future")}
    metrics["split_bucket"] = summarize([dict(r, split_bucket=f"{r['split']} / {r['bucket']}") for r in rows], "split_bucket")
    metrics["split_future"] = summarize([dict(r, split_future=f"{r['split']} / {'future' if r['future'] else 'current'}") for r in rows], "split_future")
    metrics["split_type"] = summarize([dict(r, split_type=f"{r['split']} / {r['type']}") for r in rows], "split_type")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics["split"], indent=2))


if __name__ == "__main__":
    main()
