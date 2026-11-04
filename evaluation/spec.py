"""Per-type answer specs: how to cut the conclusion, read, render, parse and score the QA `value`.

Every scored question type has a kind. The kind fixes the canonical text the extractor writes
(render, used for few-shot examples), how that text becomes a value of the same shape as the
dataset's `value` (parse), and when a value counts as correct (score).

  kind     canonical text                         value
  enum     a label (chosen by likelihood)          "left"
  ac       AC6                                     6
  pair     AC13, AC18                              [13, 18]  (unordered)
  list     AC29, AC18, AC7  | none                 [29, 18, 7]  (ordered)
  set      AC3, AC4  | none                        [3, 4]  (unordered)
  pairs    AC1-AC4; AC5-AC27  | none               [[1, 4], [5, 27]]  (R4 ordered)
  count    2                                       2
  runways  22L, 22R                                ["22L", "22R"]
  name     ZUBAX                                   "ZUBAX"
  number   17 min 15 s | 15,900 ft | 6.2 NM        1035 | 15900 | 6.2
  fields   altitude 15,400 ft; speed 402 kt; ...   {"alt_ft": 15400, "gs_kt": 402, ...}

Literal statements are read by rules first (rule_enum, rule_count, FIELD_RULES): a label is taken
only when exactly one label's wording is in the conclusion. The extractor LLM handles the rest, and
its output is checked against the conclusion (ground): aircraft it names must be in the text, and a
time must be one the text states.

Free-text types (C-1, C-2, C-3, A1-7, B1-7) have no single value and are not scored here.
E5-1 is an enum on whether the answer says the aircraft does not exist. E5-2 (false premise) reads
the state the answer gives (turning left, straight, climbing, ...); it is correct when that state
is not the one the question assumes (premise, read from the record's question_rule because a
paraphrased question can widen it, e.g. "climbing?" -> "climbing or descending?").
"""
from __future__ import annotations

import re

UNCLEAR = "unclear"

# enum labels -> description shown to the extractor
ENUMS = {
    "A1-1": {"climbing": "it is climbing", "descending": "it is descending", "level": "it is level / holding altitude"},
    "A1-2": {"accelerating": "ground speed is increasing", "decelerating": "ground speed is decreasing",
             "constant": "ground speed is steady"},
    "A1-3": {"straight": "it is not turning", "left": "it is turning left", "right": "it is turning right"},
    "A3-2": {"converging": "the distance is shrinking", "diverging": "the distance is growing",
             "steady": "the distance stays about the same"},
    "A3-5": {"same": "same or parallel direction", "opposite": "opposite directions",
             "crossing": "the tracks cross / intersect"},
    "A4-2": {"yes": "yes", "no": "no"},
    "B1-1": {"none": "it keeps its heading (no turn)", "left": "it will turn left", "right": "it will turn right"},
    "B1-2": {"keep": "it keeps climbing or descending", "level off": "it stops climbing or descending and levels off"},
    "B1-4": {"yes": "it will land within 2 minutes", "no": "it will not land within 2 minutes"},
    "B1-5": {"yes": "it will leave the 60 NM area within 2 minutes", "no": "it will still be inside the area"},
    "B1-6": {"speed up": "it will speed up", "keep": "it will keep its speed", "slow down": "it will slow down"},
    "B3-1": {"closer": "they will be closer", "farther": "they will be farther apart"},
    "S2": {"JFK": "JFK", "LGA": "LGA", "EWR": "EWR"},
    "SIT1": {"final": "established on final approach", "base": "on base leg", "downwind": "on downwind leg",
             "intercepting": "turning to intercept the final approach course",
             "inbound": "heading to the airport, not yet in the approach pattern"},
    "SIT2": {"land": "it will land", "turn toward the runway": "it will turn toward the runway / final approach",
             "turn": "it will turn (not toward a runway)", "level off": "it will level off",
             "continue": "it will continue as it is", "leave the area": "it will leave the 60 NM area"},
    "E5-1": {"absent": "it says the aircraft does not exist in the scene",
             "present": "it gives information about the aircraft"},
    "E5-2": {"left": "it is turning left", "right": "it is turning right", "straight": "it is flying straight",
             "climbing": "it is climbing", "descending": "it is descending", "level": "it is level"},
}
GOLD_LABEL = {"E5-1": "absent"}
NO_RENDER = {"E5-2"}          # the reference value is "false premise", so few-shot examples are hand-written

# Wording that states a label. A rule fires only when exactly one label matches the conclusion.
YES, NO = r"^\s*yes\b", r"^\s*no\b"
TOWARD_RUNWAY = r"\bturn\w*\b[^.;]*\b(?:toward|onto|to join|to intercept)\b"
ENUM_RULES = {
    "A1-1": {"climbing": r"\bclimb", "descending": r"\bdescen", "level": r"\blevel\b|holding (?:its )?altitude"},
    "A1-2": {"accelerating": r"accelerat|speeding up", "decelerating": r"decelerat|slowing",
             "constant": r"constant|steady|maintain"},
    "A1-3": {"straight": r"straight|not turning|no turn", "left": r"turn\w* left|left turn|banking left",
             "right": r"turn\w* right|right turn|banking right"},
    "A3-2": {"converging": r"converg|closing|shrinking", "diverging": r"diverg|growing|moving apart|drifting apart",
             "steady": r"\bsteady|roughly constant|about the same"},
    "A3-5": {"same": r"same direction|parallel|aligned", "opposite": r"opposite", "crossing": r"cross|intersect"},
    "A4-2": {"yes": YES, "no": NO},
    "B1-1": {"none": r"stay close to|keep\w* (?:its |the )?(?:current )?(?:heading|track)|no turn",
             "left": r"turn left|left turn", "right": r"turn right|right turn"},
    "B1-2": {"keep": r"(?:keep|continue)\w* (?:climbing|descending)", "level off": r"level\w* off|stop\w* (?:climbing|descending)"},
    "B1-4": {"yes": YES, "no": NO},
    "B1-5": {"yes": YES, "no": NO},
    "B1-6": {"speed up": r"speed up|accelerat", "keep": r"keep (?:its |the )?speed|maintain", "slow down": r"slow|decelerat"},
    "B3-1": {"closer": r"closer", "farther": r"farther|further apart"},
    "S2": {"JFK": r"\bJFK\b", "LGA": r"\bLGA\b", "EWR": r"\bEWR\b"},
    "SIT1": {"final": r"\bon (?:short )?final\b", "base": r"\bbase\b", "downwind": r"downwind",
             "intercepting": r"intercept|turning to join", "inbound": r"inbound"},
    "SIT2": {"land": r"\bland\b|touch down", "turn toward the runway": TOWARD_RUNWAY,
             "turn": r"\bturn\b(?![^.;]*\b(?:toward|onto|to join|to intercept)\b)", "level off": r"level\w* off",
             "continue": r"\bcontinue|\bkeep|\bmaintain", "leave the area": r"leave the|exit the|cross the 60"},
    "E5-1": {"absent": r"there is no AC\d+|no AC\d+ in|does not exist|not in (?:this|the) scene"},
    "E5-2": {"straight": r"straight|not (?:making (?:any |a )?)?turn", "left": r"turn\w* left|left turn",
             "right": r"turn\w* right|right turn", "climbing": r"\bclimb", "descending": r"\bdescen",
             "level": r"\blevel\b"},
}
# For E5-2, negated states ("not making a right turn", "so it is not climbing") are cut before the
# rules run, so only the state the answer asserts is left.
NEGATED = re.compile(r"\bnot\s+(?:\w+\s+){0,3}?(?:turn\w*|climb\w*|descen\w*|losing altitude|gaining altitude|going \w+)",
                     re.I)
PREMISE = {"left": r"\bleft\b", "right": r"right turn|turn(?:ing)? right|\bright\b(?! now)", "straight": r"straight",
           "climbing": r"climb|\bup\b|ascen|gaining|changing altitude",
           "descending": r"descen|\bdown\b|losing|changing altitude", "level": r"\blevel\b"}

# fields: (key, word shown to the extractor, unit)
FIELDS = {
    "A1-4": [("alt_ft", "altitude", "ft"), ("gs_kt", "speed", "kt"), ("trk_deg", "track", "deg")],
    "A1-5": [("dist_nm", "distance", "nm"), ("dir", "direction", "dir")],
    "A3-1": [("d_nm", "horizontal", "nm"), ("dv_ft", "vertical", "ft_abs")],
    "D4": [("leader", "leader", "ac"), ("gap_s", "gap", "s")],
    "E1-1": [("d_nm", "distance", "nm"), ("t_s", "time", "s")],
    "E2-1": [("clock", "clock", "int"), ("d_nm", "distance", "mi")],
    "SIT3": [("first", "first", "ac"), ("gap_s", "gap", "s"), ("between", "between", "int")],
    "SIT4": [("leader", "leader", "ac"), ("trend", "trend", "trend")],
}
LABELS = {"dir": ["northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west"],
          "trend": ["closing", "opening", "steady"]}
WORD_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def _between(t: str):
    if re.search(r"directly behind|right behind|immediately behind|next in line|no other (?:aircraft|planes?)", t, re.I):
        return 0
    m = re.search(r"\b(\d+|" + "|".join(WORD_NUM) + r")\s+(?:other\s+)?(?:aircraft|planes?|arrivals?|flights?)\b[^.;]{0,40}\bbetween\b",
                  t, re.I)
    return (int(m[1]) if m[1].isdigit() else WORD_NUM[m[1].lower()]) if m else None


# A field rule overrides the LLM when it fires. For RULE_ONLY fields the LLM value is never used:
# the 1.5B extractor fills in a number even when the answer does not state one.
RULE_ONLY = {("SIT3", "between")}
FIELD_RULES = {
    ("SIT3", "between"): _between,
    ("SIT4", "trend"): lambda t: rule_label({"closing": r"clos|decreas|shrink|narrow", "opening": r"open|increas|grow|widen",
                                             "steady": r"steady|constant|remain|stable|unchanged"}, t),
}

NUMBER_UNIT = {"D2": "s", "E1-2": "s", "A4-1": "s", "B1-3": "ft", "B3-2": "nm"}

KIND = {t: "enum" for t in ENUMS}
KIND |= {t: "fields" for t in FIELDS} | {t: "number" for t in NUMBER_UNIT}
KIND |= dict.fromkeys(["A2-1", "A2-2", "A3-3", "B2-1", "B3-5"], "ac")
KIND |= dict.fromkeys(["R1", "R2", "R5"], "pair")
KIND |= dict.fromkeys(["D3", "S3"], "list")
KIND |= dict.fromkeys(["A2-4", "R3", "E5-3"], "set")
KIND |= dict.fromkeys(["A3-6", "B3-4", "R4"], "pairs")
KIND |= dict.fromkeys(["A2-3", "B2-2", "E2-2"], "count")
KIND |= {"S1": "runways", "D7": "name"}
FREE = {"C-1", "C-2", "C-3", "A1-7", "B1-7"}
ORDERED_PAIRS = {"R4"}
S3_LISTED = 6        # S3 answers list the 6 nearest arrivals, then "and N more" (as the reference answers do)

HINT = {
    "ac": "the one aircraft given as the answer, like: AC6",
    "pair": "the two aircraft of the answer pair, like: AC13, AC18",
    "list": "the aircraft of the answer in the order given, like: AC29, AC18, AC7 (or: none)",
    "set": "the aircraft of the answer, like: AC3, AC4 (or: none if the response says there are none)",
    "pairs": "the aircraft pairs of the answer in the order given, like: AC1-AC4; AC5-AC27 (or: none)",
    "count": "the number given as the answer, like: 2 (0 if the response says none)",
    "runways": "the runway names, like: 22L, 22R",
    "name": "the gateway name, like: ZUBAX",
    "s": "the time as written, like: 3 min 33 s",
    "ft": "the altitude as written, like: 15,900 ft",
    "nm": "the distance as written, like: 6.2 NM",
}
UNIT_WORD = {"ft": "ft", "ft_abs": "ft", "kt": "kt", "deg": "deg", "nm": "NM", "mi": "miles",
             "s": "time as written, like 1 min 06 s", "ac": "aircraft", "int": "number", "dir": "compass direction",
             "trend": "closing / opening / steady"}
FIELD_WORD = {("SIT3", "between"): "number of aircraft landing between them, 0 if directly behind, unknown if not stated"}

# Tolerances per unit: (absolute, relative), a value is correct when |error| <= max(absolute, relative * |gold|).
# "round" only absorbs the rounding of a stated value (used to check the extractor on the teacher answers).
# "task" is the scoring tolerance for model answers (provisional).
TOL = {
    "round": {"s": (5, 0.03), "ft": (100, 0), "ft_abs": (100, 0), "kt": (2, 0), "deg": (2, 0), "nm": (0.15, 0),
              "mi": (0.5, 0)},
    "task": {"s": (30, 0.2), "ft": (300, 0), "ft_abs": (300, 0), "kt": (10, 0), "deg": (10, 0), "nm": (1.0, 0),
             "mi": (1.0, 0)},
}

# --- conclusion ------------------------------------------------------------------------------

N_SENTENCES = {"R4": 3, "SIT3": 3, "SIT4": 2}
EXPLAIN = re.compile(r"^(This|These|That|Such|Supported|Based on|Given|Because)\b")
# few-shot examples of these types must state the field that is easy to leave out
SHOT_FILTER = {"SIT3": re.compile(r"between them|directly behind|right behind|immediately behind", re.I)}


def sentences(text: str) -> list[str]:
    """Split on sentence ends; a bare enumerator ("1.", "2.") stays with the sentence after it."""
    out, carry = [], ""
    for p in re.split(r"(?<=[.!?])\s+", text.strip()):
        if re.fullmatch(r"\d{1,2}\.", p):
            carry += p + " "
            continue
        out.append(carry + p)
        carry = ""
    return out


def conclusion(answer: str, type_: str, max_chars: int = 600) -> str:
    """The answer part of a response: its first sentence(s), cut before an explanation sentence.

    Models are prompted to answer first and then explain; the explanation names other aircraft
    and numbers that the extractor should not pick up."""
    keep = []
    for s in sentences(answer)[:N_SENTENCES.get(type_, 1)]:
        if keep and EXPLAIN.match(s):
            break
        keep.append(s)
    return " ".join(keep)[:max_chars]

# --- render (gold value -> canonical text, for few-shot examples) -----------------------------


def dur(s) -> str:
    s = int(round(s))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


def _unit_text(unit, v) -> str:
    return {"s": lambda: dur(v), "ft": lambda: f"{int(round(v / 100)) * 100:,} ft",
            "ft_abs": lambda: f"{int(round(abs(v) / 100)) * 100:,} ft", "kt": lambda: f"{v:.0f} kt",
            "deg": lambda: f"{v % 360:03.0f}", "nm": lambda: f"{v:.1f} NM", "mi": lambda: f"{v:.0f} miles",
            "ac": lambda: f"AC{v}", "int": lambda: str(v), "dir": lambda: v, "trend": lambda: v}[unit]()


def render(type_: str, v) -> str:
    k = KIND[type_]
    if k == "enum":
        return GOLD_LABEL.get(type_, v)
    if k == "ac":
        return f"AC{v}"
    if k in ("pair", "list", "set"):
        return ", ".join(f"AC{a}" for a in v) or "none"
    if k == "pairs":
        return "; ".join(f"AC{a}-AC{b}" for a, b in v) or "none"
    if k == "count":
        return str(v)
    if k == "runways":
        return ", ".join(v)
    if k == "name":
        return v
    if k == "number":
        return _unit_text(NUMBER_UNIT[type_], v)
    return "; ".join(f"{word} {_unit_text(unit, v[key])}" for key, word, unit in FIELDS[type_])


def instructions(type_: str) -> str:
    """The format line of the extractor's system prompt."""
    k = KIND[type_]
    if k == "enum":
        opts = "\n".join(f"- {lab}: {d}" for lab, d in ENUMS[type_].items())
        return f"Reply with exactly one label:\n{opts}\n- {UNCLEAR}: the response gives no clear answer"
    if k == "number":
        return "Reply with " + HINT[NUMBER_UNIT[type_]] + "."
    if k == "fields":
        fmt = "; ".join(f"{word} <{FIELD_WORD.get((type_, key), UNIT_WORD[unit])}>" for key, word, unit in FIELDS[type_])
        return f"Reply in this format: {fmt}"
    return "Reply with " + HINT[k] + "."

# --- rules ------------------------------------------------------------------------------------


def rule_label(rules: dict, text: str):
    hit = [lab for lab, rx in rules.items() if re.search(rx, text, re.I)]
    return hit[0] if len(hit) == 1 else None


def rule_enum(type_: str, concl: str):
    """The label the conclusion states in so many words, or None (then the LLM decides)."""
    if type_ not in ENUM_RULES:
        return None
    if type_ == "E5-2":
        concl = NEGATED.sub(" ", concl)
    return rule_label(ENUM_RULES[type_], concl)


def rule_count(concl: str):
    m = re.match(r"\s*(\d+)\s*:", concl)
    if m:
        return int(m[1])
    return 0 if re.match(r"\s*(none|no)\b", concl, re.I) else None


def rule_list(concl: str):
    """Aircraft lists in the fixed answer forms: "No, ..." / "None." -> [], "3: AC2, AC5, AC9" and
    "AC9 (left, 27°); AC11 (right, 29°)" -> the aircraft in order. Otherwise None."""
    if re.match(r"\s*(no|none)\b", concl, re.I):
        return []
    if re.match(r"\s*\d+\s*:", concl) or re.fullmatch(r"(?:\s*AC\d+\s*\([^)]*\)\s*[;,.]?)+", concl):
        return [int(a) for a in AC_RE.findall(concl)]
    return None


def premise(question: str) -> set[str]:
    return {s for s, rx in PREMISE.items() if re.search(rx, question, re.I)}

# --- parse (extractor text -> value) ----------------------------------------------------------

AC_RE = re.compile(r"\bAC\s*(\d+)\b", re.I)
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
NONE_RE = re.compile(r"^\s*(none|no|zero|nothing)\b", re.I)
DUR_RE = re.compile(r"(\d+)\s*(?:min|minutes?)\b(?:\s*(?:and\s*)?(\d+)\s*(?:s|secs?|seconds?)\b)?"
                    r"|(\d+(?:\.\d+)?)\s*(?:s|secs?|seconds?)\b", re.I)


def durations(t: str) -> list[float]:
    """Every time stated in the text, in seconds ("1 min 06 s", "3 minutes and 33 seconds", "45 s")."""
    return [int(m[1]) * 60 + int(m[2] or 0) if m[1] else float(m[3]) for m in DUR_RE.finditer(t)]


def parse_duration(t: str):
    d = durations(t)
    if d:
        return d[0]
    return 0 if re.search(r"\bnow\b", t, re.I) else None


def parse_number(t: str):
    m = NUM_RE.search(t)
    return float(m[0].replace(",", "")) if m else None


def parse_unit(unit: str, t: str):
    if unit == "s":
        return parse_duration(t)
    if unit == "ac":
        m = AC_RE.search(t)
        return int(m[1]) if m else None
    if unit in LABELS:
        low = t.lower()
        return next((lab for lab in LABELS[unit] if lab in low), None)   # longer labels listed first
    v = parse_number(t)
    if v is not None and unit == "int":
        return int(v)
    return v


def parse(type_: str, text: str):
    k, t = KIND[type_], text.strip()
    if k in ("enum", "name"):
        return t.split()[0].upper() if k == "name" and t else t
    acs = [int(a) for a in AC_RE.findall(t)]
    if k == "ac":
        return acs[0] if acs else None
    if k == "pair":
        return acs[:2] if len(acs) >= 2 else None
    if k in ("list", "set"):
        return [] if NONE_RE.match(t) and not acs else acs
    if k == "pairs":
        if NONE_RE.match(t) and not acs:
            return []
        return [acs[i:i + 2] for i in range(0, len(acs) - 1, 2)]
    if k == "count":
        if NONE_RE.match(t):
            return 0
        v = parse_number(t)
        return int(v) if v is not None else None
    if k == "runways":
        return sorted({r.lstrip("0") for r in re.findall(r"\b(\d{1,2}[LRC]?)\b", t)})
    if k == "number":
        return parse_unit(NUMBER_UNIT[type_], t)
    out = {}
    parts = [p.strip() for p in t.split(";")]
    for key, word, unit in FIELDS[type_]:
        part = next((p for p in parts if p.lower().startswith(word)), "")
        out[key] = parse_unit(unit, part[len(word):]) if part else None
    return out


def ground(type_: str, v, concl: str):
    """Check the LLM's value against the conclusion: aircraft it names must be in the text, and a
    time it gives must be one the text states (if the text states exactly one, that one is taken).
    Field rules then override the fields they can read."""
    k = KIND[type_]
    have = {int(a) for a in AC_RE.findall(concl)}

    def snap(s):
        d = set(durations(concl))
        if s is not None and any(abs(s - x) < 0.5 for x in d):
            return s
        return d.pop() if len(d) == 1 else s

    if v is None:
        return v
    if k == "ac":
        return v if v in have else None
    if k == "pair":
        return v if all(a in have for a in v) else None
    if k in ("list", "set"):
        return [a for a in v if a in have]
    if k == "pairs":
        return [p for p in v if all(a in have for a in p)]
    if k == "number" and NUMBER_UNIT[type_] == "s":
        return snap(v)
    if k == "fields":
        v = dict(v)
        for key, _, unit in FIELDS[type_]:
            if unit == "ac" and v.get(key) not in have:
                v[key] = None
            elif unit == "s":
                v[key] = snap(v.get(key))
            if (type_, key) in FIELD_RULES:
                r = FIELD_RULES[(type_, key)](concl)
                v[key] = r if r is not None or (type_, key) in RULE_ONLY else v.get(key)
    return v

# --- score ------------------------------------------------------------------------------------


def close(unit: str, p, g, tol: tuple) -> bool:
    if p is None:
        return False
    if unit == "ft_abs":
        p, g = abs(p), abs(g)
    d = abs((p - g + 180) % 360 - 180) if unit == "deg" else abs(p - g)
    return d <= max(tol[0], tol[1] * abs(g))


def score(type_: str, pred, gold, profile: str = "task", question: str = "") -> tuple[float, dict]:
    """-> (score in [0, 1], per-field correctness for fields kinds)."""
    k = KIND[type_]
    if type_ == "E5-2":
        return float(pred in ENUMS["E5-2"] and pred not in premise(question)), {}
    if k == "enum":
        return float(pred == GOLD_LABEL.get(type_, gold)), {}
    if pred is None:
        return 0.0, {key: False for key, _, _ in FIELDS.get(type_, [])}
    if type_ == "S3":
        return float(len(pred) >= min(len(gold), S3_LISTED) and pred == gold[:len(pred)]), {}
    if k in ("ac", "count", "list"):
        return float(pred == gold), {}
    if k == "name":
        return float(str(pred).upper() == str(gold).upper()), {}
    if k in ("pair", "set"):
        return float(sorted(pred) == sorted(gold)), {}
    if k == "pairs":
        p, g = [frozenset(x) for x in pred], [frozenset(x) for x in gold]
        return float(p == g if type_ in ORDERED_PAIRS else set(p) == set(g) and len(p) == len(g)), {}
    if k == "runways":
        return float(sorted(pred) == sorted(r.lstrip("0") for r in gold)), {}
    tol = TOL[profile]
    if k == "number":
        unit = NUMBER_UNIT[type_]
        return float(close(unit, pred, gold, tol[unit])), {}
    ok = {}
    for key, _, unit in FIELDS[type_]:
        p, g = pred.get(key), gold[key]
        ok[key] = p == g if unit in ("ac", "int", "dir", "trend") else close(unit, p, g, tol[unit])
    return sum(ok.values()) / len(ok), ok
