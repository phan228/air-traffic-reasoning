"""Score free-text answers: read each answer's value (rules, then a small open LLM) and compare it.

  D=aug_teacher_20k/internal_split_raw16k
  python -m evaluation.extract --test $D/summary_test.jsonl --train $D/summary_train.jsonl \
      --pred preds/<model>.jsonl --out runs/<model>
  python -m evaluation.extract --test $D/summary_test.jsonl --train $D/summary_train.jsonl \
      --pred teacher --out runs/teacher_check --tol round

--test and --train are the split files of export_internal_split.py (raw_* or summary_*: only the
question, the GPT answer and the value are used, which are the same in both).
--pred is a JSONL of {"id", "answer"} written by any model ("qa_id" also works); only the answer
text is used, so the input format of the model does not matter. "teacher" scores the GPT answers of
the test file: their value is known, so with --tol round every miss is an extraction error or an
answer that does not state its value. That run measures the extractor.

Only the conclusion of the answer is read (spec.conclusion), never the reference value. Literal
statements are read by rules (spec.rule_enum, rule_count, rule_list); the rest goes to the LLM with a
fixed output format per type and a few examples from the train file. The examples are chosen
deterministically (sorted by a hash of the QA id), so the same train file gives the same examples
on every machine; summary.json lists their ids. Enum types are chosen by log-likelihood over their
labels, so the output is always one of them; the other types are generated greedily, parsed by
spec.parse (units are converted in Python) and checked against the conclusion by spec.ground. Each
item records whether a rule or the LLM read it ("via").

Outputs: <out>.jsonl (one line per question) and <out>.summary.json (scores by type, kind,
bucket and observed/future).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections.abc import Mapping
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import spec  # noqa: E402

SYSTEM = ("You read a response to a question about air traffic and copy its final answer in a fixed format. "
          "Use only what the response states; do not compute, correct or guess. Reply with the value only.")
N_SHOTS = 3

# Hand-written examples. E5-1 references always reject the question, so it gets a negative; E5-2
# reads the asserted state, which the reference value ("false premise") does not give.
FIXED_SHOTS = {
    "E5-1": [("What is the speed of AC8?", "AC8 is flying at 250 kt.", "present")],
    "E5-2": [("Is AC2 currently making a right turn?", "AC2 is not making a right turn; it is flying straight on track 028°.",
              "straight"),
             ("Is AC7 going down or up right now?", "AC7 is in level flight at 5,000 ft.", "level"),
             ("Is AC3 climbing?", "AC3 is not climbing; it is descending at about 900 fpm through 7,200 ft.", "descending"),
             ("Is AC5 making a left turn?", "Yes, AC5 is turning left through track 140°.", "left")],
}


def token_ids(encoded) -> list[int]:
    """Accept both the older list and newer tokenizers.Encoding return types."""
    if hasattr(encoded, "ids"):
        return list(encoded.ids)
    if isinstance(encoded, Mapping):
        return token_ids(encoded["input_ids"])
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        return list(encoded[0])
    return list(encoded)


def load_rows(path) -> list[dict]:
    """Split-file rows (prompt-completion format) as flat records."""
    out = []
    for r in map(json.loads, open(path)):
        user = r["prompt"][-1]["content"]
        out.append({"qa_id": r["id"], "type": r["type"], "bucket": r["bucket"], "future": r["future"] in (True, "True"),
                    "question": user.rsplit("Question: ", 1)[-1].strip(), "question_rule": r.get("question_rule"),
                    "value": r["value"], "answer": r["completion"][-1]["content"]})
    return out


def read_by_rule(type_: str, concl: str):
    kind = spec.KIND[type_]
    if kind == "enum":
        return spec.rule_enum(type_, concl)
    if kind == "count":
        return spec.rule_count(concl)
    if kind in ("list", "set"):
        return spec.rule_list(concl)
    return None


def user_text(question: str, answer: str, type_: str) -> str:
    return f"Question: {question}\nResponse: {spec.conclusion(answer, type_)}"


def grounded(r: dict) -> bool:
    """The example's answer states its value: every number of the target is in the conclusion,
    so the examples never show a value that has to be inferred."""
    t, concl = r["type"], spec.conclusion(r["answer"], r["type"])
    if t in spec.SHOT_FILTER:
        return bool(spec.SHOT_FILTER[t].search(concl))
    if spec.KIND[t] == "enum":
        return True
    have = {float(x.replace(",", "")) for x in spec.NUM_RE.findall(concl)}
    return all(float(x.replace(",", "")) in have for x in spec.NUM_RE.findall(spec.render(t, r["value"])))


def pick_shots(pool: list[dict], n: int = N_SHOTS) -> list[dict]:
    """Up to n train examples with different canonical values (so enums see several labels), in
    hash order of the QA id, from the examples whose answer states the value first."""
    order = sorted(pool, key=lambda r: hashlib.sha1(r["qa_id"].encode()).hexdigest())
    seen, out = set(), []
    for r in [r for r in order if grounded(r)] + order:
        target = spec.render(r["type"], r["value"])
        if target not in seen:
            seen.add(target)
            out.append({"id": r["qa_id"], "shot": (r["question"], r["answer"], target)})
        if len(out) == n:
            break
    return out


class Extractor:
    def __init__(self, name: str, device: str):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.gen = GenerationConfig(do_sample=False, max_new_tokens=48, eos_token_id=[self.end, self.tok.eos_token_id],
                                    pad_token_id=self.tok.eos_token_id)

    def prompt(self, type_: str, shots, question: str, answer: str) -> list[int]:
        msgs = [{"role": "system", "content": f"{SYSTEM}\n{spec.instructions(type_)}"}]
        for q, a, target in shots:
            msgs += [{"role": "user", "content": user_text(q, a, type_)}, {"role": "assistant", "content": target}]
        msgs.append({"role": "user", "content": user_text(question, answer, type_)})
        return token_ids(self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True))

    @torch.no_grad()
    def choose(self, ids: list[int], labels: list[str]) -> tuple[str, dict]:
        """Label with the highest log-likelihood (label tokens + end of turn), prompt encoded once."""
        out = self.model(torch.tensor([ids], device=self.device), use_cache=True)
        first = out.logits[0, -1].float().log_softmax(-1)
        lp = {}
        for lab in labels:
            cont = token_ids(self.tok(lab, add_special_tokens=False)["input_ids"]) + [self.end]
            s = first[cont[0]].item()
            o = self.model(torch.tensor([cont[:-1]], device=self.device),
                           past_key_values=copy.deepcopy(out.past_key_values), use_cache=True)
            step = o.logits[0].float().log_softmax(-1)
            s += sum(step[i, c].item() for i, c in enumerate(cont[1:]))
            lp[lab] = round(s, 3)
        return max(lp, key=lp.get), lp

    @torch.no_grad()
    def generate(self, ids: list[int]) -> str:
        x = torch.tensor([ids], device=self.device)
        y = self.model.generate(x, attention_mask=torch.ones_like(x), generation_config=self.gen)
        return self.tok.decode(y[0, len(ids):], skip_special_tokens=True).strip().split("\n")[0]


def summarize(items: list[dict]) -> dict:
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    by = defaultdict(lambda: defaultdict(list))
    fields = defaultdict(list)
    via = defaultdict(int)
    for it in items:
        for group, key in (("type", it["type"]), ("kind", spec.KIND[it["type"]]), ("bucket", it["bucket"]),
                           ("future", "future" if it["future"] else "observed")):
            by[group][key].append(it["score"])
        for f, ok in it["fields"].items():
            fields[f"{it['type']}.{f}"].append(float(ok))
        via[it.get("via", "missing")] += 1
    types = {t: mean(v) for t, v in sorted(by["type"].items())}
    # bucket, observed/future and kind scores are means over their types, like macro_type
    group_of = {g: {it["type"]: key for it in items for key in [
        {"bucket": it["bucket"], "future": "future" if it["future"] else "observed", "kind": spec.KIND[it["type"]]}[g]]}
        for g in ("bucket", "future", "kind")}
    groups = {g: {k: mean([s for t, s in types.items() if m[t] == k]) for k in sorted(set(m.values()))}
              for g, m in group_of.items()}
    return {"n": len(items), "macro_type": mean(list(types.values())), "micro": mean([it["score"] for it in items]),
            "via": dict(via), **groups, "type": types, "n_type": {t: len(v) for t, v in sorted(by["type"].items())},
            "n_bucket": {k: len(v) for k, v in sorted(by["bucket"].items())},
            "fields": {k: mean(v) for k, v in sorted(fields.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="test split file (raw_test.jsonl or summary_test.jsonl)")
    ap.add_argument("--train", required=True, help="train split file, source of the few-shot examples")
    ap.add_argument("--pred", required=True, help='JSONL of {"id", "answer"}, or "teacher"')
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads")
    ap.add_argument("--tol", choices=list(spec.TOL), default="task")
    ap.add_argument("--per-type", type=int, default=0, help="only the first N questions of each type (quick check)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    ref = load_rows(a.test)
    n_free = sum(r["type"] in spec.FREE for r in ref)
    ref = [r for r in ref if r["type"] not in spec.FREE]
    if a.per_type:
        seen = defaultdict(int)
        keep = []
        for r in ref:
            seen[r["type"]] += 1
            if seen[r["type"]] <= a.per_type:
                keep.append(r)
        ref = keep
    if a.pred == "teacher":
        pred = {r["qa_id"]: r["answer"] for r in ref}
    else:
        pred = {}
        for r in map(json.loads, open(a.pred)):
            pred[r.get("qa_id") or r.get("id")] = r["answer"]
    pool = defaultdict(list)
    for r in load_rows(a.train):
        if r["type"] not in spec.FREE:
            pool[r["type"]].append(r)
    picked = {t: [] if t in spec.NO_RENDER else pick_shots(pool[t]) for t in sorted(spec.KIND)}
    shots = {t: [s["shot"] for s in picked[t]] + FIXED_SHOTS.get(t, []) for t in picked}
    print(f"test {len(ref):,} scored + {n_free} free-text skipped · predictions "
          f"{sum(r['qa_id'] in pred for r in ref):,} · extractor {a.model} on {a.device}", flush=True)

    ex = Extractor(a.model, a.device)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    items, t0 = [], time.time()
    with open(out.with_suffix(".jsonl"), "w") as f:
        for r in tqdm(ref, desc="extract", dynamic_ncols=True, mininterval=5):
            t, answer = r["type"], pred.get(r["qa_id"])
            it = {"qa_id": r["qa_id"], "type": t, "bucket": r["bucket"], "future": r["future"], "gold": r["value"]}
            if answer is None:
                it |= {"text": None, "pred": None, "score": 0.0, "fields": {}, "missing": True}
            else:
                concl, kind = spec.conclusion(answer, t), spec.KIND[t]
                p = read_by_rule(t, concl)
                if p is not None:
                    text, it["via"] = None, "rule"
                else:
                    ids, it["via"] = ex.prompt(t, shots[t], r["question"], answer), "llm"
                    if kind == "enum":
                        text, it["label_logp"] = ex.choose(ids, list(spec.ENUMS[t]) + [spec.UNCLEAR])
                    else:
                        text = ex.generate(ids)
                    p = spec.ground(t, spec.parse(t, text), concl)
                s, fl = spec.score(t, p, r["value"], a.tol, r.get("question_rule") or r["question"])
                it |= {"conclusion": concl, "text": text, "pred": p, "score": s, "fields": fl}
            items.append(it)
            f.write(json.dumps(it) + "\n")

    summ = summarize(items) | {"pred": a.pred, "test": a.test, "extractor": a.model, "tol": a.tol,
                               "n_free_skipped": n_free, "n_missing": sum(bool(it.get("missing")) for it in items),
                               "seconds": round(time.time() - t0),
                               "shot_ids": {t: [s["id"] for s in v] for t, v in picked.items()}}
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(f"\nmacro over types {summ['macro_type']:.3f} · micro {summ['micro']:.3f} · n {summ['n']:,} · "
          f"missing {summ['n_missing']} · {summ['seconds']} s · read by {summ['via']}")
    print("by bucket  " + "  ".join(f"{k} {v:.3f}" for k, v in summ["bucket"].items()))
    print("observed / future  " + "  ".join(f"{k} {v:.3f}" for k, v in summ["future"].items()))
    print("by kind  " + "  ".join(f"{k} {v:.3f}" for k, v in summ["kind"].items()))
    print("by type  " + "  ".join(f"{k} {v:.2f}" for k, v in summ["type"].items()))
    if summ["fields"]:
        print("fields   " + "  ".join(f"{k} {v:.2f}" for k, v in summ["fields"].items()))


if __name__ == "__main__":
    main()
