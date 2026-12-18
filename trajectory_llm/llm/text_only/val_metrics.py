"""Text-only counterpart of llm/val_metrics.py: answer-token loss and token accuracy of a
llm.text_only.train checkpoint on a whole validation split.

  python -m llm.text_only.val_metrics --ckpt checkpoints/llama31_text_geo_summary/best \
      --ids share/aug_teacher_20k/internal_split_raw16k/summary_val.jsonl

Same measure and output as llm/val_metrics.py (teacher-forced, all / digit / other tokens, written to
<ckpt>/val_metrics.json), so the numbers compare directly with the encoder runs. The prompt format
(text, geometry) comes from the checkpoint's run.json.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import TeacherQA, collate
from llm.text_only.model import TextLLM, load_text_teacher, no_agent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint dir (adapter, run.json)")
    ap.add_argument("--ids", help="split file whose ids define the val set")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    a = ap.parse_args()
    ckpt, device = Path(a.ckpt), torch.device(a.device)
    run = json.load(open(ckpt / "run.json"))
    r = run["args"]

    tok = AutoTokenizer.from_pretrained(r["llm"])
    traj_id = tok.convert_tokens_to_ids(run["traj_token"])
    _, _, val = load_text_teacher(r["teacher"], r["dataset"], run["traj_token"], set(r["val_days"]),
                                  set(r["test_days"]), geometry=r["geometry"], text=r["text"])
    if a.ids:
        keep = {json.loads(line)["id"] for line in open(a.ids)}
        val = [x for x in val if x["id"] in keep]
    val = val[:a.limit] if a.limit else val
    ds = TeacherQA(val, tok, no_agent({x["scene_id"] for x in val}), 10 ** 9)

    llm = AutoModelForCausalLM.from_pretrained(r["llm"], dtype=torch.bfloat16, attn_implementation="sdpa")
    llm = PeftModel.from_pretrained(llm, ckpt)
    model = TextLLM(llm, traj_id).to(device).eval()

    has_digit = torch.zeros(len(tok), dtype=torch.bool)
    for i in range(len(tok)):
        has_digit[i] = any(c.isdigit() for c in tok.decode([i]))
    has_digit = has_digit.to(device)

    pad = partial(collate, pad_id=tok.eos_token_id)
    sums = {g: torch.zeros(3, device=device) for g in ("all", "digit", "other")}      # nll, correct, count
    with torch.no_grad():
        for b in tqdm(DataLoader(ds, batch_size=a.batch, collate_fn=pad), desc="val", dynamic_ncols=True, mininterval=5):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                lg, y = model.answer_logits(b["input_ids"], b["attention_mask"], b["agent"], b["labels"])
            nll = torch.nn.functional.cross_entropy(lg, y, reduction="none")
            hit = (lg.argmax(-1) == y).float()
            d = has_digit[y]
            for g, sel in (("all", torch.ones_like(d)), ("digit", d), ("other", ~d)):
                sums[g] += torch.stack([nll[sel].sum(), hit[sel].sum(), sel.sum().float()])

    res = {"ckpt": str(ckpt), "step": run["step"], "n_questions": len(ds), "ids": a.ids}
    for g, (s_nll, s_hit, n) in sums.items():
        n = max(n.item(), 1)
        res[g] = {"loss": round(s_nll.item() / n, 4), "token_accuracy": round(s_hit.item() / n, 4), "tokens": int(n)}
    (ckpt / "val_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
