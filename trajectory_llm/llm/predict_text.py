"""Greedy answers of a text-input model (raw or summary prompts) as {"id", "answer"} JSONL for evaluation/.

  python -m llm.predict_text --test share/aug_teacher_20k/internal_split_raw16k/summary_test.jsonl \
      --out preds/llama31_base_summary_test.jsonl

The prompt is the split file's message list (system + user) as it is, through the model's chat
template. Default model: Llama-3.1-8B-Instruct with its downloaded weights (no fine-tuning); --adapter
adds a LoRA adapter. Same generation settings as evaluation/README.md: greedy, at most --max-new 512
new tokens, stop at the model's end-of-turn tokens. Prompts are sorted by length and batched with
left padding under a token budget (batch size × longest prompt <= --tokens). Answers are appended
batch by batch, so a stopped run continues where it left off when started again with the same --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def batches(lengths: list[int], order: list[int], budget: int, max_batch: int) -> list[list[int]]:
    """Consecutive groups of `order` (ascending length): size × longest <= budget, size <= max_batch."""
    out, cur = [], []
    for k in order:
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * lengths[k] > budget):
            out.append(cur)
            cur = []
        cur.append(k)
    return out + [cur] if cur else out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="split file (raw_test.jsonl or summary_test.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--adapter", help="optional LoRA adapter directory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=64000, help="token budget per batch (batch size × longest prompt)")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    a = ap.parse_args()
    device = torch.device(a.device)

    rows = [json.loads(line) for line in open(a.test)][:a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    rows = [r for r in rows if r["id"] not in done]
    print(f"{len(rows):,} questions to answer ({len(done):,} already in {out})", flush=True)
    if not rows:
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.to(device).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = model.generation_config.eos_token_id                  # Llama 3.1: end_of_text, eom, eot

    prompts = [tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True) for r in rows]
    lengths = [len(p) for p in prompts]
    order = sorted(range(len(rows)), key=lambda k: lengths[k])
    groups = batches(lengths, order, a.tokens, a.max_batch)
    print(f"prompt tokens: median {int(torch.tensor(lengths).median())}, max {max(lengths)} · {len(groups)} batches",
          flush=True)
    with open(out, "a") as f, torch.no_grad():
        for ks in tqdm(groups, desc="generate", dynamic_ncols=True, mininterval=10):
            T = max(lengths[k] for k in ks)
            ids = torch.full((len(ks), T), pad, device=device)
            mask = torch.zeros((len(ks), T), dtype=torch.long, device=device)
            for j, k in enumerate(ks):                                    # left padding
                ids[j, T - lengths[k]:] = torch.tensor(prompts[k], device=device)
                mask[j, T - lengths[k]:] = 1
            y = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=a.max_new, do_sample=False,
                               temperature=None, top_p=None, eos_token_id=eos, pad_token_id=pad, use_cache=True)
            for j, k in enumerate(ks):
                ans = tok.decode(y[j, T:], skip_special_tokens=True).strip()
                f.write(json.dumps({"id": rows[k]["id"], "answer": ans}) + "\n")
            f.flush()
    print(f"answers -> {out}")


if __name__ == "__main__":
    main()
