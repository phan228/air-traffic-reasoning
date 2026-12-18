"""Peak GPU memory of training steps on the longest examples: run this before a long run on a smaller GPU.

  CUDA_VISIBLE_DEVICES=0 python -m llm.mem_check --text raw --geometry --max-len 20480 \
      --exclude-ids teacher/team_excluded_191.txt

The prompts and the model are built as in llm/train.py (bf16 LLM, LoRA on every linear layer, gradient
checkpointing, logits at the answer positions only). Forward + backward runs on the --n longest train
examples (one per pass, as in training), then one no-grad forward pass on --eval-batch of them padded
together (the periodic val loss in training). Prints the time and the peak allocated memory of each
pass. No optimizer step; nothing is saved. Training also needs about 0.5 GB for the AdamW states.
"""
from __future__ import annotations

import argparse
import time
from functools import partial

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import TeacherQA, collate, load_teacher, slot_token
from llm.model import TrajLLM, encode_scenes, load_encoder
from llm.train import LORA_TARGETS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--encoder", default="checkpoints/enc_aux_d384_l4/best.pt")
    ap.add_argument("--teacher", default="teacher/aug_20k_ok.jsonl")
    ap.add_argument("--dataset", default="data/datasets/aug_train")
    ap.add_argument("--val-days", nargs="*", default=["2026-08-12", "2026-08-25"])
    ap.add_argument("--test-days", nargs="*", default=["2026-08-06", "2026-08-20"])
    ap.add_argument("--exclude-ids")
    ap.add_argument("--text", choices=("encoder", "raw", "summary"), default="encoder")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--max-len", type=int, default=8192, help="as in training: longer examples are dropped")
    ap.add_argument("--n", type=int, default=3, help="longest train examples to run")
    ap.add_argument("--eval-batch", type=int, default=1, help="examples padded together in the no-grad pass")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    a = ap.parse_args()
    device = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(a.llm)
    slot = slot_token(tok)
    exclude = set(open(a.exclude_ids).read().split()) if a.exclude_ids else set()
    qa, recs, _ = load_teacher(a.teacher, a.dataset, slot, set(a.val_days), set(a.test_days), exclude,
                               geometry=a.geometry, text=a.text)
    # tokenize only the longest by characters, then keep the longest by tokens that training keeps
    recs = sorted(recs, key=lambda r: -len(r["user"]) - len(r["answer"]))[:20 * a.n]
    ds = TeacherQA(recs, tok, {}, a.max_len)
    longest = sorted(range(len(ds)), key=lambda i: -len(ds.items[i][0]) - len(ds.items[i][1]))[:a.n]
    sids = {ds.items[i][2] for i in longest}
    enc, norm = load_encoder(a.encoder, device)
    ds.agent = encode_scenes(enc, norm, qa.obs, {s: (qa.scenes[s]["row0"], qa.scenes[s]["n_ac"]) for s in sids},
                             device)
    d_enc = enc.d_model
    del enc

    llm = AutoModelForCausalLM.from_pretrained(a.llm, dtype=torch.bfloat16, attn_implementation="sdpa")
    llm.config.use_cache = False
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm = get_peft_model(llm, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model = TrajLLM(llm, d_enc, tok.convert_tokens_to_ids(slot)).to(device).train()
    pad = partial(collate, pad_id=tok.eos_token_id)
    gpu = torch.cuda.get_device_properties(device)
    print(f"{gpu.name} {gpu.total_memory / 2**30:.1f} GiB · text {a.text} · geometry {a.geometry} · "
          f"{ds.n_long} of the {len(recs)} longest by characters dropped (> {a.max_len} tokens)", flush=True)

    def peak():
        return f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB"

    for i in longest:
        b = {k: v.to(device) for k, v in pad([ds[i]]).items()}
        t = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(**b).loss
        loss.backward()
        torch.cuda.synchronize()
        print(f"train pass · {b['input_ids'].shape[1]} tokens · loss {loss.item():.3f} · "
              f"{time.time() - t:.1f} s · {peak()}", flush=True)
    model.zero_grad(set_to_none=True)

    model.eval()
    b = {k: v.to(device) for k, v in pad([ds[i] for i in longest[:a.eval_batch]]).items()}
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        model(**b)
    torch.cuda.synchronize()
    print(f"eval pass · batch {b['input_ids'].shape[0]} × {b['input_ids'].shape[1]} tokens · "
          f"{time.time() - t:.1f} s · {peak()}", flush=True)


if __name__ == "__main__":
    main()
