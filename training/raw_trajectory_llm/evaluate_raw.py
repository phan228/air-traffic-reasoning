"""Generate answers on the internal validation/test splits with the trained LoRA adapter.

Run one process per GPU. Each process writes its own JSONL so interrupted runs can
resume without repeating completed examples.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import xformers.ops as xops
from xformers.ops.fmha import cutlass
from peft import PeftModel
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer


def hybrid_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if attention_mask is not None:
        raise ValueError("This evaluator expects one unpadded example at a time")
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    if query.shape[2] == key.shape[2]:
        output = xops.memory_efficient_attention(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            attn_bias=xops.LowerTriangularMask(),
            p=dropout,
            scale=scaling,
            op=(cutlass.FwOp, cutlass.BwOp),
        )
        return output, None
    # During cached decoding, query is the newest token and can attend to all keys.
    output = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False, scale=scaling
    )
    return output, None


class TokenStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.offsets = np.load(self.folder / "offsets.npy", mmap_mode="r")
        self.prompt_lengths = np.load(self.folder / "prompt_lengths.npy", mmap_mode="r")
        self.tokens = np.memmap(self.folder / "tokens.bin", dtype="<i4", mode="r")
        self.meta = [json.loads(line) for line in (self.folder / "meta.jsonl").open(encoding="utf-8")]
        if len(self.meta) != len(self.prompt_lengths) or len(self.offsets) != len(self.meta) + 1:
            raise ValueError(f"Inconsistent token store: {self.folder}")

    def prompt(self, index, device):
        start = int(self.offsets[index])
        n = int(self.prompt_lengths[index])
        return torch.tensor(np.asarray(self.tokens[start:start + n], dtype=np.int64),
                            dtype=torch.long, device=device).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("D:/Projects/AirTrafficLLM/processed/raw_16k"))
    parser.add_argument("--model", default="D:/Models/Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--limit", type=int, help="Evaluate this many assigned examples per split")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    torch.set_grad_enabled(False)
    AttentionInterface.register("eval_hybrid_cutlass", hybrid_attention)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eval_hybrid_cutlass", device_map={"": args.gpu},
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    output_file = args.output / f"predictions-gpu{args.gpu}.jsonl"
    done = set()
    if output_file.exists():
        with output_file.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                done.add((row["split"], row["id"]))

    with output_file.open("a", encoding="utf-8") as output:
        for split in args.splits:
            store = TokenStore(args.data / split)
            assigned = list(range(args.gpu, len(store.meta), args.workers))
            if args.limit is not None:
                assigned = assigned[:args.limit]
            for position, index in enumerate(assigned, 1):
                meta = store.meta[index]
                if (split, meta["id"]) in done:
                    continue
                prompt = store.prompt(index, f"cuda:{args.gpu}")
                started = time.monotonic()
                generated = model.generate(
                    input_ids=prompt, max_new_tokens=args.max_new_tokens,
                    do_sample=False, use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )
                continuation = generated[0, prompt.shape[1]:].tolist()
                answer = tokenizer.decode(continuation, skip_special_tokens=True).strip()
                row = {
                    "split": split, "index": index, "id": meta["id"],
                    "scene_id": meta["scene_id"], "type": meta["type"],
                    "bucket": meta["bucket"], "future": meta["future"],
                    "value": meta["value"], "prediction": answer,
                    "prompt_tokens": int(prompt.shape[1]),
                    "generated_tokens": len(continuation),
                    "eos": bool(continuation and continuation[-1] == tokenizer.eos_token_id),
                    "seconds": round(time.monotonic() - started, 3),
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                if position % 10 == 0:
                    print(json.dumps({"gpu": args.gpu, "split": split,
                                      "done": position, "assigned": len(assigned),
                                      "last_seconds": row["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
