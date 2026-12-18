"""Slot-scale probe: greedy answers of a trained encoder checkpoint with the projector output (the slot
embeddings) multiplied by a constant at inference time. No retraining.

  python -m llm.qwen.scale_probe --ckpt checkpoints/qwen3_traj_geo/best \
      --ids preds/scale_probe/subset_test.jsonl --scales 0 1 2 3 \
      --out preds/scale_probe/qwen3_traj_geo

Writes <out>_x<scale>.jsonl ({"id", "answer"}) per scale, for evaluation.extract.

Question: does the LLM read the aircraft states from the encoder slots, and is the slot signal too weak?
  x0  slot embeddings are zero vectors: no encoder information at all. A small drop from x1 means
      the model barely uses the encoder.
  x2, x3  larger slots. A gain over x1 supports "the slot signal is too weak in the residual stream";
      no gain does not rule it out (the LoRA was trained with x1, so other scales are out of distribution).

Works for Llama 3 and Qwen3 checkpoints (stop tokens are chosen from the tokenizer). Prompts, batching
and decoding are those of llm/predict.py and llm/qwen/predict.py; those files are not changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import load_teacher, prompt_ids
from llm.model import TrajLLM, encode_scenes, load_encoder
from llm.predict_text import batches


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint dir (adapter, projector.pt, run.json)")
    ap.add_argument("--ids", required=True, help="split file whose ids define the questions")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>_x<scale>.jsonl")
    ap.add_argument("--scales", nargs="+", type=float, default=[0, 1, 2, 3])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16, help="most prompts per batch")
    ap.add_argument("--tokens", type=int, default=65536,
                    help="token budget per batch: batch size × (longest prompt + --max-new)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    a = ap.parse_args()
    ckpt, device = Path(a.ckpt), torch.device(a.device)
    run = json.load(open(ckpt / "run.json"))
    r = run["args"]

    tok = AutoTokenizer.from_pretrained(r["llm"])
    vocab = tok.get_vocab()
    if "<|im_end|>" in vocab:                                   # Qwen3: as llm/qwen/predict.py
        pad = vocab["<|endoftext|>"]
        stop = [vocab["<|im_end|>"], pad]
    else:                                                       # Llama 3: as llm/predict.py
        pad = tok.eos_token_id
        stop = [tok.convert_tokens_to_ids("<|eot_id|>"), pad]
    traj_id = tok.convert_tokens_to_ids(run["traj_token"])
    keep = [json.loads(line)["id"] for line in open(a.ids)]
    qa, _, test = load_teacher(r["teacher"], r["dataset"], run["traj_token"], set(r["test_days"]), (),
                               geometry=r.get("geometry", False), text=r.get("text", "encoder"))
    by_id = {x["id"]: x for x in test}
    missing = [i for i in keep if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} ids of --ids are not in the teacher test days, e.g. {missing[:3]}")
    recs = [by_id[i] for i in keep][:a.limit or None]
    rows = {x["scene_id"]: (qa.scenes[x["scene_id"]]["row0"], qa.scenes[x["scene_id"]]["n_ac"]) for x in recs}
    enc, norm = load_encoder(r["encoder"], device)
    agent = encode_scenes(enc, norm, qa.obs, rows, device)
    del enc

    llm = AutoModelForCausalLM.from_pretrained(r["llm"], dtype=torch.bfloat16, attn_implementation="sdpa")
    llm = PeftModel.from_pretrained(llm, ckpt)
    model = TrajLLM(llm, run["d_enc"], traj_id).to(device).eval()
    model.projector.load_state_dict(torch.load(ckpt / "projector.pt", map_location=device, weights_only=True))
    scale = {"s": 1.0}
    model.projector.register_forward_hook(lambda mod, inp, out: out * scale["s"])

    prompts = [prompt_ids(tok, x) for x in recs]
    order = sorted(range(len(recs)), key=lambda k: len(prompts[k]))
    groups = batches([len(p) + a.max_new for p in prompts], order, a.tokens, a.batch)
    print(f"{len(recs)} questions · prompt tokens: median {sorted(map(len, prompts))[len(prompts) // 2]}, "
          f"max {max(map(len, prompts))} · {len(groups)} batches", flush=True)
    for s in a.scales:
        scale["s"] = s
        answers = {}
        with torch.no_grad():
            for ks in tqdm(groups, desc=f"x{s:g}", dynamic_ncols=True, mininterval=10):
                T = max(len(prompts[k]) for k in ks)
                ids = torch.full((len(ks), T), pad, device=device)
                mask = torch.zeros((len(ks), T), dtype=torch.long, device=device)
                for j, k in enumerate(ks):                                    # left padding
                    p = prompts[k]
                    ids[j, T - len(p):] = torch.tensor(p, device=device)
                    mask[j, T - len(p):] = 1
                emb = model.embed(ids, torch.cat([agent[recs[k]["scene_id"]] for k in ks]).to(device))
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    y = model.llm.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=a.max_new,
                                           do_sample=False, temperature=None, top_p=None, top_k=None,
                                           eos_token_id=stop, pad_token_id=pad, use_cache=True)
                for j, k in enumerate(ks):
                    answers[recs[k]["id"]] = tok.decode(y[j], skip_special_tokens=True).strip()
        out = Path(f"{a.out}_x{s:g}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for x in recs:
                f.write(json.dumps({"id": x["id"], "answer": answers[x["id"]]}) + "\n")
        print(f"x{s:g}: {len(recs)} answers -> {out}", flush=True)


if __name__ == "__main__":
    main()
