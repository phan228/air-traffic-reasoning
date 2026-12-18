"""Qwen3 counterpart of llm/predict.py: greedy answers of a saved encoder checkpoint trained with
`llm.train --llm Qwen/Qwen3-8B`, as {"id", "answer"} JSONL for evaluation/.

  python -m llm.qwen.predict --ckpt checkpoints/qwen3_traj/best \
      --ids share/aug_teacher_20k/internal_split_raw16k/summary_test.jsonl \
      --out preds/qwen3_traj_test.jsonl

Same questions, prompts, batching and decoding as llm/predict.py. The only difference: generation stops
at Qwen3's end-of-turn token <|im_end|> (and <|endoftext|>, as in Qwen3's generation_config), where
llm/predict.py stops at Llama 3's <|eot_id|>, which the Qwen tokenizer does not have. The prompt is the
chat template with thinking off (llm.data.prompt_ids), so it already ends with an empty
<think></think> block and the model answers directly. llm/predict.py stays as it was for the Llama runs.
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
    ap.add_argument("--ids", required=True, help="split file whose ids define the test set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16, help="most prompts per batch")
    ap.add_argument("--tokens", type=int, default=32768,
                    help="token budget per batch: batch size × (longest prompt + --max-new)")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--days", choices=("test", "val"), default="test", help="which days of the checkpoint's split")
    a = ap.parse_args()
    ckpt, device = Path(a.ckpt), torch.device(a.device)
    run = json.load(open(ckpt / "run.json"))
    r = run["args"]

    tok = AutoTokenizer.from_pretrained(r["llm"])
    vocab = tok.get_vocab()
    if "<|im_end|>" not in vocab:
        raise SystemExit(f"{r['llm']} has no <|im_end|>: use llm/predict.py for Llama 3 checkpoints")
    traj_id = tok.convert_tokens_to_ids(run["traj_token"])
    keep = [json.loads(line)["id"] for line in open(a.ids)]
    # the chosen days come back in the "val" slot when passed as val_days
    qa, _, test = load_teacher(r["teacher"], r["dataset"], run["traj_token"], set(r[f"{a.days}_days"]), (),
                               geometry=r.get("geometry", False), text=r.get("text", "encoder"))
    by_id = {x["id"]: x for x in test}
    missing = [i for i in keep if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} ids of --ids are not in the teacher {a.days} days, e.g. {missing[:3]}")
    recs = [by_id[i] for i in keep][:a.limit or None]
    rows = {x["scene_id"]: (qa.scenes[x["scene_id"]]["row0"], qa.scenes[x["scene_id"]]["n_ac"]) for x in recs}
    enc, norm = load_encoder(r["encoder"], device)
    agent = encode_scenes(enc, norm, qa.obs, rows, device)
    del enc

    llm = AutoModelForCausalLM.from_pretrained(r["llm"], dtype=torch.bfloat16, attn_implementation="sdpa")
    llm = PeftModel.from_pretrained(llm, ckpt)
    model = TrajLLM(llm, run["d_enc"], traj_id).to(device).eval()
    model.projector.load_state_dict(torch.load(ckpt / "projector.pt", map_location=device, weights_only=True))
    eot = vocab["<|im_end|>"]                                  # Qwen3 end of turn (the training target ends with it)
    pad = vocab["<|endoftext|>"]                               # Qwen3's pad token; also stops generation
    stop = [eot, pad]

    prompts = [prompt_ids(tok, x) for x in recs]
    order = sorted(range(len(recs)), key=lambda k: len(prompts[k]))
    groups = batches([len(p) + a.max_new for p in prompts], order, a.tokens, a.batch)
    print(f"prompt tokens: median {sorted(map(len, prompts))[len(prompts) // 2]}, max {max(map(len, prompts))} · "
          f"{len(groups)} batches", flush=True)
    answers = {}
    with torch.no_grad():
        for ks in tqdm(groups, desc="generate", dynamic_ncols=True, mininterval=10):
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
                                       do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=stop,
                                       pad_token_id=pad, use_cache=True)
            for j, k in enumerate(ks):
                answers[recs[k]["id"]] = tok.decode(y[j], skip_special_tokens=True).strip()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for x in recs:
            f.write(json.dumps({"id": x["id"], "answer": answers[x["id"]]}) + "\n")
    print(f"{len(recs):,} answers -> {out}")


if __name__ == "__main__":
    main()
