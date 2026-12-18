"""Does a checkpoint read the encoder slots? Caption questions (llm/qwen/captions.py) on scenes of the VAL days
(never trained on), answered greedily with the slots as they are (x1) and with the slots zeroed (x0); the
values in the answers are compared with the true ones.

  python -m llm.qwen.caption_probe --ckpt checkpoints/qwen3_traj_geo_cap/best --n 40

The prompt follows the checkpoint's run (run.json: geometry, text), as in training. Errors: altitude (ft),
ground speed (kt), track (deg, wrapped), landing time (s), and whether the vertical state word (climbing /
descending / level) matches. If the model reads the slots, x1 errors are clearly smaller than x0 errors.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import prompt_ids
from llm.model import TrajLLM, encode_scenes, load_encoder
from llm.qwen.captions import build_captions
from prompts import Dataset as QADataset

NOW = re.compile(r"now ([\d,]+) ft, (\d+) kt, track (\d+)°, (climbing|descending|level)")
LAND = re.compile(r"(\d+) min (\d+) s")


def values(kind: str, text: str) -> dict:
    if kind.startswith("CAP-land"):
        m = LAND.search(text)
        return {"land_s": int(m[1]) * 60 + int(m[2])} if m else {}
    m = NOW.search(text)
    return {"alt": int(m[1].replace(",", "")), "gs": int(m[2]), "trk": int(m[3]), "vert": m[4]} if m else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", help="optional JSONL of the answers")
    a = ap.parse_args()
    ckpt, device = Path(a.ckpt), torch.device(a.device)
    run = json.load(open(ckpt / "run.json"))
    r = run["args"]
    tok = AutoTokenizer.from_pretrained(r["llm"])
    vocab = tok.get_vocab()
    stop = [vocab["<|im_end|>"], vocab["<|endoftext|>"]] if "<|im_end|>" in vocab else \
        [tok.convert_tokens_to_ids("<|eot_id|>"), tok.eos_token_id]

    ds = QADataset(r["dataset"])
    skip = {s["date"] for s in ds.scenes.values()} - set(r["val_days"])          # val-day scenes only
    geo = 1.0 if r.get("geometry") else 0.0
    caps = build_captions(ds, r["dataset"], run["traj_token"], a.n, skip, a.seed, geo, r.get("text", "encoder"))
    rows = {c["scene_id"]: (ds.scenes[c["scene_id"]]["row0"], ds.scenes[c["scene_id"]]["n_ac"]) for c in caps}
    enc, norm = load_encoder(r["encoder"], device)
    agent = encode_scenes(enc, norm, ds.obs, rows, device)
    del enc

    llm = AutoModelForCausalLM.from_pretrained(r["llm"], dtype=torch.bfloat16, attn_implementation="sdpa")
    llm = PeftModel.from_pretrained(llm, ckpt)
    model = TrajLLM(llm, run["d_enc"], tok.convert_tokens_to_ids(run["traj_token"])).to(device).eval()
    model.projector.load_state_dict(torch.load(ckpt / "projector.pt", map_location=device, weights_only=True))
    scale = {"s": 1.0}
    model.projector.register_forward_hook(lambda mod, inp, out: out * scale["s"])

    rows_out, err = [], {}
    for s in (1.0, 0.0):
        scale["s"] = s
        for c in caps:
            ids = torch.tensor([prompt_ids(tok, c)], device=device)
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                y = model.generate(ids, agent[c["scene_id"]].to(device), max_new_tokens=128, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, eos_token_id=stop, pad_token_id=stop[-1])
            ans = tok.decode(y[0], skip_special_tokens=True).strip()
            g, p = values(c["type"], c["answer"]), values(c["type"], ans)
            rows_out.append({"scale": s, "id": c["id"], "type": c["type"], "gold": c["answer"], "pred": ans})
            e = err.setdefault(s, {"alt": [], "gs": [], "trk": [], "land_s": [], "vert": [], "unparsed": 0})
            if not p:
                e["unparsed"] += 1
                continue
            for k in ("alt", "gs", "land_s"):
                if k in g:
                    e[k].append(abs(p[k] - g[k]))
            if "trk" in g:
                d = abs(p["trk"] - g["trk"]) % 360
                e["trk"].append(min(d, 360 - d))
            if "vert" in g:
                e["vert"].append(p["vert"] == g["vert"])
    print(f"{ckpt} (step {run['step']}) · {len(caps)} val-day captions · format: text={r.get('text', 'encoder')}, "
          f"geometry={bool(r.get('geometry'))}")
    print(f"{'':4s} {'alt ft':>14s} {'speed kt':>12s} {'track deg':>12s} {'land s':>12s} {'vert ok':>8s} unparsed")
    for s, e in err.items():
        med = lambda v: f"{np.median(v):6.0f} (n{len(v):2d})" if v else "     -"
        print(f"x{s:<3g} {med(e['alt']):>14s} {med(e['gs']):>12s} {med(e['trk']):>12s} {med(e['land_s']):>12s} "
              f"{(np.mean(e['vert']) if e['vert'] else float('nan')):8.2f} {e['unparsed']}")
    print("median absolute error; vert ok = share with the right climbing/descending/level word")
    for row in rows_out[:3] + [x for x in rows_out if x["scale"] == 0.0][:3]:
        print(f"  x{row['scale']:g} {row['type']}\n    gold: {row['gold'][:130]}\n    pred: {row['pred'][:130]}")
    if a.out:
        with open(a.out, "w") as f:
            for row in rows_out:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
