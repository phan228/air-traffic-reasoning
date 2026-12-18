"""Briefing demo: answers of a trained encoder checkpoint for scenes read straight from a day's scene files (any 30-s
time, not only the scenes of a QA dataset) and for any question, in the checkpoint's own prompt format.

  python -m llm.qwen.demo_brief --ckpt checkpoints/qwen3_t5enc_geo_summary/best --date 2026-08-20 \
      --indices 1440 1442 --questions "What's going on in this airspace right now?" --out briefs.json

The scene index is the row of the day's scene table (data/scenes/<date>, one scene every 30 s; dataset scene ids are
"<date>_<index>"). The prompt is built as llm.data.load_teacher builds it: system = instruction + airspace + the
"explain" style line; user = every aircraft's tag and slot (+ its summary line when the checkpoint was trained with
--text summary), the nearest-aircraft geometry block when trained with --geometry, then "Question: ...". The encoder
runs in fp32 (it breaks under bf16 autocast). Greedy decoding, stops at the end-of-turn token.

Output JSON: one entry per scene: scene_id, t0 (epoch s), t0_utc, aircraft (ac, side, airport, runway, flight_id,
callsign), summary lines, and {question: answer}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import build_dataset as B
from build_dataset import APT
from geometry.neighbors import LAG, as_printed, insert_block, neighbor_block
from llm.data import prompt_ids
from llm.model import TrajLLM, load_encoder
from prompts import INSTRUCTION, STYLE, TRAJ_TOKEN, Dataset as QADataset
from qa import Ctx, summarize_ac


def scene_record(day, i: int):
    """-> (scene dict in the dataset's scenes.jsonl form + flight ids, observed points (N, 21, 3) float32)."""
    c = Ctx(day, i)
    sc = c.sc
    aircraft = [{"ac": int(r.ac), "side": r.side, "airport": APT[r.airport],
                 "runway": r.runway if r.side == "arr" else None, "flight_id": r.flight_id, "callsign": r.callsign}
                for r in sc["aircraft"].itertuples()]
    rec = {"scene_id": sc["scene_id"], "t0": int(sc["t0"]), "t0_utc": str(sc["t0_utc"]), "n_ac": len(aircraft),
           "aircraft": aircraft, "summary": [summarize_ac(r) for r in c.ao.itertuples()]}
    return rec, sc["obs"][..., :3].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--indices", nargs="+", type=int, required=True, help="rows of the day's scene table")
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--qa-dataset", default="data/datasets/aug_train", help="source of the airspace context text")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ckpt, device = Path(a.ckpt), torch.device(a.device)
    run = json.load(open(ckpt / "run.json"))
    r = run["args"]
    fmt, geo = r.get("text", "encoder"), r.get("geometry", False)

    tok = AutoTokenizer.from_pretrained(r["llm"])
    vocab = tok.get_vocab()
    stop = [vocab["<|im_end|>"], vocab["<|endoftext|>"]] if "<|im_end|>" in vocab else \
        [tok.convert_tokens_to_ids("<|eot_id|>"), tok.eos_token_id]
    ds = QADataset(a.qa_dataset)
    system = f"{INSTRUCTION}\n{ds.context}\n{STYLE['explain']}"
    enc, norm = load_encoder(r["encoder"], device)
    llm = AutoModelForCausalLM.from_pretrained(r["llm"], dtype=torch.bfloat16, attn_implementation="sdpa")
    llm = PeftModel.from_pretrained(llm, ckpt)
    model = TrajLLM(llm, run["d_enc"], tok.convert_tokens_to_ids(run["traj_token"])).to(device).eval()
    model.projector.load_state_dict(torch.load(ckpt / "projector.pt", map_location=device, weights_only=True))

    day = B.load_day(a.date)
    out = []
    for i in a.indices:
        rec, obs = scene_record(day, i)
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            x = (obs - norm[0]) / (norm[1] - norm[0])
            agent = enc.encode(torch.from_numpy(x)[None].to(device))[0][0].float()
        block = neighbor_block([m["ac"] for m in rec["aircraft"]], as_printed(obs[:, -1 - LAG:])) if geo else None
        rec["answers"] = {}
        for q in a.questions:
            user = f"{ds.scene_text(rec, fmt, slots=True)}\n\nQuestion: {q}"
            if block is not None:
                user = insert_block(user, block)
            ids = torch.tensor([prompt_ids(tok, {"system": system, "user": user.replace(TRAJ_TOKEN, run["traj_token"])})],
                               device=device)
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                y = model.generate(ids, agent, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None,
                                   top_k=None, eos_token_id=stop, pad_token_id=stop[-1])
            rec["answers"][q] = tok.decode(y[0], skip_special_tokens=True).strip()
        out.append(rec)
        print(f"{rec['scene_id']} ({rec['n_ac']} aircraft) done", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
