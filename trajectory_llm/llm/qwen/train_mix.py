"""llm.train with trajectory captions (llm/qwen/captions.py) mixed into the teacher QA train set, optionally
started from an earlier checkpoint's LoRA adapter and projector (as llm/qwen/train_from.py).

  python -m llm.qwen.train_mix --cap-frac 0.25 [--init checkpoints/qwen3_traj/best] -- \
      --llm Qwen/Qwen3-8B --out checkpoints/qwen3_geo_cap --device cuda \
      --encoder checkpoints/enc_aux_d384_l4/best.pt --exclude-ids teacher/team_excluded_191.txt \
      --max-len 10240 --geometry

Why: with the geometry text in the prompt, Qwen3 learns to answer from the text and stops using the encoder
slots. Captions have no text to fall back on (encoder prompt, no geometry), so throughout training part of
the loss can only be lowered through the slots.

--cap-frac is the captions' share of the train set: n_captions = frac / (1 - frac) × n_teacher_train.
llm.train shuffles them in with the teacher QA. Val stays teacher QA only, so the val loss is comparable
with the other runs. Captions come from train-day scenes only (not --val-days / --test-days). Arguments
after "--" go to llm.train unchanged. <out>/mix.json records the settings and caption counts.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel

import llm.train as T
from llm.qwen.captions import build_captions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap-frac", type=float, default=0.25, help="captions' share of the train set")
    ap.add_argument("--cap-seed", type=int, default=0)
    ap.add_argument("--cap-geo-share", type=float, default=1.0,
                    help="share of the captions that also get the geometry block when --geometry is on (1: the run's prompt format)")
    ap.add_argument("--init", help="optional checkpoint dir (adapter + projector.pt) to start from")
    ap.add_argument("--captions-only", type=int, metavar="N", default=0,
                    help="train on N captions and no teacher QA (val stays teacher QA); --cap-frac is ignored")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    if "--resume" in rest and a.init:
        raise SystemExit("--init starts a new run; do not combine with --resume")
    assert 0 <= a.cap_frac < 1

    def arg(name, default=None):
        return rest[rest.index(name) + 1] if name in rest else default
    out = Path(arg("--out"))
    out.mkdir(parents=True, exist_ok=True)
    geo_share = a.cap_geo_share if "--geometry" in rest else 0.0
    info = {"cap_frac": a.cap_frac, "cap_seed": a.cap_seed, "cap_geo_share": geo_share, "init": a.init,
            "train_args": rest}

    load_teacher = T.load_teacher

    def load_with_captions(teacher, dataset, slot, val_days=(), test_days=(), *args, **kw):
        ds, train, val = load_teacher(teacher, dataset, slot, val_days, test_days, *args, **kw)
        n = a.captions_only or round(a.cap_frac / (1 - a.cap_frac) * len(train))
        text = kw.get("text", "encoder")                  # the run's scene format: captions use the same one
        caps = build_captions(ds, dataset, slot, n, set(val_days) | set(test_days), a.cap_seed, geo_share, text)
        info.update(text=text, captions_only=bool(a.captions_only), n_teacher_train=0 if a.captions_only else len(train),
                    n_captions=n, kinds=collections.Counter(c["type"] for c in caps),
                    example=caps[0]["answer"] if caps else None)
        json.dump(info, open(out / "mix.json", "w"), indent=1)
        if a.captions_only:
            print(f"captions only: {n:,} captions, no teacher QA ({dict(info['kinds'])})", flush=True)
            return ds, caps, val
        print(f"captions: {n:,} mixed into {len(train):,} teacher QA ({dict(info['kinds'])})", flush=True)
        return ds, train + caps, val

    T.load_teacher = load_with_captions

    if a.init:
        init = Path(a.init)
        r0 = json.load(open(init / "run.json"))["args"]
        for name, key in (("--llm", "llm"), ("--encoder", "encoder")):
            if arg(name) != r0[key]:
                raise SystemExit(f"{name} {arg(name)} differs from the init checkpoint's {r0[key]}")

        def peft_from_init(model, config):
            print(f"init LoRA from {init}", flush=True)
            return PeftModel.from_pretrained(model, init, is_trainable=True)

        class TrajLLMFromInit(T.TrajLLM):
            def __init__(self, *args, **kw):
                super().__init__(*args, **kw)
                self.projector.load_state_dict(torch.load(init / "projector.pt", map_location="cpu",
                                                          weights_only=True))
                print(f"init projector from {init}", flush=True)

        T.get_peft_model = peft_from_init
        T.TrajLLM = TrajLLMFromInit

    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == "__main__":
    main()
