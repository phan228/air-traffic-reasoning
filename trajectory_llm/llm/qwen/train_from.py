"""llm.train started from the LoRA adapter and projector of an earlier checkpoint (a curriculum), instead of a
fresh LoRA and projector. Everything else is llm/train.py unchanged: same data, split, schedule and saving.

  python -m llm.qwen.train_from --init checkpoints/qwen3_traj/best -- \
      --llm Qwen/Qwen3-8B --out checkpoints/qwen3_traj_then_geo --device cuda \
      --encoder checkpoints/enc_aux_d384_l4/best.pt --exclude-ids teacher/team_excluded_191.txt \
      --max-len 10240 --geometry --lr 2e-5 --proj-lr 1e-4 --max-steps 1500

Why: Qwen3 trained with the geometry text from the start leans on the text and barely uses the encoder
slots (zeroing the slots costs little), while qwen3_traj, trained without that text, does use them.
Starting the geometry run from qwen3_traj keeps the encoder path that already exists and adds the text.

Arguments after "--" go to llm.train. The optimizer and the lr schedule start fresh (warmup, cosine), as a
new run; llm.train's --resume is for continuing the same run and must not be combined with --init.
The init checkpoint must use the same LLM and encoder. <out>/init.json records the init checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel

import llm.train as T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="checkpoint dir with adapter + projector.pt + run.json")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    if "--resume" in rest:
        raise SystemExit("--init starts a new run; do not pass --resume")
    init = Path(a.init)
    r0 = json.load(open(init / "run.json"))["args"]

    def arg(name, default):
        return rest[rest.index(name) + 1] if name in rest else default
    for name, key in (("--llm", "llm"), ("--encoder", "encoder")):
        if arg(name, None) != r0[key]:
            raise SystemExit(f"{name} {arg(name, None)} differs from the init checkpoint's {r0[key]}")
    if int(arg("--lora-r", 16)) != r0["lora_r"]:
        raise SystemExit(f"--lora-r must match the init checkpoint ({r0['lora_r']})")

    def peft_from_init(model, config):                     # replaces get_peft_model: the trained adapter
        print(f"init LoRA from {init}", flush=True)
        return PeftModel.from_pretrained(model, init, is_trainable=True)

    class TrajLLMFromInit(T.TrajLLM):                     # same model, projector loaded from the init
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.projector.load_state_dict(torch.load(init / "projector.pt", map_location="cpu", weights_only=True))
            print(f"init projector from {init}", flush=True)

    T.get_peft_model = peft_from_init
    T.TrajLLM = TrajLLMFromInit
    out = Path(arg("--out", None))
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"init": str(init), "init_run": r0, "train_args": rest}, open(out / "init.json", "w"), indent=1)
    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == "__main__":
    main()
