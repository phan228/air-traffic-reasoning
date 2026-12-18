"""Text-only counterpart of llm/train.py: Llama-3.1-8B-Instruct + LoRA on the scene text alone, no
trajectory encoder and no projector.

With --text summary --geometry and the same --exclude-ids this is the encoder ablation of
checkpoints/llama31_traj_geo_summary. It uses the same prompts minus the slots (llm/text_only/model.py)
and the same teacher data, split, hyperparameters, validation subset and example order. Only the
encoder tokens are missing.

    python -m llm.text_only.train --out checkpoints/llama31_text_geo_summary --device cuda \
        --text summary --geometry --exclude-ids teacher/team_excluded_191.txt

The default device is the CPU. The server GPU is shared, so the GPU is used only with --device cuda.
Training, validation and saving are those of llm/train.py (see its docstring for the hyperparameters).
<out>/best and <out>/last hold the LoRA adapter and run.json ("encoder": null, "d_enc": null), with no
projector.pt; last/ also holds trainer.pt for --resume.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm.data import TeacherQA, collate, slot_token
from llm.text_only.model import TextLLM, load_text_teacher, no_agent
from llm.train import LORA_TARGETS, evaluate, hms, samples, select_val, to


def save(model, path: Path, a, step, val, trainer=None):
    path.mkdir(parents=True, exist_ok=True)
    model.llm.save_pretrained(path)                                   # adapter_config.json + adapter weights
    with open(path / "run.json", "w") as f:
        json.dump({"args": vars(a), "step": step, "val_loss": val, "traj_token": a.slot, "d_enc": None}, f, indent=1)
    if trainer is not None:
        torch.save(trainer, path / "trainer.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="meta-llama/Llama-3.1-8B-Instruct", help="same base model as the team's runs")
    ap.add_argument("--teacher", default="teacher/aug_20k_ok.jsonl")
    ap.add_argument("--dataset", default="data/datasets/aug_train", help="QA dataset the teacher QA came from")
    # Team split of the 24 teacher days (2026-11-03): 20 train days, val Aug 12 + 25, test Aug 6 + 20
    ap.add_argument("--val-days", nargs="*", default=["2026-08-12", "2026-08-25"], help="teacher QA of these days -> val")
    ap.add_argument("--test-days", nargs="*", default=["2026-08-06", "2026-08-20"],
                    help="left out of train and val: the internal test days")
    ap.add_argument("--exclude-ids", help="file of qa ids to leave out, one per line (the team dropped 191 whose raw "
                                          "prompt exceeds 16,384 tokens)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", help="the GPU is used only when this is cuda")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1, help="examples per forward pass (1: unpadded, as the team)")
    ap.add_argument("--grad-accum", type=int, default=4, help="forward passes per optimizer step")
    ap.add_argument("--lr", type=float, default=5e-5, help="LoRA peak")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.03, help="share of the optimizer steps")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="cosine ends at this share of the peak")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-nonfinite", type=int, default=5, help="stop after this many skipped steps")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=8192, help="longer examples are dropped")
    ap.add_argument("--geometry", action="store_true",
                    help="add the nearest-aircraft block (geometry/neighbors.py) to every prompt")
    ap.add_argument("--text", choices=("raw", "summary"), default="summary",
                    help="scene text: the raw tables or the summary sentences")
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--log-every", type=int, default=10, help="optimizer steps")
    ap.add_argument("--val-n", type=int, default=128, help="val examples for the loss, even across buckets")
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=2, help="greedy answers printed at each eval")
    ap.add_argument("--max-steps", type=int, help="stop at this optimizer step (for tests)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.encoder = None                                  # recorded in run.json: this model has no trajectory encoder

    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    out = Path(a.out)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(a.llm)
    a.slot = slot_token(tok)                          # never in the prompts; TextLLM checks that
    traj_id = tok.convert_tokens_to_ids(a.slot)
    exclude = set(Path(a.exclude_ids).read_text().split()) if a.exclude_ids else set()
    qa, train_recs, val_recs = load_text_teacher(a.teacher, a.dataset, a.slot, set(a.val_days), set(a.test_days),
                                                 exclude, geometry=a.geometry, text=a.text)
    agent = no_agent({r["scene_id"] for r in train_recs + val_recs})
    tr, va = TeacherQA(train_recs, tok, agent, a.max_len), TeacherQA(val_recs, tok, agent, a.max_len)
    lens = np.array([len(p) + len(q) for p, q, _ in tr.items])
    print(f"teacher QA: train {len(tr):,} / val {len(va):,} (val days {', '.join(a.val_days)}; left out: test days "
          f"{', '.join(a.test_days)}, {len(exclude)} excluded ids) · "
          f"dropped > {a.max_len} tokens: {tr.n_long + va.n_long} · text only ({a.text}"
          f"{' + geometry' if a.geometry else ''}), no encoder · "
          f"tokens median {np.median(lens):.0f} p99 {np.percentile(lens, 99):.0f} max {lens.max()} · "
          f"{hms(time.time() - t0)}", flush=True)

    llm = AutoModelForCausalLM.from_pretrained(a.llm, dtype=torch.bfloat16, attn_implementation="sdpa")
    llm.config.use_cache = False
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.resume:
        llm = PeftModel.from_pretrained(llm, out / "last", is_trainable=True)
    else:
        llm = get_peft_model(llm, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model = TextLLM(llm, traj_id).to(device)
    params = [p for p in model.llm.parameters() if p.requires_grad]
    print(f"trainable: LoRA {sum(p.numel() for p in params) / 1e6:.1f}M (r {a.lora_r}), no projector · {device}",
          flush=True)

    pad = partial(collate, pad_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)  # Llama has none
    vl = DataLoader(Subset(va, select_val(va.buckets, a.val_n, a.seed)), batch_size=a.eval_batch, collate_fn=pad)
    per_epoch = math.ceil(len(tr) / (a.batch_size * a.grad_accum))         # the last group may be smaller
    total = a.max_steps or a.epochs * per_epoch
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr}], weight_decay=a.weight_decay)
    warm = max(1, math.ceil(total * a.warmup_ratio))

    def lr_mult(s):
        if s < warm:
            return (s + 1) / warm
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    step, best = 0, float("inf")
    if a.resume:
        st = torch.load(out / "last" / "trainer.pt", map_location=device, weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, best = st["step"], st["best"]
        print(f"resume {out / 'last'} · step {step} · best val loss {best:.4f}", flush=True)

    model.train()
    t_start, done, n_bad = time.time(), step, 0
    while step < total:
        epoch = step // per_epoch
        order = np.random.default_rng(a.seed + epoch).permutation(len(tr))     # same order after --resume
        skip = (step - epoch * per_epoch) * a.grad_accum * a.batch_size
        tl = DataLoader(Subset(tr, order[skip:].tolist()), batch_size=a.batch_size, collate_fn=pad)
        bar = tqdm(total=min(per_epoch, total - epoch * per_epoch), initial=step - epoch * per_epoch,
                   desc=f"epoch {epoch + 1}/{math.ceil(total / per_epoch)}", unit="step", dynamic_ncols=True,
                   mininterval=2)
        run, n, tok_n, te, k, bad = 0.0, 0, 0, time.time(), 0, False
        for i, batch in enumerate(tl, 1):
            batch = to(batch, device)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**batch).loss
            if torch.isfinite(loss):
                (loss / a.grad_accum).backward()        # mean over the group's examples
                run, n = run + loss.item(), n + 1
            else:
                bad = True
            k, tok_n = k + 1, tok_n + int(batch["attention_mask"].sum())
            if k < a.grad_accum and i < len(tl):
                continue
            if k < a.grad_accum:                        # smaller last group: mean over its own examples
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(a.grad_accum / k)
            norm = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
            if bad or not torch.isfinite(norm):
                n_bad += 1
                bar.write(f"step {step + 1}: non-finite loss or gradient, update skipped ({n_bad}/{a.max_nonfinite})")
                if n_bad >= a.max_nonfinite:
                    raise RuntimeError(f"stopped after {n_bad} non-finite steps")
            else:
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step, k, bad = step + 1, 0, False
            bar.update()
            bar.set_postfix(loss=f"{run / max(n, 1):.4f}")
            if step % a.log_every == 0:                 # bar.write keeps these lines above the bar
                el = time.time() - t_start
                bar.write(f"step {step:6d}/{total} (epoch {epoch + 1}) · loss {run / max(n, 1):.4f} · "
                          f"grad norm {norm.item():.3f} · lr {sched.get_last_lr()[0]:.2e} · "
                          f"{tok_n / (time.time() - te):.0f} tok/s · "
                          + (f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB · "
                             if device.type == "cuda" else "")
                          + f"elapsed {hms(el)} · ETA {hms(el / (step - done) * (total - step))}")
                run, n, tok_n, te = 0.0, 0, 0, time.time()
            if step % a.eval_every == 0 or step == total:
                v = evaluate(model, vl, device)
                is_best = v < best
                best = min(best, v)
                bar.write(f"eval step {step} · val loss {v:.4f}{' (best)' if is_best else ''} · best {best:.4f}\n"
                          f"{samples(model, tok, val_recs, agent, device, a.n_samples)}")
                save(model, out / "last", a, step, v,
                     {"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best})
                if is_best:
                    save(model, out / "best", a, step, v)
            if step >= total:
                break
        bar.close()
    print(f"done · best val loss {best:.4f} · {hms(time.time() - t0)} → {out}")


if __name__ == "__main__":
    main()
