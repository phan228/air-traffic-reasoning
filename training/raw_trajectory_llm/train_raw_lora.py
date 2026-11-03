"""Four-GPU BF16 LoRA SFT for raw air-traffic QA on native Windows.

Each worker owns one GPU and a full frozen Llama model. Only the 41.9M LoRA
gradients are averaged through shared CPU memory, avoiding Windows Gloo.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM
from transformers.utils import logging as hf_logging


hf_logging.disable_progress_bar()
EXPECTED_LORA_PARAMETERS = 41_943_040


class TokenStore:
    def __init__(self, folder):
        folder = Path(folder)
        self.offsets = np.load(folder / "offsets.npy", mmap_mode="r")
        self.prompt_lengths = np.load(folder / "prompt_lengths.npy", mmap_mode="r")
        self.tokens = np.memmap(folder / "tokens.bin", dtype="<i4", mode="r")
        self.metadata = [json.loads(line) for line in (folder / "meta.jsonl").open(encoding="utf-8")]
        if len(self.offsets) != len(self.prompt_lengths) + 1 or len(self.metadata) != len(self.prompt_lengths):
            raise ValueError(f"Inconsistent prepared dataset at {folder}")
        if self.offsets[-1] != len(self.tokens):
            raise ValueError(f"Token file length mismatch at {folder}")

    def __len__(self):
        return len(self.prompt_lengths)

    def get(self, index, gpu):
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        prompt_length = int(self.prompt_lengths[index])
        ids = torch.tensor(
            np.asarray(self.tokens[start:end], dtype=np.int64),
            dtype=torch.long,
            device=f"cuda:{gpu}",
        ).unsqueeze(0)
        if not 0 < prompt_length < end - start:
            raise ValueError(f"Invalid prompt length for index {index}")
        return ids, prompt_length


def select_val_indices(metadata, limit, seed):
    by_bucket = defaultdict(list)
    for index, row in enumerate(metadata):
        by_bucket[row["bucket"]].append(index)
    rng = np.random.default_rng(seed)
    selected = []
    quota = max(1, limit // len(by_bucket))
    for bucket in sorted(by_bucket):
        candidates = rng.permutation(by_bucket[bucket])
        selected.extend(map(int, candidates[:quota]))
    if len(selected) < min(limit, len(metadata)):
        remaining = [index for index in range(len(metadata)) if index not in set(selected)]
        selected.extend(map(int, rng.permutation(remaining)[: limit - len(selected)]))
    return sorted(selected[:limit])


def build_model(args, rank):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    import xformers.ops as xops
    from xformers.ops.fmha import cutlass
    from transformers import AttentionInterface

    def cutlass_causal(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if attention_mask is not None or query.shape[2] != key.shape[2]:
            raise ValueError("Only unpadded, full-sequence attention is supported")
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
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

    AttentionInterface.register("windows_cutlass_causal", cutlass_causal)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="windows_cutlass_causal",
        device_map={"": rank},
        low_cpu_mem_usage=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.resume:
        model = PeftModel.from_pretrained(base, args.resume, is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules="all-linear",
            ),
        )
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    if count != EXPECTED_LORA_PARAMETERS:
        raise ValueError(f"Unexpected trainable parameter count: {count}")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    return model, parameters


def example_loss(model, store, index, rank):
    input_ids, prompt_len = store.get(index, rank)
    completion_len = input_ids.shape[1] - prompt_len
    output = model(input_ids=input_ids, logits_to_keep=completion_len + 1)
    logits = output.logits[:, :-1, :].reshape(-1, output.logits.shape[-1]).float()
    targets = input_ids[:, prompt_len:].reshape(-1)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    return loss, completion_len, input_ids.shape[1]


def learning_rate(args, step, total_steps):
    warmup = max(1, math.ceil(total_steps * args.warmup_ratio))
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def log_json(path, record):
    with Path(path).open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True), flush=True)


def evaluate(model, val, indices, rank):
    model.eval()
    nll, answer_tokens, examples = 0.0, 0, 0
    with torch.no_grad():
        for index in indices[rank::4]:
            loss, completion_len, _ = example_loss(model, val, index, rank)
            if not math.isfinite(float(loss.item())):
                raise ValueError(f"Non-finite validation loss on {val.metadata[index]['id']}")
            nll += float(loss.item()) * completion_len
            answer_tokens += completion_len
            examples += 1
    model.train()
    return nll, answer_tokens, examples


def checkpoint(model, optimizer, args, next_step, manifest_sha, rank, barrier):
    temporary = args.output / f".checkpoint-step{next_step:06d}.tmp"
    final = args.output / f"checkpoint-step{next_step:06d}"
    if rank == 0:
        if final.exists():
            raise FileExistsError(f"Checkpoint already exists at step {next_step}")
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir()
        model.save_pretrained(temporary)
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        (temporary / "trainer_state.json").write_text(
            json.dumps(
                {
                    "next_step": next_step,
                    "seed": args.seed,
                    "manifest_sha256": manifest_sha,
                    "world_size": 4,
                    "lr": args.lr,
                    "warmup_ratio": args.warmup_ratio,
                    "epochs": args.epochs,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    barrier.wait(timeout=600)
    torch.save(
        {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(rank)},
        temporary / f"rng-rank{rank}.pt",
    )
    barrier.wait(timeout=600)
    if rank == 0:
        temporary.rename(final)
    barrier.wait(timeout=600)
    return final


def worker(rank, args, shared_grads, average_grad, metrics, eval_metrics, control, barrier, manifest_sha):
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    train = TokenStore(args.data / "train")
    val = TokenStore(args.data / "val")
    steps_per_epoch = math.ceil(len(train) / 4)
    total_steps = steps_per_epoch * args.epochs
    val_indices = select_val_indices(val.metadata, min(args.eval_samples, len(val)), args.seed)
    model, parameters = build_model(args, rank)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    start_step = 0
    if args.resume:
        state = json.loads((args.resume / "trainer_state.json").read_text(encoding="utf-8"))
        if state["manifest_sha256"] != manifest_sha or state["world_size"] != 4:
            raise ValueError("Checkpoint data or world size does not match")
        if any(state[key] != getattr(args, key) for key in ("seed", "warmup_ratio", "epochs")):
            raise ValueError("Checkpoint hyperparameters do not match")
        if state["lr"] != args.lr and not args.allow_lr_change:
            raise ValueError("Checkpoint learning rate differs; pass --allow-lr-change to resume with a lower rate")
        start_step = state["next_step"]
        optimizer.load_state_dict(torch.load(args.resume / "optimizer.pt", map_location=f"cuda:{rank}", weights_only=True))
        rng = torch.load(args.resume / f"rng-rank{rank}.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"], rank)
    if rank == 0:
        log_json(args.output / "history.jsonl", {"event": "start", "start_step": start_step, "total_steps": total_steps, "train_examples": len(train), "val_examples": len(val), "world_size": 4, "lr": args.lr, "max_grad_norm": args.max_grad_norm, "resume": str(args.resume) if args.resume else None})
    barrier.wait(timeout=600)

    def run_validation(step):
        nll, count, examples = evaluate(model, val, val_indices, rank)
        eval_metrics[rank, 0] = nll
        eval_metrics[rank, 1] = count
        eval_metrics[rank, 2] = examples
        barrier.wait(timeout=600)
        if rank == 0:
            total = eval_metrics.sum(dim=0)
            log_json(args.output / "history.jsonl", {"event": "validation", "step": step, "examples": int(total[2]), "answer_tokens": int(total[1]), "token_nll": round(float(total[0] / total[1]), 6)})
        barrier.wait(timeout=600)

    if args.eval_before_train:
        run_validation(start_step)

    max_step = min(total_steps, args.max_steps) if args.max_steps else total_steps
    current_epoch, ordering = None, None
    nonfinite_steps = 0
    for step in range(start_step, max_step):
        epoch = step // steps_per_epoch
        if epoch != current_epoch:
            ordering = np.random.default_rng(args.seed + epoch).permutation(len(train))
            current_epoch = epoch
        position = (step % steps_per_epoch) * 4 + rank
        active_workers = min(4, len(train) - (step % steps_per_epoch) * 4)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(args, step, total_steps)
        started = time.monotonic()
        if position < len(train):
            index = int(ordering[position])
            loss, completion_len, total_tokens = example_loss(model, train, index, rank)
            loss_value = float(loss.item())
            if math.isfinite(loss_value):
                loss.backward()
                flat = torch.cat([p.grad.detach().float().reshape(-1).cpu() for p in parameters])
                grads_finite = bool(torch.isfinite(flat).all().item())
                shared_grads[rank].copy_(flat) if grads_finite else shared_grads[rank].zero_()
                del flat
            else:
                grads_finite = False
                shared_grads[rank].zero_()
            del loss
            metrics[rank, 0] = loss_value
            metrics[rank, 1] = total_tokens
            metrics[rank, 2] = completion_len
            metrics[rank, 3] = index
            metrics[rank, 4] = 1.0 if grads_finite else 0.0
        else:
            shared_grads[rank].zero_()
            metrics[rank].zero_()
            metrics[rank, 4] = 1.0
        barrier.wait(timeout=600)
        if rank == 0:
            bad = any(
                not math.isfinite(float(metrics[r, 0])) or metrics[r, 4] != 1.0
                for r in range(active_workers)
            )
            control[0] = 1.0 if bad else 0.0
            control[1] = float("nan") if bad else 0.0
            if not bad:
                torch.sum(shared_grads, dim=0, out=average_grad)
                average_grad.div_(active_workers)
                norm = float(torch.linalg.vector_norm(average_grad).item())
                control[1] = norm
                if not math.isfinite(norm):
                    control[0] = 1.0
                elif norm > args.max_grad_norm:
                    average_grad.mul_(args.max_grad_norm / norm)
        barrier.wait(timeout=600)
        skipped = bool(control[0].item())
        if not skipped:
            offset = 0
            for parameter in parameters:
                end = offset + parameter.numel()
                new_grad = average_grad[offset:end].view(parameter.shape).to(device=parameter.device, dtype=parameter.dtype)
                if parameter.grad is None:
                    parameter.grad = new_grad
                else:
                    parameter.grad.copy_(new_grad)
                offset = end
            optimizer.step()
        else:
            nonfinite_steps += 1
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(rank)
        barrier.wait(timeout=600)
        if rank == 0:
            if skipped:
                log_json(args.output / "history.jsonl", {"event": "nonfinite_skip", "step": step + 1, "records": [train.metadata[int(metrics[r, 3])]["id"] for r in range(active_workers)], "losses": [str(float(metrics[r, 0])) for r in range(active_workers)], "grad_finite": [bool(metrics[r, 4]) for r in range(active_workers)], "grad_norm": str(float(control[1])), "skips_total": nonfinite_steps})
            elif (step + 1) % args.log_every == 0 or step == start_step:
                log_json(args.output / "history.jsonl", {"event": "train", "step": step + 1, "epoch": epoch + 1, "examples": active_workers, "mean_loss": round(float(metrics[:, 0].sum() / active_workers), 6), "grad_norm": round(float(control[1]), 6), "tokens": int(metrics[:, 1].sum()), "lr": optimizer.param_groups[0]["lr"], "step_seconds": round(time.monotonic() - started, 2)})
        if nonfinite_steps >= args.max_nonfinite_steps:
            raise RuntimeError(f"Stopped after {nonfinite_steps} non-finite training steps")
        if (step + 1) % args.eval_every == 0 or step + 1 == max_step:
            run_validation(step + 1)
        if (step + 1) % args.save_every == 0 or step + 1 == max_step:
            location = checkpoint(model, optimizer, args, step + 1, manifest_sha, rank, barrier)
            if rank == 0:
                log_json(args.output / "history.jsonl", {"event": "checkpoint", "step": step + 1, "path": str(location)})
    if rank == 0:
        log_json(args.output / "history.jsonl", {"event": "finished", "step": max_step})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("D:/Projects/AirTrafficLLM/processed/raw_16k"))
    parser.add_argument("--model", default="D:/Models/Llama-3.1-8B-Instruct")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--allow-lr-change", action="store_true")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-nonfinite-steps", type=int, default=5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--eval-before-train", action="store_true")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    if torch.cuda.device_count() < 4:
        raise RuntimeError("Four visible CUDA GPUs are required")
    manifest_path = args.data / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["max_length"] != 16384 or manifest["model"] != args.model:
        raise ValueError("Prepared data settings do not match this trainer")
    if "test" not in manifest["splits"] or manifest["splits"]["test"]["count"] == 0:
        raise ValueError("Prepared data must include an untouched test split")
    if args.resume and not args.resume.exists():
        raise FileNotFoundError(args.resume)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "history.jsonl").exists() and not args.resume:
        raise FileExistsError("Output already contains a run; use --resume or a new output directory")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    shared_grads = torch.empty((4, EXPECTED_LORA_PARAMETERS), dtype=torch.float32).share_memory_()
    average_grad = torch.empty(EXPECTED_LORA_PARAMETERS, dtype=torch.float32).share_memory_()
    metrics = torch.zeros((4, 5), dtype=torch.float64).share_memory_()
    eval_metrics = torch.zeros((4, 3), dtype=torch.float64).share_memory_()
    control = torch.zeros(2, dtype=torch.float64).share_memory_()
    barrier = mp.get_context("spawn").Barrier(4)
    mp.spawn(worker, args=(args, shared_grads, average_grad, metrics, eval_metrics, control, barrier, manifest_sha), nprocs=4, join=True)


if __name__ == "__main__":
    main()
