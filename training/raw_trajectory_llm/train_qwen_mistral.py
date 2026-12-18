"""Four-GPU BF16 LoRA on the raw-table splits prepared by prepare_qwen_mistral.py.

Training uses one example per worker, completion-only loss and CPU gradient
averaging. Use the prepared data directory corresponding to each local model.
Run from the repository root. Both examples use activation offload.

Mistral used length grouping and FlashAttention from the first update.

    python training/raw_trajectory_llm/train_qwen_mistral.py --data processed/mistral_raw --output runs/mistral_raw --length-grouping-start-step 0 --eval-before-train

Qwen3 switched from random order and CUTLASS after 200 updates. The second
command keeps the first 800 examples in their original order.

    python training/raw_trajectory_llm/train_qwen_mistral.py --data processed/qwen3_raw --output runs/qwen3_raw --attention-backend cutlass --max-steps 200 --eval-before-train
    python training/raw_trajectory_llm/train_qwen_mistral.py --data processed/qwen3_raw --output runs/qwen3_raw --resume runs/qwen3_raw/checkpoint-step000200 --length-grouping-start-step 200 --eval-before-train
"""

import argparse
import hashlib
import json
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM
from transformers.utils import logging as hf_logging

if __package__:
    from .train_raw_lora import (
        TokenStore,
        evaluate,
        learning_rate,
        log_json,
        select_val_indices,
    )
else:
    from train_raw_lora import (
        TokenStore,
        evaluate,
        learning_rate,
        log_json,
        select_val_indices,
    )

hf_logging.disable_progress_bar()


def training_order(lengths, seed, epoch, switch_step):
    """Group similar lengths without changing the already consumed random prefix."""
    original = np.random.default_rng(seed + epoch).permutation(len(lengths))
    steps_per_epoch = (len(lengths) + 3) // 4
    consumed = max(0, min(len(lengths), (switch_step - epoch * steps_per_epoch) * 4))
    remaining = original[consumed:]
    # Shuffle whole batches, preserving similar lengths within each four-GPU update.
    sorted_remaining = remaining[np.argsort(np.asarray(lengths)[remaining], kind="stable")]
    full = len(sorted_remaining) // 4 * 4
    batches = sorted_remaining[:full].reshape(-1, 4).copy()
    rng = np.random.default_rng(seed + 100000 + epoch)
    rng.shuffle(batches, axis=0)
    order = np.concatenate([original[:consumed], batches.reshape(-1), sorted_remaining[full:]])
    assert np.array_equal(order[:consumed], original[:consumed])
    assert np.array_equal(np.sort(order), np.arange(len(lengths)))
    return order


def expected_parameters(manifest):
    """Match the model-specific formatting and rank-16 adapter dimensions."""
    if (
        manifest.get("model_family") == "mistral"
        and manifest.get("system_instruction_folded_into_user") is True
    ):
        return 41_943_040
    if manifest.get("enable_thinking") is False:
        return 43_646_976
    raise ValueError("Expected a Mistral or non-thinking Qwen3 raw-data manifest")


def build_model(args, rank):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    from transformers import AttentionInterface

    def cutlass_causal(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if attention_mask is not None or query.shape[2] != key.shape[2]:
            raise ValueError("Only unpadded, full-sequence attention is supported")
        import xformers.ops as xops
        from xformers.ops.fmha import cutlass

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
    implementation = "windows_cutlass_causal"
    if args.attention_backend == "flash":
        from flash_attn import flash_attn_func

        def flash_causal(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
            if attention_mask is not None or query.shape[2] != key.shape[2]:
                raise ValueError("Only unpadded full-sequence attention is supported")
            return flash_attn_func(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                dropout_p=dropout,
                softmax_scale=scaling,
                causal=True,
            ), None

        implementation = "windows_fa2_causal"
        AttentionInterface.register(implementation, flash_causal)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=implementation,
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
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    if count != args.expected_parameters:
        raise ValueError(f"Unexpected trainable parameter count: {count}")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    return model, parameters


def example_loss(model, store, index, rank, offload=False):
    input_ids, prompt_len = store.get(index, rank)
    completion_len = input_ids.shape[1] - prompt_len
    context = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
    with context:
        output = model(input_ids=input_ids, logits_to_keep=completion_len + 1)
        logits = output.logits[:, :-1, :].reshape(-1, output.logits.shape[-1]).float()
        targets = input_ids[:, prompt_len:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(logits, targets)
    return loss, completion_len, input_ids.shape[1]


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
                    "offload_activations": args.offload_activations,
                    "length_grouping_start_step": args.length_grouping_start_step,
                    "attention_backend": args.attention_backend,
                },
                indent=2,
            )
            + "\n",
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


def worker(
    rank, args, shared_grads, average_grad, metrics, eval_metrics, control, barrier, manifest_sha
):
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    train = TokenStore(args.data / "train")
    val = TokenStore(args.data / "val")
    steps_per_epoch = math.ceil(len(train) / 4)
    total_steps = steps_per_epoch * args.epochs
    val_indices = select_val_indices(val.metadata, min(args.eval_samples, len(val)), args.seed)
    model, parameters = build_model(args, rank)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    start_step = 0
    if args.resume:
        state = json.loads((args.resume / "trainer_state.json").read_text(encoding="utf-8"))
        if state["manifest_sha256"] != manifest_sha or state["world_size"] != 4:
            raise ValueError("Checkpoint data or world size does not match")
        if any(state[key] != getattr(args, key) for key in ("seed", "warmup_ratio", "epochs")):
            raise ValueError("Checkpoint hyperparameters do not match")
        if state["lr"] != args.lr and not args.allow_lr_change:
            raise ValueError(
                "Checkpoint learning rate differs; pass --allow-lr-change to resume with a lower rate"
            )
        if state.get("offload_activations", False) != args.offload_activations:
            raise ValueError("Checkpoint activation-offload setting differs")
        start_step = state["next_step"]
        previous_grouping = state.get("length_grouping_start_step")
        if previous_grouping is not None and previous_grouping != args.length_grouping_start_step:
            raise ValueError("Checkpoint length-grouping policy differs")
        if (
            previous_grouping is None
            and args.length_grouping_start_step is not None
            and args.length_grouping_start_step != start_step
        ):
            raise ValueError("Length grouping must begin at the resumed checkpoint step")
        optimizer.load_state_dict(
            torch.load(args.resume / "optimizer.pt", map_location=f"cuda:{rank}", weights_only=True)
        )
        rng = torch.load(args.resume / f"rng-rank{rank}.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"], rank)
    if rank == 0:
        log_json(
            args.output / "history.jsonl",
            {
                "event": "start",
                "start_step": start_step,
                "total_steps": total_steps,
                "train_examples": len(train),
                "val_examples": len(val),
                "world_size": 4,
                "lr": args.lr,
                "max_grad_norm": args.max_grad_norm,
                "resume": str(args.resume) if args.resume else None,
                "length_grouping_start_step": args.length_grouping_start_step,
                "attention_backend": args.attention_backend,
            },
        )
    barrier.wait(timeout=600)

    def run_validation(step):
        nll, count, examples = evaluate(model, val, val_indices, rank)
        eval_metrics[rank, 0] = nll
        eval_metrics[rank, 1] = count
        eval_metrics[rank, 2] = examples
        barrier.wait(timeout=600)
        if rank == 0:
            total = eval_metrics.sum(dim=0)
            log_json(
                args.output / "history.jsonl",
                {
                    "event": "validation",
                    "step": step,
                    "examples": int(total[2]),
                    "answer_tokens": int(total[1]),
                    "token_nll": round(float(total[0] / total[1]), 6),
                },
            )
        barrier.wait(timeout=600)

    if args.eval_before_train:
        run_validation(start_step)

    max_step = min(total_steps, args.max_steps) if args.max_steps else total_steps
    current_epoch, ordering = None, None
    nonfinite_steps = 0
    for step in range(start_step, max_step):
        epoch = step // steps_per_epoch
        if epoch != current_epoch:
            ordering = (
                training_order(np.diff(train.offsets), args.seed, epoch, args.length_grouping_start_step)
                if args.length_grouping_start_step is not None
                else np.random.default_rng(args.seed + epoch).permutation(len(train))
            )
            current_epoch = epoch
        position = (step % steps_per_epoch) * 4 + rank
        active_workers = min(4, len(train) - (step % steps_per_epoch) * 4)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(args, step, total_steps)
        started = time.monotonic()
        if position < len(train):
            index = int(ordering[position])
            loss, completion_len, total_tokens = example_loss(
                model, train, index, rank, offload=args.offload_activations
            )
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
                new_grad = (
                    average_grad[offset:end]
                    .view(parameter.shape)
                    .to(device=parameter.device, dtype=parameter.dtype)
                )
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
                log_json(
                    args.output / "history.jsonl",
                    {
                        "event": "nonfinite_skip",
                        "step": step + 1,
                        "records": [
                            train.metadata[int(metrics[r, 3])]["id"] for r in range(active_workers)
                        ],
                        "losses": [str(float(metrics[r, 0])) for r in range(active_workers)],
                        "grad_finite": [bool(metrics[r, 4]) for r in range(active_workers)],
                        "grad_norm": str(float(control[1])),
                        "skips_total": nonfinite_steps,
                    },
                )
            elif (step + 1) % args.log_every == 0 or step == start_step:
                log_json(
                    args.output / "history.jsonl",
                    {
                        "event": "train",
                        "step": step + 1,
                        "epoch": epoch + 1,
                        "examples": active_workers,
                        "mean_loss": round(float(metrics[:, 0].sum() / active_workers), 6),
                        "grad_norm": round(float(control[1]), 6),
                        "tokens": int(metrics[:, 1].sum()),
                        "lr": optimizer.param_groups[0]["lr"],
                        "step_seconds": round(time.monotonic() - started, 2),
                    },
                )
        if nonfinite_steps >= args.max_nonfinite_steps:
            raise RuntimeError(f"Stopped after {nonfinite_steps} non-finite training steps")
        if (step + 1) % args.eval_every == 0 or step + 1 == max_step:
            run_validation(step + 1)
        if (step + 1) % args.save_every == 0 or step + 1 == max_step:
            location = checkpoint(model, optimizer, args, step + 1, manifest_sha, rank, barrier)
            if rank == 0:
                log_json(
                    args.output / "history.jsonl",
                    {"event": "checkpoint", "step": step + 1, "path": str(location)},
                )
    if rank == 0:
        log_json(args.output / "history.jsonl", {"event": "finished", "step": max_step})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", help="Defaults to the tokenizer directory in the data manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--allow-lr-change", action="store_true")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-nonfinite-steps", type=int, default=5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--eval-before-train", action="store_true")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--offload-activations", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--length-grouping-start-step", type=int)
    parser.add_argument("--attention-backend", choices=["cutlass", "flash"], default="flash")
    args = parser.parse_args()
    if torch.cuda.device_count() < 4:
        raise RuntimeError("Four visible CUDA GPUs are required")
    manifest_path = args.data / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    args.expected_parameters = expected_parameters(manifest)
    args.model = args.model or manifest["model"]
    if manifest["max_length"] > 32768 or manifest["model"] != args.model:
        raise ValueError("Prepared data settings do not match this trainer")
    if "test" not in manifest["splits"] or manifest["splits"]["test"]["count"] == 0:
        raise ValueError("Prepared data must include an untouched test split")
    if args.resume and not args.resume.exists():
        raise FileNotFoundError(args.resume)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "history.jsonl").exists() and not args.resume:
        raise FileExistsError("Output already contains a run; use --resume or a new output directory")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    shared_grads = torch.empty((4, args.expected_parameters), dtype=torch.float32).share_memory_()
    average_grad = torch.empty(args.expected_parameters, dtype=torch.float32).share_memory_()
    metrics = torch.zeros((4, 5), dtype=torch.float64).share_memory_()
    eval_metrics = torch.zeros((4, 3), dtype=torch.float64).share_memory_()
    control = torch.zeros(2, dtype=torch.float64).share_memory_()
    barrier = mp.get_context("spawn").Barrier(4)
    mp.spawn(
        worker,
        args=(args, shared_grads, average_grad, metrics, eval_metrics, control, barrier, manifest_sha),
        nprocs=4,
        join=True,
    )


if __name__ == "__main__":
    main()
