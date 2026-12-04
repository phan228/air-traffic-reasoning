import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    required = {"id", "scene_id", "prompt", "completion"}
    for i, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"{path}: row {i} missing fields {missing}")

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate QA IDs found")

    return rows


def to_ds(rows):
    # Only prompt and completion are used for training.
    # In particular, the structured "value" field is excluded.
    return Dataset.from_list([
        {"prompt": r["prompt"], "completion": r["completion"]}
        for r in rows
    ])


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--train_data",
        default="splits/summary_train.jsonl"
    )
    ap.add_argument(
        "--val_data",
        default="splits/summary_val.jsonl"
    )
    ap.add_argument(
        "--model",
        default="meta-llama/Llama-3.1-8B-Instruct"
    )
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out", default="out/llama_summary_matched")
    ap.add_argument("--seed", type=int, default=42)

    # "latest" automatically resumes from the most recent checkpoint.
    # Use "none" to explicitly start from scratch.
    ap.add_argument(
        "--resume_from_checkpoint",
        default="latest"
    )

    args = ap.parse_args()

    print(f"Training file: {args.train_data}")
    print(f"Validation file: {args.val_data}")
    print(f"Output directory: {args.out}")

    train = load_jsonl(args.train_data)
    dev = load_jsonl(args.val_data)

    train_ids = {r["id"] for r in train}
    dev_ids = {r["id"] for r in dev}
    assert not (train_ids & dev_ids), "QA ID overlap between train and validation"

    train_scenes = {r["scene_id"] for r in train}
    dev_scenes = {r["scene_id"] for r in dev}
    assert not (train_scenes & dev_scenes), "Scene overlap between train and validation"

    print(f"train={len(train)} val={len(dev)}")
    print(f"train scenes={len(train_scenes)} val scenes={len(dev_scenes)}")

    tok = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa"
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        task_type="CAUSAL_LM",
    )

    cfg = SFTConfig(
        output_dir=args.out,
        max_length=args.max_len,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_steps=121,
        bf16=True,
        fp16=False,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        report_to="none",
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=to_ds(train),
        eval_dataset=to_ds(dev),
        processing_class=tok,
        peft_config=lora,
    )

    resume = None
    if args.resume_from_checkpoint == "latest":
        if os.path.isdir(args.out):
            resume = get_last_checkpoint(args.out)
    elif args.resume_from_checkpoint.lower() != "none":
        resume = args.resume_from_checkpoint

    if resume:
        print(f"Resuming from checkpoint: {resume}")
    else:
        print("Starting training from scratch.")

    print(
        f"GPU mem before train: "
        f"{torch.cuda.memory_allocated() / 1e9:.1f} GB"
    )

    trainer.train(resume_from_checkpoint=resume)

    print(
        f"Peak GPU mem: "
        f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
    )

    trainer.save_model(args.out)
    print(f"Final model saved to {args.out}")


if __name__ == "__main__":
    main()
