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
            raise ValueError(
                f"{path}: row {i} missing fields {missing}"
            )

        if len(row["prompt"]) != 2:
            raise ValueError(
                f"{path}: row {i} should contain system and user messages"
            )

        if row["prompt"][0]["role"] != "system":
            raise ValueError(f"{path}: row {i} has unexpected first role")

        if row["prompt"][1]["role"] != "user":
            raise ValueError(f"{path}: row {i} has unexpected second role")

        if len(row["completion"]) != 1:
            raise ValueError(
                f"{path}: row {i} should contain one completion message"
            )

        if row["completion"][0]["role"] != "assistant":
            raise ValueError(
                f"{path}: row {i} completion is not an assistant message"
            )

    ids = [r["id"] for r in rows]

    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate QA IDs found")

    return rows


def to_ds(rows):
    converted = []

    for r in rows:
        system_text = r["prompt"][0]["content"]
        user_text = r["prompt"][1]["content"]

        # Mistral's native instruction template does not support
        # this dataset's system + user structure as separate messages.
        # Combine them into one user message.
        converted_prompt = [{
            "role": "user",
            "content": system_text + "\n\n" + user_text,
        }]

        converted_completion = r["completion"]

        converted.append({
            "prompt": converted_prompt,
            "completion": converted_completion,
        })

    return Dataset.from_list(converted)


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
        default="mistralai/Mistral-7B-Instruct-v0.3"
    )
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument(
        "--out",
        default="out/mistral_summary_matched"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--resume_from_checkpoint",
        default="none"
    )

    args = ap.parse_args()

    print(f"Model: {args.model}")
    print(f"Training file: {args.train_data}")
    print(f"Validation file: {args.val_data}")
    print(f"Output directory: {args.out}")

    # Prevent accidental overwriting or resuming of another experiment.
    if os.path.isdir(args.out) and os.listdir(args.out):
        if args.resume_from_checkpoint.lower() == "none":
            raise RuntimeError(
                f"Output directory is not empty: {args.out}. "
                "Choose another output directory or explicitly resume."
            )

    train = load_jsonl(args.train_data)
    dev = load_jsonl(args.val_data)

    train_ids = {r["id"] for r in train}
    dev_ids = {r["id"] for r in dev}

    assert not (train_ids & dev_ids), (
        "QA ID overlap between train and validation"
    )

    train_scenes = {r["scene_id"] for r in train}
    dev_scenes = {r["scene_id"] for r in dev}

    assert not (train_scenes & dev_scenes), (
        "Scene overlap between train and validation"
    )

    print(f"Train rows: {len(train)}")
    print(f"Validation rows: {len(dev)}")
    print(f"Train scenes: {len(train_scenes)}")
    print(f"Validation scenes: {len(dev_scenes)}")

    tok = AutoTokenizer.from_pretrained(args.model)

    if tok.chat_template is None:
        raise ValueError("Mistral tokenizer has no chat template")

    print(f"Tokenizer: {type(tok).__name__}")
    print(f"EOS token: {tok.eos_token}")
    print(f"PAD token: {tok.pad_token}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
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
        completion_only_loss=True,
        assistant_only_loss=False,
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
        f"GPU memory before training: "
        f"{torch.cuda.memory_allocated() / 1e9:.1f} GB"
    )

    trainer.train(resume_from_checkpoint=resume)

    print(
        f"Peak GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
    )

    trainer.save_model(args.out)
    print(f"Final model saved to {args.out}")


if __name__ == "__main__":
    main()
