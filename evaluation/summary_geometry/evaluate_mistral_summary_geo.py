import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER_DIR = "out/mistral_summary_matched"
DATA_FILE = "splits_geo/summary_val.jsonl"
OUTPUT_FILE = "runs/mistral_summary_matched_geo_val.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_FILE)
    parser.add_argument("--adapter", default=ADAPTER_DIR)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run on a GPU node.")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    with open(args.data) as f:
        rows = [json.loads(line) for line in f if line.strip()]

    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs in validation data.")

    for i, row in enumerate(rows):
        if len(row["prompt"]) != 2:
            raise ValueError(f"Row {i}: expected system and user messages.")
        if row["prompt"][0]["role"] != "system":
            raise ValueError(f"Row {i}: expected system message first.")
        if row["prompt"][1]["role"] != "user":
            raise ValueError(f"Row {i}: expected user message second.")

    print("Validation examples:", len(rows), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if tokenizer.chat_template is None:
        raise ValueError("Mistral tokenizer has no chat template.")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading Mistral base model in BF16...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    print("Loading fine-tuned adapter...", flush=True)
    model = PeftModel.from_pretrained(
        base_model,
        args.adapter,
        is_trainable=False,
    )
    model.eval()
    model.config.use_cache = True

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed_ids = set()
    if output_path.exists():
        with output_path.open() as f:
            for line in f:
                if line.strip():
                    completed_ids.add(json.loads(line)["id"])

    unknown_ids = completed_ids - set(ids)
    if unknown_ids:
        raise ValueError(
            f"Output contains IDs not in validation data: {len(unknown_ids)}"
        )

    remaining = [r for r in rows if r["id"] not in completed_ids]

    print("Already completed:", len(completed_ids), flush=True)
    print("Remaining:", len(remaining), flush=True)

    with output_path.open("a") as f:
        for i, row in enumerate(remaining, 1):
            system_text = row["prompt"][0]["content"]
            user_text = row["prompt"][1]["content"]

            # Match the exact prompt conversion used during Mistral training.
            messages = [{
                "role": "user",
                "content": system_text + "\n\n" + user_text,
            }]

            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
            ).to("cuda")

            input_length = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            answer = tokenizer.decode(
                output[0][input_length:],
                skip_special_tokens=True,
            ).strip()

            f.write(json.dumps({
                "id": row["id"],
                "answer": answer,
            }) + "\n")
            f.flush()

            if i % 25 == 0 or i == len(remaining):
                print(f"Generated {i}/{len(remaining)}", flush=True)

    with output_path.open() as f:
        final_ids = [
            json.loads(line)["id"]
            for line in f if line.strip()
        ]

    if len(final_ids) != len(set(final_ids)):
        raise ValueError("Duplicate prediction IDs found.")

    if set(final_ids) != set(ids):
        raise ValueError(
            f"Prediction coverage mismatch: {len(final_ids)} predictions "
            f"for {len(ids)} validation examples."
        )

    print("All validation predictions generated:", len(final_ids))
    print("Predictions saved to:", output_path)
    print(
        "Peak GPU memory:",
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "GB",
    )


if __name__ == "__main__":
    main()
