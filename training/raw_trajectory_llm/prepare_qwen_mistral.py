"""Tokenize the common raw-table splits for Qwen3-8B or Mistral-7B-Instruct-v0.3.

From the repository root, run training/raw_trajectory_llm/export_internal_split.py
once with the Git LFS data present, then for example

    python training/raw_trajectory_llm/prepare_qwen_mistral.py --family qwen3 --model /models/Qwen3-8B --output processed/qwen3_raw

Use --family mistral and a separate output directory for Mistral. The original
16,384-token Llama exclusion list defines the cohort. The 32,768-token bound
here checks each model's own tokens without dropping or truncating any QA.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

SPLIT_COUNTS = {"train": 16107, "val": 1631, "test": 1613}
MAX_LENGTH = 32768
RAW_SPLITS = Path("aug_teacher_20k/internal_split_raw16k")


def normalize_prompt(messages):
    copied = [dict(m) for m in messages]
    if copied and copied[0]["role"] == "system":
        instruction = copied.pop(0)["content"]
        if not copied or copied[0]["role"] != "user":
            raise ValueError("Expected user message after system instruction")
        copied[0]["content"] = instruction + "\n\n" + copied[0]["content"]
    if len(copied) != 1 or copied[0]["role"] != "user":
        raise ValueError("Expected one air-traffic user prompt")
    return copied


def ids(value):
    if hasattr(value, "ids"):
        return list(value.ids)
    if hasattr(value, "keys"):
        return ids(value["input_ids"])
    if value and isinstance(value[0], list):
        return value[0]
    return list(value)


def encode(tokenizer, family, row, *, complete=False):
    """Use the same chat template for the training prefix and generation."""
    messages = row["prompt"]
    options = {}
    if family == "mistral":
        messages = normalize_prompt(messages)
    elif family == "qwen3":
        options["enable_thinking"] = False
    else:
        raise ValueError(f"Unsupported model family {family}")
    if complete:
        messages = messages + row["completion"]
    return ids(
        tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=not complete, **options
        )
    )


def prepare_split(tokenizer, family, source, folder, seen_ids, seen_scenes):
    """Stream tokens to the same memory-mapped files used by the Llama trainer."""
    folder.mkdir()
    offsets, prompts, scenes = [0], [], set()
    digest = hashlib.sha256()
    with (
        source.open("rb") as src,
        (folder / "tokens.bin").open("wb") as tokens,
        (folder / "meta.jsonl").open("w", encoding="utf-8") as metadata,
    ):
        for line in src:
            digest.update(line)
            row = json.loads(line)
            if row["id"] in seen_ids:
                raise ValueError(f"Duplicate QA ID {row['id']}")
            if row["scene_id"] in seen_scenes:
                raise ValueError(f"Scene appears in multiple splits: {row['scene_id']}")
            seen_ids.add(row["id"])
            scenes.add(row["scene_id"])
            prompt = encode(tokenizer, family, row)
            full = encode(tokenizer, family, row, complete=True)
            if full[: len(prompt)] != prompt or not 0 < len(prompt) < len(full) <= MAX_LENGTH:
                raise ValueError(f"Invalid answer boundary or context length: {row['id']}, {len(full)}")
            np.asarray(full, dtype="<i4").tofile(tokens)
            offsets.append(offsets[-1] + len(full))
            prompts.append(len(prompt))
            meta = {k: row[k] for k in ("id", "scene_id", "type", "bucket", "future", "value")}
            metadata.write(json.dumps(meta) + "\n")
    if not prompts:
        raise ValueError(f"Empty split: {source}")
    seen_scenes.update(scenes)
    np.save(folder / "offsets.npy", np.asarray(offsets, dtype="<i8"))
    np.save(folder / "prompt_lengths.npy", np.asarray(prompts, dtype="<i4"))
    return {"count": len(prompts), "max_tokens": int(np.diff(offsets).max())}, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--family", choices=["qwen3", "mistral"], required=True)
    parser.add_argument("--model", required=True, help="Local base model directory")
    parser.add_argument("--source", type=Path, default=RAW_SPLITS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    report = {"model": args.model, "max_length": MAX_LENGTH, "splits": {}, "source_sha256": {}}
    if args.family == "qwen3":
        probe = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Check"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not probe.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Qwen3 tokenizer did not disable thinking")
        report["enable_thinking"] = False
    else:
        report.update(model_family="mistral", system_instruction_folded_into_user=True)

    seen_ids, seen_scenes = set(), set()
    args.output.mkdir(parents=True)
    for split, count in SPLIT_COUNTS.items():
        info, digest = prepare_split(
            tokenizer,
            args.family,
            args.source / f"raw_{split}.jsonl",
            args.output / split,
            seen_ids,
            seen_scenes,
        )
        if info["count"] != count:
            raise ValueError(f"Expected {count} examples in {split}, got {info['count']}")
        report["splits"][split] = info
        report["source_sha256"][split] = digest
        print(json.dumps({split: info}), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
