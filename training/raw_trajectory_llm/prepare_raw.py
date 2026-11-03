"""Tokenize raw QA and create a leakage-safe day-level validation split."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def ids(tokenizer, messages, **kwargs):
    result = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, **kwargs
    )["input_ids"]
    return result[0] if result and isinstance(result[0], list) else result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("D:/Projects/AirTrafficLLM/Dataset/aug_teacher_20k/raw.jsonl"))
    parser.add_argument("--model", default="D:/Models/Llama-3.1-8B-Instruct")
    parser.add_argument("--output", type=Path, default=Path("D:/Projects/AirTrafficLLM/processed/raw_16k"))
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--val-days", nargs="+", default=["2026-08-12", "2026-08-25"])
    parser.add_argument("--test-days", nargs="+", default=["2026-08-06", "2026-08-20"])
    parser.add_argument("--limit-records", type=int)
    args = parser.parse_args()

    if set(args.val_days) & set(args.test_days):
        raise ValueError("Validation and test days must be disjoint")

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    outputs = {}
    for split in ("train", "val", "test"):
        folder = args.output / split
        folder.mkdir()
        outputs[split] = {
            "folder": folder,
            "tokens": (folder / "tokens.bin").open("wb"),
            "meta": (folder / "meta.jsonl").open("w", encoding="utf-8"),
            "offsets": [0],
            "prompt_lengths": [],
            "lengths": [],
            "days": Counter(),
            "buckets": Counter(),
        }
    skipped = []
    seen = set()
    sha = hashlib.sha256()
    processed = 0
    with args.source.open("rb") as source:
        for raw_line in source:
            sha.update(raw_line)
            if args.limit_records is not None and processed >= args.limit_records:
                break
            row = json.loads(raw_line)
            processed += 1
            if row["id"] in seen:
                raise ValueError(f"Duplicate QA id: {row['id']}")
            seen.add(row["id"])
            prompt = ids(tokenizer, row["prompt"], add_generation_prompt=True)
            full = ids(tokenizer, row["prompt"] + row["completion"])
            if full[: len(prompt)] != prompt:
                raise ValueError(f"Prompt is not a prefix for {row['id']}")
            if len(full) <= len(prompt):
                raise ValueError(f"Missing completion tokens for {row['id']}")
            if len(full) > args.max_length:
                skipped.append({"id": row["id"], "scene_id": row["scene_id"], "tokens": len(full)})
                continue
            day = row["scene_id"][:10]
            split = "val" if day in args.val_days else "test" if day in args.test_days else "train"
            dest = outputs[split]
            np.asarray(full, dtype="<i4").tofile(dest["tokens"])
            dest["offsets"].append(dest["offsets"][-1] + len(full))
            dest["prompt_lengths"].append(len(prompt))
            dest["lengths"].append(len(full))
            dest["days"][day] += 1
            dest["buckets"][row["bucket"]] += 1
            meta = {key: row[key] for key in ("id", "scene_id", "type", "bucket", "future", "value")}
            dest["meta"].write(json.dumps(meta, ensure_ascii=False) + "\n")
            if processed % 2000 == 0:
                print(f"processed={processed}", flush=True)

    report = {
        "source": str(args.source),
        "source_sha256": sha.hexdigest(),
        "model": args.model,
        "max_length": args.max_length,
        "validation_days": args.val_days,
        "test_days": args.test_days,
        "source_records_processed": processed,
        "skipped_over_limit": len(skipped),
        "splits": {},
    }
    for name, dest in outputs.items():
        dest["tokens"].close()
        dest["meta"].close()
        np.save(dest["folder"] / "offsets.npy", np.asarray(dest["offsets"], dtype="<i8"))
        np.save(dest["folder"] / "prompt_lengths.npy", np.asarray(dest["prompt_lengths"], dtype="<i4"))
        lengths = np.asarray(dest["lengths"], dtype="<i4")
        report["splits"][name] = {
            "count": len(lengths),
            "scenes": len({json.loads(line)["scene_id"] for line in (dest["folder"] / "meta.jsonl").open(encoding="utf-8")}),
            "days": dict(sorted(dest["days"].items())),
            "buckets": dict(sorted(dest["buckets"].items())),
            "tokens_total": int(lengths.sum()),
            "median_tokens": int(np.median(lengths)) if len(lengths) else None,
            "max_tokens": int(lengths.max()) if len(lengths) else None,
        }
    (args.output / "skipped_over_limit.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in skipped), encoding="utf-8"
    )
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
