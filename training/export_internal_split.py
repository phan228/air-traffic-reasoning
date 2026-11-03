"""Export the existing raw 16k split as shareable prompt-completion JSONL."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "aug_teacher_20k"
if not SOURCE.exists():
    SOURCE = ROOT / "Dataset" / "aug_teacher_20k"
OUTPUT = SOURCE / "internal_split_raw16k"
MANIFEST = json.loads((ROOT / "training" / "raw_16k_manifest.json").read_text())
SKIPPED = {
    json.loads(line)["id"]
    for line in (ROOT / "training" / "skipped_over_limit.jsonl").open()
}


def export_format(fmt):
    source = SOURCE / f"{fmt}.jsonl"
    digest = hashlib.sha256()
    counts = {split: 0 for split in ("train", "val", "test")}
    paths = {split: OUTPUT / f"{fmt}_{split}.jsonl" for split in counts}
    files = {split: path.open("wb") for split, path in paths.items()}
    try:
        with source.open("rb") as src:
            for line in src:
                digest.update(line)
                row = json.loads(line)
                if row["id"] in SKIPPED:
                    continue
                day = row["scene_id"][:10]
                split = (
                    "val" if day in MANIFEST["validation_days"]
                    else "test" if day in MANIFEST["test_days"]
                    else "train"
                )
                files[split].write(line)
                counts[split] += 1
    finally:
        for file in files.values():
            file.close()
    if fmt == "raw" and digest.hexdigest() != MANIFEST["source_sha256"]:
        raise ValueError("Raw source differs from the source used for training")
    expected = {split: info["count"] for split, info in MANIFEST["splits"].items()}
    if counts != expected:
        raise ValueError(f"Split counts differ: {counts} != {expected}")
    return digest.hexdigest(), counts


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir()
    hashes = {}
    for fmt in ("raw", "summary"):
        hashes[fmt], _ = export_format(fmt)
    (OUTPUT / "manifest.json").write_text(
        json.dumps({
            "source_sha256": hashes,
            "max_length": MANIFEST["max_length"],
            "validation_days": MANIFEST["validation_days"],
            "test_days": MANIFEST["test_days"],
            "skipped_raw_over_limit": len(SKIPPED),
            "splits": {name: {"count": info["count"], "scenes": info["scenes"]}
                       for name, info in MANIFEST["splits"].items()},
            "note": "Summary uses the same QA IDs and exclusions as raw for paired comparison."
        }, indent=2) + "\n"
    )
    (OUTPUT / "README.md").write_text(
        "# Internal split of aug_teacher_20k\n\n"
        "The raw and summary files contain the same QA IDs in the same order within each split. "
        "They are regular prompt-completion JSONL and preserve all original fields.\n\n"
        "Train: 16,107 QA; validation: 1,631 QA; test: 1,613 QA. "
        "The splits are by whole day, with no scene overlap. Validation uses August 12 and 25; "
        "test uses August 6 and 20, 2026. All other supplied days are train.\n\n"
        "The 191 QA pairs whose raw Llama-3.1-8B-Instruct prompt plus completion exceeds "
        "16,384 tokens were excluded from both formats. See `manifest.json`.\n\n"
        "These validation and test sets are internal splits of the 24 supplied training days. "
        "The separate official validation and test days described in the source README are "
        "not included in this dataset.\n"
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
