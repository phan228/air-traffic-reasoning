"""Add Seokbin's observed nearest-neighbor block to the existing raw val/test split.

This deliberately does not rebuild the split or touch training records. Run from the
repository root after the internal split has been exported.
"""

import argparse
import json
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from trajectory_llm.geometry.neighbors import convert_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Existing internal_split_raw16k folder")
    parser.add_argument(
        "--out", type=Path, required=True, help="New folder for geometry-augmented raw val/test JSONL"
    )
    args = parser.parse_args()
    if args.src.resolve() == args.out.resolve():
        parser.error("--src and --out must differ")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    for split in ("val", "test"):
        path = args.src / f"raw_{split}.jsonl"
        if not path.is_file():
            parser.error(f"missing split file: {path}")

    args.out.mkdir(parents=True)
    counts = {}
    for split in ("val", "test"):
        source = args.src / f"raw_{split}.jsonl"
        convert_split(source, [source], args.out)
        with source.open(encoding="utf-8") as f:
            counts[split] = sum(1 for _ in f)
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "source": str(args.src),
                "geometry": "observed nearest aircraft now, trajectory_llm.geometry.neighbors",
                "splits": counts,
                "note": "Only prompts changed. IDs, questions, answers, values, and order were preserved.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
