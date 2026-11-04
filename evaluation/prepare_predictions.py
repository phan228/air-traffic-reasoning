"""Convert the four raw-model prediction files to the shared scorer's format."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    expected = [json.loads(line)["id"] for line in args.split_file.open(encoding="utf-8")]
    if len(expected) != len(set(expected)):
        raise ValueError("Duplicate IDs in split file")
    answers = {}
    files = sorted(args.pred_dir.glob("predictions-gpu*.jsonl"))
    if len(files) != 4:
        raise ValueError(f"Expected four GPU prediction files, found {len(files)}")
    for path in files:
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["split"] != args.split:
                continue
            if row["id"] in answers:
                raise ValueError(f"Duplicate prediction: {row['id']}")
            answers[row["id"]] = row["prediction"]
    if set(answers) != set(expected):
        raise ValueError(f"ID mismatch: {len(set(expected) - set(answers))} missing, "
                         f"{len(set(answers) - set(expected))} extra")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as output:
        for qa_id in expected:
            output.write(json.dumps({"id": qa_id, "answer": answers[qa_id]},
                                    ensure_ascii=False) + "\n")
    print(f"Wrote {len(expected)} {args.split} predictions to {args.out}")


if __name__ == "__main__":
    main()
