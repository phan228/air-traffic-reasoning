"""Generate and score the Qwen3 and Mistral raw-table baselines on four GPUs.

From the repository root, with the same base model used for training, run

    python evaluation/raw_trajectory_llm/evaluate_qwen_mistral.py --family qwen3 --model /models/Qwen3-8B --training runs/qwen3_raw --output runs/qwen3_eval

For Mistral, set --family mistral and supply its own model, training and output
directories. To evaluate the same adapter with observed geometry as well,
pass --geometry-data pointing to the folder produced by prepare_geometry_eval.py.
Use a separate output directory for each run. The shared extractor defaults to
Qwen2.5-1.5B-Instruct. Pass --extractor to use a local copy.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch.multiprocessing as mp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.raw_trajectory_llm.generation_engine import Generator, batches
from training.raw_trajectory_llm.prepare_qwen_mistral import RAW_SPLITS


def best_adapter(folder):
    """Select the lowest validation token NLL among saved checkpoints."""
    with (folder / "history.jsonl").open(encoding="utf-8") as history:
        events = [json.loads(line) for line in history]
    choices = [
        (event["token_nll"], event["step"])
        for event in events
        if event["event"] == "validation"
        and (folder / f"checkpoint-step{event['step']:06d}" / "trainer_state.json").is_file()
    ]
    if not choices:
        raise ValueError(f"No saved checkpoint with a validation loss in {folder}")
    _, step = min(choices)
    return folder / f"checkpoint-step{step:06d}"


def conditions(args):
    yield "raw", args.data
    if args.geometry_data:
        yield "raw_geometry", args.geometry_data


def generate(gpu, args):
    generator = Generator(args.model, args.adapter, args.family, gpu)
    for condition, folder in conditions(args):
        output = args.output / condition / "predictions"
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"predictions-gpu{gpu}.jsonl"
        with path.open("x", encoding="utf-8") as dest:
            for split in args.splits:
                items = []
                with (folder / f"raw_{split}.jsonl").open(encoding="utf-8") as src:
                    for index, line in enumerate(src):
                        if index % 4 == gpu:
                            items.append(
                                generator.encode(
                                    json.loads(line), index, split, condition == "raw_geometry"
                                )
                            )
                for batch in batches(items, max_batch=2, max_padded_tokens=16000):
                    records, _ = generator.safe_generate(batch)
                    for record in records:
                        dest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    dest.flush()


def score(args):
    """Pair each prediction with its split ID and use the team's task tolerances."""
    for condition, _ in conditions(args):
        root = args.output / condition
        scores = root / "scores"
        scores.mkdir(exist_ok=True)
        for split in args.splits:
            predictions = scores / f"predictions_{split}.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.prepare_predictions",
                    "--pred-dir",
                    root / "predictions",
                    "--split-file",
                    args.data / f"raw_{split}.jsonl",
                    "--split",
                    split,
                    "--out",
                    predictions,
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "evaluation.extract",
                    "--test",
                    args.data / f"summary_{split}.jsonl",
                    "--train",
                    args.data / "summary_train.jsonl",
                    "--pred",
                    predictions,
                    "--out",
                    scores / f"{condition}_{split}",
                    "--model",
                    args.extractor,
                    "--device",
                    "cuda:0",
                    "--tol",
                    "task",
                    "--threads",
                    "4",
                ],
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--family", choices=["qwen3", "mistral"], required=True)
    parser.add_argument("--model", required=True, help="Local base model directory")
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--training", type=Path, help="Run with history.jsonl and checkpoints")
    checkpoint.add_argument("--adapter", type=Path, help="Use this adapter directly")
    parser.add_argument("--data", type=Path, default=RAW_SPLITS)
    parser.add_argument("--geometry-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--extractor", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()
    if args.training:
        args.adapter = best_adapter(args.training)
    args.output.mkdir(parents=True)
    print(f"Evaluating {args.adapter}", flush=True)
    mp.spawn(generate, args=(args,), nprocs=4, join=True)
    score(args)


if __name__ == "__main__":
    main()
