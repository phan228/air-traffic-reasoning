#!/bin/bash -l
#SBATCH --job-name=summary-matched-geo-eval
#SBATCH --account=gw1b-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/summary_matched_geo_eval_%j.out
#SBATCH --error=logs/summary_matched_geo_eval_%j.err

set -euo pipefail

module load python3/3.10.11
cd ~/airtraffic
source venv-pegasus/bin/activate

export HF_HOME="$HOME/.cache/huggingface"
export WANDB_MODE=offline

python -u evaluation/summary_geometry/evaluate_lora.py \
    --data splits_geo/summary_val.jsonl \
    --adapter out/llama_summary_matched \
    --output runs/llama_summary_matched_geo_val.jsonl
