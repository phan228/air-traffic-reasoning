#!/bin/bash -l
#SBATCH --job-name=mistral-summary
#SBATCH --account=gw1b-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/mistral_summary_%j.out
#SBATCH --error=logs/mistral_summary_%j.err

set -euo pipefail

cd "$HOME/airtraffic"

module load python3/3.10.11
source venv-pegasus/bin/activate

export HF_HOME="$HOME/.cache/huggingface"
export WANDB_MODE=offline

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"

nvidia-smi

python -u evaluation/summary_geometry/evaluate_mistral_summary.py \
    --data splits/summary_val.jsonl \
    --adapter out/mistral_summary_matched \
    --output runs/mistral_summary_matched_val.jsonl

echo "Inference finished: $(date)"
