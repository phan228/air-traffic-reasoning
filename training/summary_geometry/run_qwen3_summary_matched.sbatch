#!/bin/bash -l
#SBATCH --job-name=qwen3-summary
#SBATCH --account=gw1b-class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/qwen3_summary_%j.out
#SBATCH --error=logs/qwen3_summary_%j.err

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

python -u training/summary_geometry/train_qwen3_summary_matched.py \
    --train_data splits/summary_train.jsonl \
    --val_data splits/summary_val.jsonl \
    --model Qwen/Qwen3-8B \
    --max_len 16384 \
    --epochs 1 \
    --lr 5e-5 \
    --out out/qwen3_summary_matched \
    --resume_from_checkpoint none

echo "Training finished: $(date)"
