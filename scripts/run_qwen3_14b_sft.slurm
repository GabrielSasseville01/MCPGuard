#!/bin/bash
#SBATCH --job-name=qwen3-14b-sft
#SBATCH --output=logs/qwen3-14b-sft-%j.out
#SBATCH --error=logs/qwen3-14b-sft-%j.err
#SBATCH --time=05:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1
#SBATCH --account=aip-plbacon

# Qwen3-14B SFT Training — thin wrapper around run_sft.slurm.
# Only overrides: model path, checkpoint path.
# 32K context window is set by run_sft.slurm (cutoff_len=32768).

export SFT_MODEL_PATH="Qwen/Qwen3-14B"
export SFT_OUTPUT_DIR="$SCRATCH/ckpts/sft_adversarial_qwen3_14b"

exec bash scripts/run_sft.slurm
