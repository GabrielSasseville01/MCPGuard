#!/bin/bash
#SBATCH --job-name=qwen3-8b-grpo
#SBATCH --account=rrg-bengioy-ad_gpu
#SBATCH --output=logs/qwen3-8b-grpo-%j.out
#SBATCH --error=logs/qwen3-8b-grpo-%j.err
#SBATCH --time=02:59:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=gpubase_bygpu_b2
#SBATCH --gres=gpu:h100:4
#SBATCH --nodes=1
#SBATCH --exclude=g7,g26,g37

# Qwen3-8B GRPO Training — thin wrapper around the main SLURM script.
# Only overrides: model path, run name, checkpoint path.

export MODEL_PATH="Qwen/Qwen3-8B"
export RUN_NAME="swesmith_grpo_qwen3_8b_4gpu"
export SWESMITH_CKPT_PATH="$SCRATCH/ckpts/swesmith_grpo_qwen3_8b"

# Override LoRA rank for Qwen3-8B (checkpoint saved with rank 32,
# while the shared retry overrides use rank 64 for the 7B model).
export QWEN_LORA_RANK=32
export QWEN_LORA_ALPHA=64

# Run the main script body (everything after the #SBATCH headers).
# We use bash (not source) so exit codes propagate correctly.
exec bash scripts/run_swesmith_grpo.slurm
