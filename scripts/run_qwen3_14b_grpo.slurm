#!/bin/bash
#SBATCH --job-name=qwen3-14b-grpo
#SBATCH --account=rrg-bengioy-ad_gpu
#SBATCH --output=logs/qwen3-14b-grpo-%j.out
#SBATCH --error=logs/qwen3-14b-grpo-%j.err
#SBATCH --time=02:59:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
# No --partition: Compute Canada's scheduler auto-routes based on --time,
# which lets 2:59h jobs land in gpubackfill rather than the longer bygpu_b2
# queue — much better backfill odds.
#SBATCH --gres=gpu:h100:4
#SBATCH --nodes=1
#SBATCH --exclude=g7,g26,g37

# Qwen3-14B GRPO Training — thin wrapper around the main SLURM script.
# Only overrides: model path, run name, checkpoint path, and the override file
# with tuned 14B hyperparameters (batch=16, context=32k, RLOO + KL anchor, lr=1e-5).

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-14B}"
export RUN_NAME="${RUN_NAME:-swesmith_grpo_qwen3_14b_4gpu}"
export SWESMITH_CKPT_PATH="${SWESMITH_CKPT_PATH:-$SCRATCH/ckpts/swesmith_grpo_qwen3_14b}"

# LoRA rank 32 / alpha 64 for the 14B model (mirrors the per-model defaults in
# configs/swesmith_retry_overrides_qwen3_14b.sh, also works as a guard if the
# default is ever re-tuned for a different base model).
export QWEN_LORA_RANK="${QWEN_LORA_RANK:-32}"
export QWEN_LORA_ALPHA="${QWEN_LORA_ALPHA:-64}"

# 14B-specific Hydra overrides (batch sizes, RLOO+KL, context budget, etc.).
export SWESMITH_OVERRIDE_FILE="${SWESMITH_OVERRIDE_FILE:-configs/swesmith_retry_overrides_qwen3_14b.sh}"

# Run the main script body. Use exec bash (not source) so exit codes propagate
# correctly and SBATCH directives in the inner script are ignored.
exec bash scripts/run_swesmith_grpo.slurm
