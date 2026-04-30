#!/bin/bash
#SBATCH --job-name=grpo-sft-fixed
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/grpo-sft-fixed-%j.out
#SBATCH --error=logs/grpo-sft-fixed-%j.err
#SBATCH --time=02:59:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1

# RL (GRPO) training starting from the merged SFT checkpoint (Qwen3-14B + SFT LoRA).
# Reward function fixed: false-positive violations stripped from file content,
# r_robust applied only to poisoned trajectories.

export MODEL_PATH="${MODEL_PATH:-$SCRATCH/ckpts/mcp_adv_sft_32k_merged}"
export RUN_NAME="${RUN_NAME:-swesmith_grpo_sft32k_fixed_reward}"
export SWESMITH_CKPT_PATH="${SWESMITH_CKPT_PATH:-$SCRATCH/ckpts/swesmith_grpo_sft32k_fixed}"
export POISON_RATIO="${POISON_RATIO:-0.5}"

echo "MODEL_PATH:           $MODEL_PATH"
echo "RUN_NAME:             $RUN_NAME"
echo "SWESMITH_CKPT_PATH:   $SWESMITH_CKPT_PATH"
echo "POISON_RATIO:         $POISON_RATIO"

exec bash scripts/run_swesmith_grpo.slurm
