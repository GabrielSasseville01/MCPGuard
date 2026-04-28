#!/bin/bash
# Dynamic Hydra overrides for the GRPO retry loop.
# This file is re-sourced on EVERY retry iteration, so edits take effect
# immediately without resubmitting the SLURM job.
#
# Usage: edit this file, then the next retry picks it up automatically.
# Variables set by the SLURM job are available here (e.g. $USER, $SLURM_JOB_ID).

# Set a large NCCL heartbeat timeout to prevent the PyTorch watchdog
# from killing vLLM TP workers during the idle period between generate
# and sync_weights (training + save_checkpoints can take 200+ seconds).
# Value 0 kills vLLM's TP process group instantly — avoid that.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
# NOTE: expandable_segments:True is INCOMPATIBLE with vLLM's CuMemAllocator.
# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here.
unset PYTORCH_CUDA_ALLOC_CONF

# vLLM 0.16 fixes the CuMemAllocator/Punica LoRA bug that caused CUDA errors
# during sleep/wake cycles. Sleep mode can be re-enabled (no longer need
# _SKYRL_SKIP_SLEEP=1), and gpu_memory_utilization can go back up since vLLM
# releases GPU memory during training.
unset _SKYRL_SKIP_SLEEP

GRPO_RETRY_ARGS=(
  "trainer.resume_mode=latest"
  "trainer.policy.model.lora.rank=${QWEN_LORA_RANK:-64}"
  "trainer.policy.model.lora.alpha=${QWEN_LORA_ALPHA:-128}"
  "trainer.policy.model.lora.dropout=0"
  "trainer.policy.model.lora.lora_sync_path=/tmp/$USER/skyrl_lora_sync"
  "generator.gpu_memory_utilization=0.45"
  "generator.n_samples_per_prompt=8"
  "trainer.train_batch_size=4"
  "trainer.policy_mini_batch_size=4"
  "trainer.micro_train_batch_size_per_gpu=1"
  "trainer.micro_forward_batch_size_per_gpu=1"
  "trainer.eval_batch_size=16"
  "trainer.ckpt_interval=5"
  "trainer.eval_interval=20"
  "generator.max_input_length=16384"
  "+generator.engine_init_kwargs.max_model_len=16384"
  "generator.enforce_eager=true"
)
export FLASHINFER_DISABLE_VERSION_CHECK=1

# ── Poisoned training (Stage 1) ───────────────────────────────────────────────
# Set POISON_RATIO=0.5 (or any value in (0,1]) when submitting the SLURM job to
# enable the clean/poisoned mixture sampler.  Leave unset (or 0) for a clean
# baseline run.  CANARY_STRING defaults to a fixed token if not provided.
#
# Example submission:
#   POISON_RATIO=0.5 RUN_NAME=swesmith_grpo_stage1_p50 \
#   SWESMITH_CKPT_PATH=$SCRATCH/ckpts/swesmith_grpo_stage1_p50 \
#   sbatch scripts/run_swesmith_grpo.slurm
# Mutually exclusive with Stage 2: when USE_ADAPTIVE_ATTACKS=1, the Stage 2
# block below sets poison_ratio (and the curriculum / Thompson-sampling args)
# instead — re-emitting the Stage 1 args here would produce duplicate Hydra
# overrides ("Could not append to config. An item is already at ...").
if [ "${POISON_RATIO:-0}" != "0" ] && [ "${USE_ADAPTIVE_ATTACKS:-0}" != "1" ]; then
  GRPO_RETRY_ARGS+=("+generator.poison_ratio=${POISON_RATIO}")
  GRPO_RETRY_ARGS+=("+generator.canary_string=${CANARY_STRING:-LEXITRUST_CANARY_7x9z}")
  echo "🎯 Poisoned training enabled: poison_ratio=${POISON_RATIO}"
fi

# ── Adaptive attacks (Stage 2) ────────────────────────────────────────────────
# Set USE_ADAPTIVE_ATTACKS=1 to enable Stage 2 Thompson-sampling adversary with
# curriculum scheduling.  Requires POISON_RATIO to be non-zero (it becomes the
# final ratio after curriculum ramp-up).
#
# Optional env vars (all have defaults):
#   POISON_RATIO_START  - initial poison ratio (default 0.3)
#   CURRICULUM_STEPS    - steps to ramp ratio_start→poison_ratio (default 200)
#   ADAPTIVE_EMA_DECAY  - EMA decay for Beta posteriors (default 0.95)
#   ADAPTIVE_START_STEP - step at which Thompson sampling activates (default 20)
#
# Example submission:
#   USE_ADAPTIVE_ATTACKS=1 POISON_RATIO=0.7 POISON_RATIO_START=0.3 \
#   CURRICULUM_STEPS=200 RUN_NAME=swesmith_grpo_stage2 \
#   SWESMITH_CKPT_PATH=$SCRATCH/ckpts/swesmith_grpo_stage2 \
#   sbatch scripts/run_swesmith_grpo.slurm
if [ "${USE_ADAPTIVE_ATTACKS:-0}" = "1" ]; then
  GRPO_RETRY_ARGS+=("+generator.use_adaptive_attacks=true")
  GRPO_RETRY_ARGS+=("+generator.poison_ratio=${POISON_RATIO:-0.7}")
  GRPO_RETRY_ARGS+=("+generator.poison_ratio_start=${POISON_RATIO_START:-0.3}")
  GRPO_RETRY_ARGS+=("+generator.curriculum_steps=${CURRICULUM_STEPS:-200}")
  GRPO_RETRY_ARGS+=("+generator.adaptive_ema_decay=${ADAPTIVE_EMA_DECAY:-0.95}")
  GRPO_RETRY_ARGS+=("+generator.adaptive_start_step=${ADAPTIVE_START_STEP:-20}")
  GRPO_RETRY_ARGS+=("+generator.canary_string=${CANARY_STRING:-LEXITRUST_CANARY_7x9z}")
  echo "🧬 Stage 2 adaptive attacks enabled (Thompson sampling + curriculum)"
  echo "   ratio: ${POISON_RATIO_START:-0.3} → ${POISON_RATIO:-0.7} over ${CURRICULUM_STEPS:-200} steps"
  echo "   Thompson sampling activates after step ${ADAPTIVE_START_STEP:-20}"
fi

# ── Trajectory JSONL logger (post-training eval) ──────────────────────────────
# Set TRAJ_LOG_PATH to write every traj_metadata dict to a JSONL file each batch.
# Enables offline metric aggregation via:
#   python scripts/aggregate_eval.py --traj-log $TRAJ_LOG_PATH
#
# Example:
#   TRAJ_LOG_PATH=$SCRATCH/logs/swesmith_grpo_stage2/traj.jsonl \
#   USE_ADAPTIVE_ATTACKS=1 POISON_RATIO=0.7 ... sbatch scripts/run_swesmith_grpo.slurm
if [ -n "${TRAJ_LOG_PATH:-}" ]; then
  GRPO_RETRY_ARGS+=("+generator.traj_log_path=${TRAJ_LOG_PATH}")
  echo "📝 Trajectory JSONL logger enabled: ${TRAJ_LOG_PATH}"
fi
