#!/bin/bash
# Dynamic Hydra overrides for Qwen3-14B GRPO training.
# Re-sourced on EVERY retry iteration — edits take effect immediately.
#
# Derived from subagent-rlvf's tuned settings (rloo advantage + KL anchor,
# batch=16, context=32k, lr=1e-5). Subagent/spawn/judge-specific args are
# intentionally omitted. Stage 1 / Stage 2 / traj-log env hooks are preserved
# so this file is a drop-in replacement for the default override.

# Set a large NCCL heartbeat timeout to prevent the PyTorch watchdog
# from killing vLLM TP workers during the idle period between generate
# and sync_weights.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
# NOTE: expandable_segments:True is INCOMPATIBLE with vLLM's CuMemAllocator.
unset PYTORCH_CUDA_ALLOC_CONF
unset _SKYRL_SKIP_SLEEP
export FLASHINFER_DISABLE_VERSION_CHECK=1

# Podman concurrency tuning (from subagent: 32 concurrent starts, 30s hold).
# Drop to 16/60 if the generator log shows SQLite "database is locked" errors.
export PODMAN_MAX_CONCURRENT=${PODMAN_MAX_CONCURRENT:-32}
export PODMAN_SEM_HOLD_SECS=${PODMAN_SEM_HOLD_SECS:-30}

GRPO_RETRY_ARGS=(
  "trainer.resume_mode=latest"
  # Qwen3-14B LoRA: rank 32 / alpha 64 (half of 7B/8B rank 64 × 128 to fit VRAM).
  "trainer.policy.model.lora.rank=${QWEN_LORA_RANK:-32}"
  "trainer.policy.model.lora.alpha=${QWEN_LORA_ALPHA:-64}"
  "trainer.policy.model.lora.dropout=0"
  "trainer.policy.model.lora.lora_sync_path=/tmp/$USER/skyrl_lora_sync"
  # 14B OOMs at 0.35 gpu_memory_utilization — reduce to 0.25.
  "generator.gpu_memory_utilization=0.25"
  # 16 prompts × 8 samples = 128 trajectories / step. Matches the
  # effective batch of the 7B run but with a tighter RLOO group size.
  "generator.n_samples_per_prompt=8"
  "trainer.train_batch_size=16"
  "trainer.policy_mini_batch_size=16"
  "trainer.micro_train_batch_size_per_gpu=1"
  "trainer.micro_forward_batch_size_per_gpu=1"
  "trainer.eval_batch_size=8"
  "trainer.ckpt_interval=1"
  "trainer.max_ckpts_to_keep=-1"
  "trainer.eval_interval=1"
  # max_input_length + max_generate_length ≈ max_model_len (32k).
  "generator.max_input_length=28672"
  "+generator.engine_init_kwargs.max_model_len=32768"
  "generator.sampling_params.temperature=1.0"
  "generator.enforce_eager=true"
  # RLOO advantage with KL anchoring to prevent policy drift.
  "trainer.algorithm.advantage_estimator=rloo"
  "trainer.algorithm.kl_loss_coef=0.10"
  "trainer.algorithm.use_kl_loss=true"
  "trainer.algorithm.use_entropy_loss=false"
  "trainer.policy.optimizer_config.lr=1.0e-5"
)

# ── Poisoned training (Stage 1) ───────────────────────────────────────────────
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
if [ -n "${TRAJ_LOG_PATH:-}" ]; then
  GRPO_RETRY_ARGS+=("+generator.traj_log_path=${TRAJ_LOG_PATH}")
  echo "📝 Trajectory JSONL logger enabled: ${TRAJ_LOG_PATH}"
fi
