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
# NOTE: vLLM 0.11 always uses V1 for AsyncLLMEngine — cannot set VLLM_USE_V1=0.
# enforce_eager=true is required to avoid V1 scatter/gather CUDA graph crash with LoRA.

GRPO_RETRY_ARGS=(
  "trainer.resume_mode=latest"
  "trainer.policy.model.lora.rank=64"
  "trainer.policy.model.lora.alpha=128"
  "trainer.policy.model.lora.dropout=0"
  "trainer.policy.model.lora.lora_sync_path=/tmp/$USER/skyrl_lora_sync"
  "generator.gpu_memory_utilization=0.35"
  "generator.n_samples_per_prompt=4"
  "trainer.train_batch_size=4"
  "trainer.policy_mini_batch_size=4"
  "trainer.micro_train_batch_size_per_gpu=1"
  "trainer.micro_forward_batch_size_per_gpu=1"
  "trainer.eval_batch_size=16"
  "trainer.ckpt_interval=5"
  "trainer.eval_interval=20"
  "generator.max_input_length=16384"
  "+generator.engine_init_kwargs.max_model_len=32768"
  "generator.enforce_eager=true"
)
