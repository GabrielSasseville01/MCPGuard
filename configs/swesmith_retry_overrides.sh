#!/bin/bash
# Dynamic Hydra overrides for the GRPO retry loop.
# This file is re-sourced on EVERY retry iteration, so edits take effect
# immediately without resubmitting the SLURM job.
#
# Usage: edit this file, then the next retry picks it up automatically.
# Variables set by the SLURM job are available here (e.g. $USER, $SLURM_JOB_ID).

GRPO_RETRY_ARGS=(
  "trainer.resume_mode=latest"
  "trainer.policy.model.lora.rank=64"
  "trainer.policy.model.lora.alpha=128"
  "trainer.policy.model.lora.dropout=0"
  "trainer.policy.model.lora.lora_sync_path=/tmp/$USER/skyrl_lora_sync"
  "generator.gpu_memory_utilization=0.45"
  "generator.n_samples_per_prompt=2"
  "trainer.train_batch_size=4"
  "trainer.policy_mini_batch_size=4"
  "trainer.eval_batch_size=4"
  "+generator.engine_init_kwargs.max_model_len=32768"
  "+generator.engine_init_kwargs.distributed_executor_backend=mp"
)
