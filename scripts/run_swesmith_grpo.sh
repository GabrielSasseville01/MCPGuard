#!/usr/bin/env bash
# SWE-smith GRPO training script for Qwen3-8B on a single 8xGPU node.
#
# Prerequisites:
#   1. Preprocess the dataset:
#      python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith
#   2. Ensure Podman is available and configured (see bin/podman wrapper).
#   3. Activate the conda + venv environment:
#      source ~/miniconda3/etc/profile.d/conda.sh && conda activate subagent-rlvf-py312 && source .venv/bin/activate
#
# Usage:
#   bash scripts/run_swesmith_grpo.sh
#   bash scripts/run_swesmith_grpo.sh --extra-args  # pass extra Hydra overrides
set -x

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR="${SWESMITH_DATA_DIR:-$HOME/data/swesmith}"
CKPT_PATH="${SWESMITH_CKPT_PATH:-$HOME/ckpts/swesmith_grpo}"
SWESMITH_TRAJ_DIR="${SWESMITH_TRAJ_DIR:-$HOME/swesmith_trajs}"

# ── Cluster topology ────────────────────────────────────────────────────────
NUM_GPUS="${NUM_GPUS:-8}"
NNODES="${NNODES:-1}"
NUM_INFERENCE_ENGINES="${NUM_INFERENCE_ENGINES:-4}"
TP_SIZE="${TP_SIZE:-2}"

# ── Logging ──────────────────────────────────────────────────────────────────
LOGGER="${LOGGER:-wandb}"

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"

# ── Ensure the podman wrapper is on PATH ─────────────────────────────────────
export PATH="$(pwd)/bin:$PATH"

# ── Run ──────────────────────────────────────────────────────────────────────
# NOTE: generator.max_turns is unused; the actual limit comes from
# step_limit in configs/swesmith_grpo.yaml. It just needs to be > 1.
python -m subagent_rlvf.main_swesmith \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.placement.colocate_all=true \
  trainer.strategy=fsdp2 \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.policy_num_nodes=$NNODES \
  trainer.placement.ref_num_nodes=$NNODES \
  trainer.policy.sequence_parallel_size=2 \
  generator.num_inference_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine_tensor_parallel_size=$TP_SIZE \
  trainer.epochs=20 \
  trainer.eval_batch_size=50 \
  trainer.eval_before_train=true \
  trainer.eval_interval=5 \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=16 \
  trainer.policy_mini_batch_size=16 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.dump_data_batch=true \
  trainer.ckpt_interval=10 \
  trainer.max_ckpts_to_keep=3 \
  trainer.max_prompt_length=4096 \
  generator.sampling_params.max_generate_length=2048 \
  generator.max_input_length=30720 \
  generator.max_turns=20 \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.algorithm.use_kl_loss=true \
  generator.backend=vllm \
  generator.run_engines_locally=True \
  generator.enable_http_endpoint=True \
  generator.http_endpoint_host='127.0.0.1' \
  generator.http_endpoint_port=8001 \
  generator.weight_sync_backend=nccl \
  generator.async_engine=true \
  generator.batched=true \
  generator.n_samples_per_prompt=4 \
  generator.gpu_memory_utilization=0.8 \
  trainer.logger="$LOGGER" \
  trainer.project_name="swesmith_grpo" \
  trainer.run_name="swesmith_grpo_8B" \
  trainer.resume_mode=null \
  trainer.ckpt_path="$CKPT_PATH" \
  +generator.swesmith_config_path="configs/swesmith_grpo.yaml" \
  +generator.swesmith_traj_dir="$SWESMITH_TRAJ_DIR" \
  "$@"

