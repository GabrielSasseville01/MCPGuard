#!/bin/bash
#SBATCH --job-name=swesmith-grpo
#SBATCH --output=logs/swesmith-grpo-%j.out
#SBATCH --error=logs/swesmith-grpo-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100l:2
#SBATCH --partition=long

# SWE-smith GRPO Training Script (SLURM) — smoke-test configuration
# Runs a quick 1-epoch GRPO smoke test on the SWE-smith dataset using 2 A100 GPUs.
# Increase --time and remove the smoke-test overrides at the bottom for a full run.
#
# Prerequisites:
#   1. Preprocess the dataset:
#      python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith
#   2. Ensure Podman is available and configured (see bin/podman wrapper).
#
# Usage:
#   sbatch scripts/run_swesmith_grpo.slurm

set -e  # Exit on error

# ── Hugging Face cache ────────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/.cache/huggingface
export TRANSFORMERS_CACHE=$SCRATCH/.cache/huggingface/transformers
export HF_DATASETS_CACHE=$SCRATCH/.cache/huggingface/datasets

echo "========================================="
echo "SWE-SMITH GRPO TRAINING"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "GPUs:    2x A100 (80GB)"
echo "Mode:    smoke-test (1 epoch, small batches)"
echo "========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
    echo "GITHUB_TOKEN is set: $([ -n "$GITHUB_TOKEN" ] && echo "yes" || echo "no")"
else
    echo "Warning: No .env file found. GitHub API calls may be rate limited."
fi
echo ""

# Load CUDA module (PyTorch 2.8.0+cu128 ships its own CUDA libs, but the
# system driver must be >= 12.4; cuda/12.4.1 satisfies this requirement)
module load cuda/12.4.1

# ── Podman configuration ─────────────────────────────────────────────────────
# /run/user/$UID is not writable on Mila cluster, so use /tmp instead
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p $TMPDIR

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

export PATH="$(pwd)/bin:$PATH"

# Copy the correct storage.conf to home directory
echo "Copying storage.conf to home directory..."
mkdir -p $HOME/.config/containers
cp $(pwd)/.config/containers/storage.conf $HOME/.config/containers/storage.conf
cp $(pwd)/.config/containers/containers.conf $HOME/.config/containers/containers.conf 2>/dev/null || true

# Completely remove old storage to force driver change
echo "Resetting Podman storage to use vfs driver..."
rm -rf $HOME/.local/share/containers/storage
rm -rf /tmp/$USER/podman-storage
rm -rf /tmp/$USER/containers
rm -rf $XDG_RUNTIME_DIR
mkdir -p /tmp/$USER/podman-storage
mkdir -p /tmp/$USER/containers
mkdir -p $XDG_RUNTIME_DIR

echo "Podman executable: $(which podman)"
echo ""

# ── Activate environment ──────────────────────────────────────────────────────
echo "Activating conda + venv environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate subagent-rlvf-py312
source .venv/bin/activate
echo "✅ Environment activated"

# ── Preprocess dataset if needed ──────────────────────────────────────────────
SWESMITH_DATA_DIR="${SWESMITH_DATA_DIR:-$HOME/data/swesmith}"
if [ ! -d "$SWESMITH_DATA_DIR" ]; then
    echo "Dataset not found at $SWESMITH_DATA_DIR, running preprocessing..."
    python scripts/preprocess_swesmith.py --output_dir "$SWESMITH_DATA_DIR"
    echo "✅ Dataset preprocessed"
else
    echo "✅ Dataset found at $SWESMITH_DATA_DIR"
fi
echo ""

# ── Override cluster topology for 2 GPUs ──────────────────────────────────────
export NUM_GPUS=2
export NNODES=1
export NUM_INFERENCE_ENGINES=1
export TP_SIZE=2

echo "Cluster topology:"
echo "  NUM_GPUS:              $NUM_GPUS"
echo "  NNODES:                $NNODES"
echo "  NUM_INFERENCE_ENGINES: $NUM_INFERENCE_ENGINES"
echo "  TP_SIZE:               $TP_SIZE"
echo ""

# ── Run GRPO training ────────────────────────────────────────────────────────
echo "========================================="
echo "Starting GRPO training (smoke-test)..."
echo "========================================="
echo ""

# Smoke-test overrides: 1 epoch, small batches, no eval-before-train, 2 samples.
# Remove these overrides for a full training run.
bash scripts/run_swesmith_grpo.sh \
  trainer.epochs=1 \
  trainer.train_batch_size=2 \
  trainer.policy_mini_batch_size=2 \
  trainer.eval_batch_size=2 \
  trainer.eval_before_train=false \
  trainer.eval_interval=1 \
  trainer.ckpt_interval=1 \
  generator.n_samples_per_prompt=2 \
  trainer.run_name="swesmith_grpo_8B_smoke_test"

EXIT_CODE=$?

echo ""
echo "========================================="
echo "Training completed!"
echo "========================================="
echo "Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Training completed successfully!"
else
    echo "❌ Training failed with exit code $EXIT_CODE"
    echo "Check the logs for errors:"
    echo "  - Main log: logs/swesmith-grpo-${SLURM_JOB_ID}.out"
    echo "  - Error log: logs/swesmith-grpo-${SLURM_JOB_ID}.err"
fi

exit $EXIT_CODE
