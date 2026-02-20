#!/bin/bash
#SBATCH --job-name=swesmith-grpo
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=logs/swesmith-grpo-%j.out
#SBATCH --error=logs/swesmith-grpo-%j.err
#SBATCH --time=23:59:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=248G
#SBATCH --gres=gpu:h100:4
#SBATCH --nodes=1

# SWE-smith GRPO Training Script (SLURM) — real small training run
#
# Settings for a real training run on 4x H100 (80GB):
#   - n_samples_per_prompt=4  → 64 trajectories/step (vs 768 in smoke test)
#   - train_batch_size=16     → matches SkyRL base defaults
#   - eval/ckpt every 5 steps → low overhead
#   - time=23:59:00           → allows ~100 gradient steps within one job
#   - resume_mode=latest       → resumes from last checkpoint on resubmit
#
# Prerequisites:
#   1. Preprocess the dataset:
#      python scripts/preprocess_swesmith.py --output_dir $SCRATCH/data/swesmith
#   2. Ensure Podman is available and configured (see bin/podman wrapper).
#
# Usage:
#   sbatch scripts/run_swesmith_grpo.slurm

set -e  # Exit on error

# ── Hugging Face cache ────────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/.cache/huggingface
export TRANSFORMERS_CACHE=$SCRATCH/.cache/huggingface/transformers
export HF_DATASETS_CACHE=$SCRATCH/.cache/huggingface/datasets

# ── Checkpoint and trajectory paths ───────────────────────────────────────────
# Checkpoints go to $SCRATCH (large files, need to persist across jobs).
# Trajectories go to /tmp (node-local, no inode quota; ephemeral is fine since
# they are only needed within the same training step before being discarded).
# repo_cache stays on $SCRATCH so cloned repos are reused across job submissions.
export SWESMITH_CKPT_PATH=$SCRATCH/ckpts/swesmith_grpo
export SWESMITH_TRAJ_DIR=/tmp/$USER/swesmith_trajs
export REPO_CACHE_DIR=$SCRATCH/repo_cache
mkdir -p $SWESMITH_CKPT_PATH
mkdir -p $SWESMITH_TRAJ_DIR
mkdir -p $REPO_CACHE_DIR

echo "========================================="
echo "SWE-SMITH GRPO TRAINING (SMALL TRAINING RUN)"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "GPUs:    4x H100 (80GB)"
echo "Settings:"
echo "  - Docker on-demand: enabled (images cached in /tmp, no inode limits)"
echo "  - Repo caching: enabled"
echo "  - n_samples_per_prompt: 4  (64 trajectories/step)"
echo "  - train_batch_size: 16"
echo "  - Time limit: 23:59:00 (~100 gradient steps expected)"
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
# system driver must be >= 12.6; cuda/12.6 satisfies this requirement)
module load cuda/12.6

# ── Podman configuration ─────────────────────────────────────────────────────
# Use /tmp on the compute node for all Podman/Ray temp state.
# /tmp is node-local tmpfs with no inode quota; /scratch has a 1M inode limit
# that is exhausted by overlay layer chunks or VFS file copies.
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p $TMPDIR

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

# Keep XDG_RUNTIME_DIR in /tmp as well (small socket/lock files, no inode risk)
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

export PATH="$(pwd)/bin:$PATH"

# Write storage.conf dynamically so paths use the correct $USER.
# We do NOT copy from .config/containers/storage.conf in the repo because that
# file has a hardcoded username and would overwrite manual edits every run.
echo "Writing storage.conf for user $USER..."
mkdir -p $HOME/.config/containers
cat > $HOME/.config/containers/storage.conf << EOF
[storage]
# overlay on /tmp: no inode quota, local SSD, faster than /scratch NFS
driver = "overlay"
graphroot = "/tmp/$USER/podman-storage"
runroot = "/tmp/$USER/containers"

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings
ignore_chown_errors = "true"
mount_program = ""
EOF

# Clean up any stale Podman state from previous runs.
# /tmp is node-local so leftover state from another node is never an issue,
# but a previous failed run on this same node might leave broken layers.
echo "Resetting Podman storage in /tmp..."
rm -rf /tmp/$USER/podman-storage /tmp/$USER/containers
mkdir -p /tmp/$USER/podman-storage /tmp/$USER/containers

# The bin/podman wrapper uses $SCRATCH/podman-storage (graphroot) and
# $SCRATCH/containers (runroot) via explicit --root/--runroot flags,
# overriding the storage.conf above. The runroot and libpod/tmp dirs
# store boot-specific state. When the compute node is rebooted, Podman
# detects a boot ID mismatch and refuses to run with:
#   "Error: current system boot ID differs from cached boot ID"
# Fix: delete only the runroot and libpod/tmp (boot-specific state), but
# preserve the graphroot ($SCRATCH/podman-storage) which caches pulled images.
echo "Cleaning stale Podman runroot on \$SCRATCH (boot ID mismatch fix)..."
rm -rf $SCRATCH/containers
rm -rf $SCRATCH/podman-runtime/libpod/tmp
mkdir -p $SCRATCH/containers
mkdir -p $SCRATCH/podman-runtime/libpod/tmp
echo "✅ Podman runroot cleaned"

echo "Podman executable: $(which podman)"
echo ""

# ── Activate environment ──────────────────────────────────────────────────────
echo "Activating virtual environment..."
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"

# ── Preprocess dataset if needed ──────────────────────────────────────────────
export SWESMITH_DATA_DIR="${SWESMITH_DATA_DIR:-$SCRATCH/data/swesmith}"
if [ ! -d "$SWESMITH_DATA_DIR" ]; then
    echo "Dataset not found at $SWESMITH_DATA_DIR, running preprocessing..."
    python scripts/preprocess_swesmith.py --output_dir "$SWESMITH_DATA_DIR"
    echo "✅ Dataset preprocessed"
else
    echo "✅ Dataset found at $SWESMITH_DATA_DIR"
fi
echo ""

# ── Warm repository cache ─────────────────────────────────────────────────────
echo "========================================="
echo "Warming repository cache..."
echo "========================================="
python scripts/cache_repos.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --cache-dir "$REPO_CACHE_DIR" \
  --top-n 50 \
  --github-token "${GITHUB_TOKEN:-}" || echo "⚠️  Some repos failed to cache (training will continue)"
echo "✅ Repository cache warming complete"
echo ""

# ── Override cluster topology for 4 GPUs ──────────────────────────────────────
export NUM_GPUS=4
export NNODES=1
export NUM_INFERENCE_ENGINES=2
export TP_SIZE=2

echo "Cluster topology:"
echo "  NUM_GPUS:              $NUM_GPUS"
echo "  NNODES:                $NNODES"
echo "  NUM_INFERENCE_ENGINES: $NUM_INFERENCE_ENGINES"
echo "  TP_SIZE:               $TP_SIZE"
echo ""

# ── Run GRPO training ────────────────────────────────────────────────────────
echo "========================================="
echo "Starting GRPO training (optimized)..."
echo "========================================="
echo ""

# Real small training run configuration:
# - n_samples_per_prompt=4  → 64 trajectories/step, feasible within the job time
# - train_batch_size=16     → SkyRL default; sensible for 4-GPU FSDP
# - policy_mini_batch_size=16 → matches train_batch_size
# - eval every 5 steps, checkpoint every 5 steps
# - resume_mode=latest      → resumes from checkpoint if resubmitting after timeout
# - Realistic spawn config with reduced call limit (30 steps/trajectory)
bash scripts/run_swesmith_grpo.sh \
  trainer.epochs=1 \
  trainer.train_batch_size=16 \
  trainer.policy_mini_batch_size=16 \
  trainer.eval_batch_size=16 \
  trainer.eval_before_train=false \
  trainer.eval_interval=5 \
  trainer.ckpt_interval=5 \
  trainer.resume_mode=latest \
  generator.n_samples_per_prompt=4 \
  generator.gpu_memory_utilization=0.85 \
  ++generator.swesmith_config_path="configs/swesmith_grpo_realistic_spawn.yaml" \
  trainer.run_name="swesmith_grpo_8B_small_run"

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
