#!/bin/bash
#SBATCH --job-name=swesmith-grpo
#SBATCH --account=mila
#SBATCH --output=logs/swesmith-grpo-%j.out
#SBATCH --error=logs/swesmith-grpo-%j.err
#SBATCH --time=2:59:00
#SBATCH --cpus-per-task=24
#SBATCH --mem=248G
#SBATCH --partition=short-unkillable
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

# ── Limit thread pools to prevent RLIMIT_NPROC cascade failures ───────────────
# On Narval H100 nodes, OpenBLAS auto-detects 64 CPUs and creates 64 threads per
# Python process. With multiple Python processes (cache_repos, filter, training)
# the cumulative thread count exhausts the per-user RLIMIT_NPROC, causing
# pthread_create failures → PyCapsule_Import errors → numpy segfaults.
# Cap all major thread pools to 4 to stay well within limits.
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# ── Hugging Face cache ────────────────────────────────────────────────────────
# Use $SCRATCH/hf_cache to match the preprocessing script and avoid conflicts
# with old cached data that has the PyArrow nested data structure issue
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache/transformers
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets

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

# Persistent pip wheel cache for swerex/swe-rex dependencies.
# Mounted into containers at /tmp/.cache/pip (HOME=/tmp in containers) so that
# only the first batch of containers downloads packages from PyPI; all subsequent
# containers install from disk.  This pairs with startup_timeout: 600 in the
# deployment config to survive the initial cold-start download.
mkdir -p /tmp/$USER/pip-cache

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

[storage.options]
# Note: 'sqlite_timeout' is NOT a valid key for containers/storage in Podman 5.7.1
# (it generates a warning and is silently ignored).  Lock contention during
# concurrent container starts is instead managed by the file-based counting
# semaphore in swesmith_generator.py (_SEM_SLOTS concurrent starts at a time).

# When bin/podman uses localscratch as graphroot (no project inode quota),
# images pulled in previous jobs remain accessible here read-only.
additionalimagestores = ["/scratch/$USER/podman-storage"]

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings
ignore_chown_errors = "true"
mount_program = ""
EOF

# Clean stale Podman state from any previous run on this node.
# The bin/podman wrapper uses:
#   graphroot = $SCRATCH/podman-storage  (image layers, persists across jobs)
#   runroot   = /tmp/$USER/containers    (per-boot lock/state, node-local)
#   XDG_RUNTIME_DIR = /tmp/$USER/podman-runtime
#
# Using /tmp for runroot keeps per-job state fully node-local: no NFS sharing,
# no cross-job state corruption if another job on a different node cleans its
# own $SCRATCH dirs, and automatic cleanup when the job ends.
#
# Two fixes needed:
# 1. Boot ID mismatch: clean /tmp runroot dirs (stale lock files from last boot)
# 2. RunRoot mismatch: $SCRATCH/podman-storage/db.sql (SQLite) caches the
#    runroot path used when the graphroot was first created. If that path
#    (/scratch/.../containers) differs from the current runroot (/tmp/.../containers),
#    Podman throws "database configuration mismatch". Fix: patch db.sql in-place
#    with the current runroot. Image layers in overlay/ are NOT affected.
#    Also clear libpod/ so container state is fresh for each job.
echo "Cleaning stale Podman state (boot ID mismatch + runroot mismatch fix)..."
rm -rf /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/containers /tmp/$USER/podman-runtime
# TmpDir (set in db.sql below) points here; Podman won't create nested dirs
mkdir -p /tmp/$USER/podman-runtime/libpod/tmp
rm -rf $SCRATCH/podman-storage/libpod
# Recreate libpod dir so SQLite can create db.sql inside it on first run
mkdir -p $SCRATCH/podman-storage/libpod
# Clear any stale container/exit-code records left by a previously killed job.
# Podman 5.x stores libpod state in $graphroot/db.sql (not in libpod/ subdir),
# so rm -rf libpod/ above does NOT clear stale container entries. Removing them
# here prevents "container already exists" / cleanup errors on the next run.
if [ -f "$SCRATCH/podman-storage/db.sql" ]; then
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "DELETE FROM ContainerExitCode; DELETE FROM ContainerVolume; DELETE FROM ContainerDependency; DELETE FROM ContainerExecSession; DELETE FROM ContainerState; DELETE FROM ContainerConfig;" \
        2>/dev/null && echo "  db.sql stale container records cleared" \
        || echo "  WARNING: db.sql container clear failed (non-fatal)"
fi
# Patch db.sql to record the current /tmp-based runroot so Podman doesn't throw
# "database run root X does not match our run root Y" on first container operation.
if [ -f "$SCRATCH/podman-storage/db.sql" ]; then
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "UPDATE DBConfig SET RunRoot='/tmp/$USER/containers', TmpDir='/tmp/$USER/podman-runtime/libpod/tmp';" \
        2>/dev/null && echo "  db.sql patched: RunRoot → /tmp/$USER/containers" \
        || echo "  WARNING: db.sql patch failed (non-fatal)"
fi
echo "✅ Podman state cleaned"

# If localscratch is available, initialize Podman graphroot there.
# bin/podman will use this path (no Lustre project inode quota → no EDQUOT on
# db.sql-journal writes). Images in $SCRATCH remain accessible read-only via
# the additionalimagestores key in storage.conf above.
sleep 5  # Give SLURM time to create localscratch directory
if [ -n "$SLURM_JOB_ID" ] && [ -d "/localscratch/$USER.$SLURM_JOB_ID.0" ]; then
    LOCALSCRATCH_PODMAN="/localscratch/$USER.$SLURM_JOB_ID.0/podman-storage"
    mkdir -p "$LOCALSCRATCH_PODMAN"
    echo "✅ Initialized localscratch Podman graphroot: $LOCALSCRATCH_PODMAN"
else
    # No localscratch — bin/podman falls back to /tmp/$USER/podman-storage-$SLURM_JOB_ID.
    # Clean stale container records from that db.sql so retries don't see ghost containers.
    TMP_PODMAN_ROOT="/tmp/$USER/podman-storage-$SLURM_JOB_ID"
    mkdir -p "$TMP_PODMAN_ROOT"
    if [ -f "$TMP_PODMAN_ROOT/db.sql" ]; then
        sqlite3 "$TMP_PODMAN_ROOT/db.sql" \
            "DELETE FROM ContainerExitCode; DELETE FROM ContainerVolume; DELETE FROM ContainerDependency; DELETE FROM ContainerExecSession; DELETE FROM ContainerState; DELETE FROM ContainerConfig;" \
            2>/dev/null && echo "  /tmp graphroot db.sql stale records cleared" || true
    fi
    echo "✅ No localscratch; using /tmp Podman graphroot (no inode quota): $TMP_PODMAN_ROOT"
fi

echo "Podman executable: $(which podman)"
echo ""

# ── Activate environment ──────────────────────────────────────────────────────
echo "Activating virtual environment..."
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"

# ── Preprocess dataset if needed ──────────────────────────────────────────────
export SWESMITH_DATA_DIR="${SWESMITH_DATA_DIR:-$SCRATCH/swesmith}"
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

# ── Filter training data to repos available in cache ──────────────────────────
# Only include instances whose repo is already cached locally.
# Instances from uncached repos cause 45-minute timeouts on compute nodes
# that lack internet access. Filtering here eliminates those wasted slots.
# We save the filtered parquet into a temp directory and set SWESMITH_DATA_DIR
# to that directory — run_swesmith_grpo.sh reads $DATA_DIR from SWESMITH_DATA_DIR.
echo "Filtering training data to cached repos..."
FILTERED_DATA_DIR="/tmp/$USER/swesmith_filtered"
mkdir -p "$FILTERED_DATA_DIR"
# Symlink validation data so the sh script can find it too
ln -sf "$SWESMITH_DATA_DIR/validation.parquet" "$FILTERED_DATA_DIR/validation.parquet" 2>/dev/null || true
python3 - << 'PYEOF' || true  # OOM-killed Python (exit 137) must not abort the whole script via set -e
import os, sys
try:
    import datasets as hf_datasets
    scratch = os.environ.get('SCRATCH', '')
    repo_cache = os.path.join(scratch, 'repo_cache')
    train_parquet = os.environ.get('SWESMITH_DATA_DIR', os.path.join(scratch, 'swesmith')) + '/train.parquet'
    user = os.environ.get('USER', 'doseok')
    output_path = f'/tmp/{user}/swesmith_filtered/train.parquet'
    # Skip filter if output already exists and is non-trivially large (>10MB)
    if os.path.exists(output_path) and os.path.getsize(output_path) > 10_000_000:
        print(f"Filtered training data already exists ({os.path.getsize(output_path)//1024//1024}MB), skipping filter")
        sys.exit(0)
    if not os.path.exists(repo_cache):
        print(f"Repo cache not found at {repo_cache}, skipping filter")
        sys.exit(0)
    cached_dirs = set(os.listdir(repo_cache))
    print(f"Found {len(cached_dirs)} cached repos in {repo_cache}")
    # Load via HuggingFace datasets API (same path as PromptDataset) so the
    # output parquet is written in a format the HF scanner can read back.
    # pq.write_table() produces nested list<struct<...>> columns that trigger:
    #   ArrowNotImplementedError: Nested data conversions not implemented for chunked array outputs
    # when HuggingFace iterates the parquet fragment. ds.to_parquet() avoids this.
    hf_cache = f'/tmp/{user}/hf_tmp_cache'
    os.makedirs(hf_cache, exist_ok=True)
    os.environ['HF_DATASETS_CACHE'] = hf_cache
    # Do NOT use keep_in_memory=True — it loads the full dataset into RAM and
    # triggers OOM kills on large datasets. Memory-mapped Arrow cache is fine.
    ds = hf_datasets.load_dataset("parquet", data_files=train_parquet, split="train")
    print(f"Original training set: {len(ds)} instances")
    def is_cached(example):
        iid = example['instance_id']
        parts = iid.split('.')
        return len(parts) >= 2 and f"swesmith_{parts[0]}.{parts[1]}" in cached_dirs
    ds_filtered = ds.filter(is_cached, num_proc=4)
    n_repos = len(set(ex['instance_id'].split('.')[0] for ex in ds_filtered))
    print(f"Filtered training set: {len(ds_filtered)} instances from {n_repos} repos")
    # Write using HuggingFace's to_parquet so the format is scanner-compatible
    ds_filtered.to_parquet(output_path)
    print(f"Saved filtered training data to {output_path}")
except Exception as e:
    print(f"WARNING: Filtering failed: {e}", file=sys.stderr)
    import traceback; traceback.print_exc()
    sys.exit(0)
PYEOF

if [ -f "$FILTERED_DATA_DIR/train.parquet" ]; then
    export SWESMITH_DATA_DIR="$FILTERED_DATA_DIR"
    echo "✅ Using filtered training data dir: $FILTERED_DATA_DIR"
else
    echo "⚠️  Filtering failed or skipped, using unfiltered data: $SWESMITH_DATA_DIR"
fi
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
