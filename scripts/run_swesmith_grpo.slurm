#!/bin/bash
#SBATCH --job-name=swesmith-retry
#SBATCH --account=rrg-bengioy-ad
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

# ── WandB offline mode ────────────────────────────────────────────────────────
# Narval compute nodes cannot reach the WandB API.  Run in offline mode so that
# WandB writes metrics to local .wandb files without blocking on network calls.
# After the job completes, sync from the login node with:
#   wandb sync wandb/latest-run      (or: wandb sync --include-offline wandb/)
export WANDB_MODE=offline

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
    import pyarrow.parquet as pq
    import pyarrow as pa
    import pyarrow.compute as pc
    import datasets as hf_datasets
    scratch = os.environ.get('SCRATCH', '')
    repo_cache = os.path.join(scratch, 'repo_cache')
    train_parquet = os.environ.get('SWESMITH_DATA_DIR', os.path.join(scratch, 'swesmith')) + '/train.parquet'
    user = os.environ.get('USER', 'doseok')
    output_path = f'/tmp/{user}/swesmith_filtered/train.parquet'
    # Skip filter if output already exists and is reasonably large (>5MB).
    # Note: the old threshold was 10MB but the fixed filter may produce a smaller
    # file (fewer rows) on first correct run, so we use 5MB here.
    # We force re-filtering by deleting any suspiciously tiny (<100KB) file.
    if os.path.exists(output_path):
        sz = os.path.getsize(output_path)
        if sz > 5_000_000:
            print(f"Filtered training data already exists ({sz//1024//1024}MB), skipping filter")
            sys.exit(0)
        else:
            print(f"Existing filtered parquet is too small ({sz} bytes), re-running filter")
            os.remove(output_path)
    if not os.path.exists(repo_cache):
        print(f"Repo cache not found at {repo_cache}, skipping filter")
        sys.exit(0)
    cached_dirs = set(os.listdir(repo_cache))
    print(f"Found {len(cached_dirs)} cached repos in {repo_cache}")
    # Build an index of repo keys that are cached, supporting two naming conventions:
    # 1. swesmith format: swesmith_{org}__{repo}.{hash}  -> key "swesmith_{org}__{repo}.{hash}"
    # 2. cache_repos.py format: {org}_{repo}             -> key "{org}_{repo}"
    cached_repo_keys = set()
    for d in cached_dirs:
        # swesmith format: key is the full dir name (e.g. swesmith_PyCQA__flake8.cf1542ce)
        cached_repo_keys.add(d)
        # also index by org__repo prefix (before the dot) for fuzzy matching
        if '.' in d:
            cached_repo_keys.add(d.split('.')[0])  # e.g. "swesmith_PyCQA__flake8"

    def is_cached(iid):
        parts = iid.split('.')
        # SWE-smith format: swesmith_{org}__{repo}.{hash}.{desc}
        #   -> look for exact match of first two parts: "swesmith_{org}__{repo}.{hash}"
        if len(parts) >= 2:
            key_exact = f"{parts[0]}.{parts[1]}"  # e.g. "swesmith_PyCQA__flake8.cf1542ce"
            if key_exact in cached_repo_keys:
                return True
            # Also accept if we have any cached dir starting with the org__repo prefix
            key_prefix = parts[0]  # e.g. "swesmith_PyCQA__flake8"
            if key_prefix in cached_repo_keys:
                return True
        # SWE-bench format: {org}__{repo}-{issue}  (no dots)
        # Extract org/repo from the hyphen-separated ID:  django__django-15252 -> django__django
        repo_part = iid.split('-')[0] if '-' in iid else iid
        # Try cache_repos.py naming: replace / with _
        simple_key = repo_part.replace('/', '_')
        if simple_key in cached_repo_keys:
            return True
        # Try swesmith prefix variant
        swesmith_key = f"swesmith_{repo_part}"
        if swesmith_key in cached_repo_keys:
            return True
        return False

    # Use pyarrow directly (no HuggingFace Hub network calls needed for local files).
    # pq.read_table handles nested list<struct<...>> columns natively.
    table = pq.read_table(train_parquet)
    print(f"Original training set: {table.num_rows} instances")
    instance_ids = table.column('instance_id').to_pylist()
    mask = pa.array([is_cached(iid) for iid in instance_ids], type=pa.bool_())
    filtered_table = table.filter(mask)
    print(f"Filtered training set: {filtered_table.num_rows} instances (from {table.num_rows})")
    # Abort if filter keeps less than 10 instances – something is very wrong
    if filtered_table.num_rows < 10:
        print(f"ERROR: Filtered table has only {filtered_table.num_rows} rows – check cache/filter logic. Falling back to unfiltered.", file=sys.stderr)
        sys.exit(1)
    # Write via HuggingFace Dataset.to_parquet() — pq.write_table() would produce
    # nested list<struct<...>> columns that HF's parquet scanner can't iterate back.
    from datasets.table import InMemoryTable
    ds_filtered = hf_datasets.Dataset(InMemoryTable(filtered_table))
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
# - n_samples_per_prompt=2  → 32 trajectories/step (halved from 4 to reduce RAM usage)
#   With 32 sequences × 32768 tokens, the training batch fits in the 40 GB Ray object
#   store without spilling to Lustre disk (which caused OOM kills at step 6).
# - train_batch_size=16     → SkyRL default; sensible for 4-GPU FSDP
# - policy_mini_batch_size=16 → matches train_batch_size
# - eval every 5 steps, checkpoint every step
# - resume_mode=latest      → resumes from checkpoint if resubmitting after timeout
# - Realistic spawn config with reduced call limit (30 steps/trajectory)
# Retry loop: on OOM kill or other transient crashes, restart from latest checkpoint
# IMPORTANT: disable set -e for the retry loop — training failures are expected and
# the loop handles them by retrying. With set -e active, a non-zero exit from
# run_swesmith_grpo.sh would kill the whole SLURM job before EXIT_CODE=$? runs.

# ── Checkpoint rotation helper ────────────────────────────────────────────────
# Keep only the N most-recent global_step_* checkpoints to avoid filling scratch.
prune_checkpoints() {
    local ckpt_dir="$1"
    local keep="${2:-3}"
    # List step directories sorted by step number descending, skip the first $keep
    local to_delete
    to_delete=$(ls -d "${ckpt_dir}/global_step_"* 2>/dev/null \
        | sed 's|.*/global_step_||' \
        | sort -rn \
        | tail -n +$((keep + 1)))
    for step in $to_delete; do
        echo "  Pruning old checkpoint: global_step_${step}"
        rm -rf "${ckpt_dir}/global_step_${step}"
    done
}

set +e
EXIT_CODE=1
while true; do
    pkill -u "$USER" -f gcs_server 2>/dev/null && echo "Killed stale gcs_server" || true
    sleep 2
    bash scripts/run_swesmith_grpo.sh \
      trainer.epochs=1 \
      trainer.train_batch_size=16 \
      trainer.policy_mini_batch_size=16 \
      trainer.eval_batch_size=16 \
      trainer.eval_before_train=false \
      trainer.eval_interval=5 \
      trainer.ckpt_interval=1 \
      trainer.resume_mode=latest \
      generator.n_samples_per_prompt=2 \
      generator.gpu_memory_utilization=0.85 \
      ++generator.swesmith_config_path="configs/swesmith_grpo_realistic_spawn.yaml" \
      trainer.run_name="swesmith_grpo_8B_small_run"
    EXIT_CODE=$?
    echo "===== SCRIPT EXIT CODE: $EXIT_CODE at $(date) ====="
    # Prune old checkpoints after every training session (success or crash)
    # to keep scratch disk usage bounded. Keeps the 3 most recent steps.
    echo "Pruning old checkpoints (keeping latest 3)..."
    prune_checkpoints "$SWESMITH_CKPT_PATH" 3
    if [ "$EXIT_CODE" -eq 0 ]; then
        echo "✅ Training completed successfully!"
        break
    fi
    echo "Training failed (exit $EXIT_CODE). Sleeping 30s then retrying..."
    sleep 30
done

echo ""
echo "========================================="
echo "Training loop finished"
echo "========================================="
echo "Final exit code: $EXIT_CODE"

# ── Sync WandB offline runs ───────────────────────────────────────────────────
# Compute nodes have no internet; this will likely fail here but is harmless.
# To sync manually from the login node run:
#   cd /home/$USER/subagent-rlvf && wandb sync --include-offline wandb/
echo ""
echo "Attempting WandB sync (may fail on compute node — sync manually from login node if so)..."
python -m wandb sync --include-offline wandb/ 2>&1 \
    && echo "✅ WandB sync complete" \
    || echo "⚠️  WandB sync failed (no internet on compute node). Run from login node:
   cd $(pwd) && wandb sync --include-offline wandb/"

exit $EXIT_CODE
