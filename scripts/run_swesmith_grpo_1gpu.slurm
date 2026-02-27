#!/bin/bash
#SBATCH --job-name=swesmith-grpo-1gpu
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=logs/swesmith-grpo-1gpu-%j.out
#SBATCH --error=logs/swesmith-grpo-1gpu-%j.err
#SBATCH --time=23:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:h100:4
#SBATCH --nodes=1

# SWE-smith GRPO Training Script (SLURM, Narval) — 1x H100 (80 GB) GPU
#
# Narval-specific adaptations vs the 4-GPU Narval script:
#   - account=rrg-bengioy-ad, partition=short-unkillable
#   - Single H100 GPU (80 GB VRAM); Qwen3-4B in BF16 fits with room for vLLM KV-cache
#   - Localscratch (/localscratch/$USER.$SLURM_JOB_ID.0) used for Podman graphroot
#   - cuda/12.6 module (Narval name; bin/podman loads StdEnv/2023 + podman/5.7.1)
#   - $SCRATCH used for checkpoints and repo cache (persist across jobs)
#   - /tmp/$USER used for trajectories and filtered data (node-local, no inode quota)
#   - Retry loop restarts training on crash, always resuming from latest checkpoint
#
# Prerequisites:
#   1. Preprocess the dataset (run once):
#      python scripts/preprocess_swesmith.py --output_dir $SCRATCH/swesmith
#   2. bin/podman wrapper handles Podman/module loading automatically.
#
# Usage:
#   sbatch scripts/run_swesmith_grpo_1gpu.slurm

set -e  # Exit on error

# ── Limit thread pools ─────────────────────────────────────────────────────────
# Prevents RLIMIT_NPROC exhaustion from over-threaded numpy/BLAS on nodes with
# many CPUs.  Cap at 4 threads per pool — adequate for preprocessing work.
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# ── Hugging Face cache ────────────────────────────────────────────────────────
# Keep on $SCRATCH so downloads persist across jobs.
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache/transformers
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets

# ── WandB ─────────────────────────────────────────────────────────────────────
# Fir compute nodes have full internet access — WandB syncs live with no proxy.
# (On Narval you would need: module load httpproxy  or  export WANDB_MODE=offline)

# ── Checkpoint and trajectory paths ───────────────────────────────────────────
# Checkpoints go to $SCRATCH (large files, must persist across jobs).
# Trajectories go to $SLURM_TMPDIR (node-local, ephemeral, no inode quota).
export SWESMITH_CKPT_PATH=$SCRATCH/ckpts/swesmith_grpo_1gpu
export SWESMITH_TRAJ_DIR=${SLURM_TMPDIR:-/tmp/$USER}/swesmith_trajs
export REPO_CACHE_DIR=$SCRATCH/repo_cache
mkdir -p $SWESMITH_CKPT_PATH
mkdir -p $SWESMITH_TRAJ_DIR
mkdir -p $REPO_CACHE_DIR

echo "========================================="
echo "SWE-SMITH GRPO TRAINING (1-GPU, Narval)"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     1x H100 (80 GB)"
echo "Settings:"
echo "  - Podman graphroot: /localscratch/\$USER.\$SLURM_JOB_ID.0/podman-storage (node-local)"
echo "  - Image tars:       $SCRATCH/image-tars (loaded into graphroot at startup)"
echo "  - Repo cache:       $REPO_CACHE_DIR"
echo "========================================="
echo ""

mkdir -p logs

# ── Load .env ─────────────────────────────────────────────────────────────────
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
    echo "GITHUB_TOKEN is set: $([ -n "$GITHUB_TOKEN" ] && echo "yes" || echo "no")"
else
    echo "Warning: No .env file found. GitHub API calls may be rate limited."
fi
echo ""

# ── CUDA module ───────────────────────────────────────────────────────────────
# Narval module name: cuda/12.6 (FlashAttention/vLLM require CUDA >= 12.4;
# system driver must be >= 12.6; cuda/12.6 satisfies this requirement)
module load cuda/12.6

# ── Podman configuration ─────────────────────────────────────────────────────
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p $TMPDIR

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

# Keep XDG_RUNTIME_DIR in /tmp (small socket/lock files, no inode risk)
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

# Persistent pip wheel cache for swerex/swe-rex dependencies.
mkdir -p /tmp/$USER/pip-cache

export PATH="$(pwd)/bin:$PATH"

# Write storage.conf dynamically (additionalimagestores lets Podman read images
# from $SCRATCH/podman-storage read-only while writing layers to localscratch).
echo "Writing storage.conf for user $USER..."
mkdir -p $HOME/.config/containers
cat > $HOME/.config/containers/storage.conf << EOF
[storage]
driver = "overlay"
graphroot = "/tmp/$USER/podman-storage"
runroot = "/tmp/$USER/containers"

[storage.options]
additionalimagestores = ["/scratch/$USER/podman-storage"]

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings
ignore_chown_errors = "true"
mount_program = ""
EOF

# ── Clean stale Podman state ──────────────────────────────────────────────────
echo "Cleaning stale Podman state (boot ID mismatch + runroot mismatch fix)..."
rm -rf /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/podman-runtime/libpod/tmp
rm -rf $SCRATCH/podman-storage/libpod
mkdir -p $SCRATCH/podman-storage/libpod
# Clear stale container records from $SCRATCH db.sql so retries don't see ghost containers
if [ -f "$SCRATCH/podman-storage/db.sql" ]; then
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "DELETE FROM ContainerExitCode; DELETE FROM ContainerVolume; DELETE FROM ContainerDependency; DELETE FROM ContainerExecSession; DELETE FROM ContainerState; DELETE FROM ContainerConfig;" \
        2>/dev/null && echo "  db.sql stale container records cleared" \
        || echo "  WARNING: db.sql container clear failed (non-fatal)"
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "UPDATE DBConfig SET RunRoot='/tmp/$USER/containers', TmpDir='/tmp/$USER/podman-runtime/libpod/tmp';" \
        2>/dev/null && echo "  db.sql patched: RunRoot → /tmp/$USER/containers" \
        || echo "  WARNING: db.sql patch failed (non-fatal)"
fi
echo "✅ Podman state cleaned"

# ── Localscratch Podman graphroot (Narval only) ───────────────────────────────
# bin/podman auto-detects localscratch; we just need to create the dir early.
sleep 5  # Give SLURM time to create localscratch directory
if [ -n "$SLURM_JOB_ID" ] && [ -d "/localscratch/$USER.$SLURM_JOB_ID.0" ]; then
    LOCALSCRATCH_PODMAN="/localscratch/$USER.$SLURM_JOB_ID.0/podman-storage"
    mkdir -p "$LOCALSCRATCH_PODMAN"
    echo "✅ Initialized localscratch Podman graphroot: $LOCALSCRATCH_PODMAN"
else
    TMP_PODMAN_ROOT="/tmp/$USER/podman-storage-$SLURM_JOB_ID"
    mkdir -p "$TMP_PODMAN_ROOT"
    echo "✅ No localscratch; using /tmp Podman graphroot: $TMP_PODMAN_ROOT"
fi
echo "Podman executable: $(which podman)"
echo ""

# ── Activate virtual environment ──────────────────────────────────────────────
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
echo "✅ Training repository cache warming complete"

# Cache validation repos (SWE-bench Verified uses real GitHub repos such as
# astropy/astropy, django/django, etc. — not swesmith forks — so they need
# to be cloned separately; the generator looks them up as repo.replace("/","_")).
echo "Warming validation repository cache (SWE-bench Verified repos)..."
python scripts/cache_repos.py \
  --dataset "$SCRATCH/swesmith/validation.parquet" \
  --cache-dir "$REPO_CACHE_DIR" \
  --top-n 100 \
  --github-token "${GITHUB_TOKEN:-}" || echo "⚠️  Some validation repos failed to cache (eval may time out)"
echo "✅ Validation repository cache warming complete"
echo ""

# ── Load pre-cached Docker images from $SCRATCH/image-tars/ ───────────────────
# Each .tar was created by scripts/warm_images.slurm (run once, ahead of time).
# Loading a tar = copying layers to $SLURM_TMPDIR/podman-storage (node-local SSD,
# no inode quota).  bin/podman uses the same graphroot, so all subsequent
# 'podman run' calls find the images locally — no network pull during training.
#
# If no tars exist yet, run: sbatch scripts/warm_images.slurm  (12 h CPU job)
echo "========================================="
echo "Loading pre-cached Docker images from tars..."
echo "========================================="
IMAGE_TARS_DIR="$SCRATCH/image-tars"
N_LOADED=0; N_FAILED=0; N_SKIP=0

if [ -d "$IMAGE_TARS_DIR" ] && ls "$IMAGE_TARS_DIR"/*.tar &>/dev/null 2>&1; then
    TARS=("$IMAGE_TARS_DIR"/*.tar)
    echo "Found ${#TARS[@]} tar(s) in $IMAGE_TARS_DIR — loading into ${SLURM_TMPDIR}/podman-storage"
    for TAR in "${TARS[@]}"; do
        echo "  📦 Loading: $(basename $TAR)"
        # podman load is idempotent: re-loading an already-present image is a no-op
        if podman load -i "$TAR" 2>&1 | grep -v '^$'; then
            N_LOADED=$((N_LOADED+1))
        else
            echo "  ⚠️  Load failed for $(basename $TAR) (non-fatal)"
            N_FAILED=$((N_FAILED+1))
        fi
    done
    echo "✅ Image loading complete: loaded=$N_LOADED  failed=$N_FAILED"
else
    # No pre-cached tars available.  Pull the first eval_batch_size validation
    # images NOW, sequentially, into $SLURM_TMPDIR/podman-storage (node-local,
    # no inode quota).  This is slow (~30-60 min) but happens once before the
    # 2700 s per-trajectory timer starts, guaranteeing the eval containers can
    # launch without a network pull mid-trajectory.
    echo "⚠️  No image tars found in $IMAGE_TARS_DIR"
    echo "    Falling back to sequential pull of eval batch images into \$SLURM_TMPDIR ..."
    echo "    (Run sbatch scripts/warm_images.slurm to avoid this next time)"
    EVAL_BATCH_SIZE=10  # keep in sync with trainer.eval_batch_size in run_swesmith_grpo_1gpu.sh
    python3 - << PYEOF || echo "⚠️  Fallback pull encountered errors (training will continue)"
import os, sys, subprocess
try:
    import pyarrow.parquet as pq
except ImportError:
    print("pyarrow not available, skipping fallback pull"); sys.exit(0)

scratch = os.environ.get('SCRATCH', '')
val_parquet = os.path.join(scratch, 'swesmith', 'validation.parquet')
if not os.path.exists(val_parquet):
    print(f"Validation parquet not found at {val_parquet}, skipping"); sys.exit(0)

table = pq.read_table(val_parquet)
iids = table.column('instance_id').to_pylist()
imgs = table.column('image_name').to_pylist() if 'image_name' in table.column_names else [None]*len(iids)

def image_name(iid, img):
    if img:
        s = str(img)
        return s if s.startswith(('docker.io/','quay.io/','ghcr.io/')) else f"docker.io/{s}"
    return f"docker.io/swebench/sweb.eval.x86_64.{iid.replace('__','_1776_')}:latest".lower()

# Take the first EVAL_BATCH_SIZE unique images (same order the trainer uses)
seen, unique = set(), []
for iid, img in zip(iids, imgs):
    n = image_name(iid, img)
    if n not in seen:
        seen.add(n); unique.append(n)
    if len(unique) >= int(os.environ.get('EVAL_BATCH_SIZE', '${EVAL_BATCH_SIZE}')):
        break

print(f"Pulling {len(unique)} eval-batch images into \$SLURM_TMPDIR/podman-storage ...")
for img in unique:
    print(f"  ⬇  {img}")
    r = subprocess.run(["podman", "pull", img], timeout=3600)
    if r.returncode == 0:
        print(f"  ✅ Done")
    else:
        print(f"  ⚠️  Pull failed for {img}")
print("Fallback pull complete.")
PYEOF
fi
echo ""

# ── Filter training data to cached repos ──────────────────────────────────────
# Only keep instances whose repo is in REPO_CACHE_DIR.  Compute nodes have
# restricted internet access; filtering avoids 45-minute clone timeouts.
echo "Filtering training data to cached repos..."
FILTERED_DATA_DIR="/tmp/$USER/swesmith_filtered"
mkdir -p "$FILTERED_DATA_DIR"
ln -sf "$SWESMITH_DATA_DIR/validation.parquet" "$FILTERED_DATA_DIR/validation.parquet" 2>/dev/null || true

python3 - << 'PYEOF' || true  # exit 137 (OOM) must not abort via set -e
import os, sys
try:
    import pyarrow.parquet as pq
    import pyarrow as pa
    import datasets as hf_datasets
    scratch     = os.environ.get('SCRATCH', '')
    repo_cache  = os.path.join(scratch, 'repo_cache')
    train_parquet = os.environ.get('SWESMITH_DATA_DIR',
                                   os.path.join(scratch, 'swesmith')) + '/train.parquet'
    user        = os.environ.get('USER', '')
    output_path = f'/tmp/{user}/swesmith_filtered/train.parquet'
    if os.path.exists(output_path):
        sz = os.path.getsize(output_path)
        if sz > 5_000_000:
            print(f"Filtered data already exists ({sz//1024//1024} MB), skipping")
            sys.exit(0)
        else:
            print(f"Existing filtered parquet is too small ({sz} bytes), re-running filter")
            os.remove(output_path)
    if not os.path.exists(repo_cache):
        print(f"Repo cache not found at {repo_cache}, skipping filter")
        sys.exit(0)
    cached_dirs = set(os.listdir(repo_cache))
    print(f"Found {len(cached_dirs)} cached repos in {repo_cache}")
    # Build an index supporting both naming conventions:
    # 1. swesmith format: swesmith_{org}__{repo}.{hash}
    # 2. cache_repos.py format: {org}_{repo}
    cached_repo_keys = set()
    for d in cached_dirs:
        cached_repo_keys.add(d)
        if '.' in d:
            cached_repo_keys.add(d.split('.')[0])  # e.g. "swesmith_PyCQA__flake8"

    def is_cached(iid):
        parts = iid.split('.')
        if len(parts) >= 2:
            key_exact = f"{parts[0]}.{parts[1]}"   # e.g. "swesmith_PyCQA__flake8.cf1542ce"
            if key_exact in cached_repo_keys:
                return True
            if parts[0] in cached_repo_keys:        # prefix match
                return True
        # SWE-bench format: {org}__{repo}-{issue}
        repo_part = iid.split('-')[0] if '-' in iid else iid
        if repo_part.replace('/', '_') in cached_repo_keys:
            return True
        if f"swesmith_{repo_part}" in cached_repo_keys:
            return True
        return False

    # Use pyarrow directly (no HuggingFace Hub network calls for local files)
    table = pq.read_table(train_parquet)
    print(f"Original training set: {table.num_rows} instances")
    instance_ids = table.column('instance_id').to_pylist()
    mask = pa.array([is_cached(iid) for iid in instance_ids], type=pa.bool_())
    filtered_table = table.filter(mask)
    print(f"Filtered training set: {filtered_table.num_rows} instances (from {table.num_rows})")
    if filtered_table.num_rows < 10:
        print(f"ERROR: Only {filtered_table.num_rows} rows after filter – check cache/filter logic.", file=sys.stderr)
        sys.exit(1)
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
    echo "✅ Using filtered training data: $FILTERED_DATA_DIR"
else
    echo "⚠️  Filtering failed or skipped, using unfiltered data: $SWESMITH_DATA_DIR"
fi
echo ""

# ── Cluster topology (4 GPUs) ─────────────────────────────────────────────────
export NUM_GPUS=4
export NNODES=1
export NUM_INFERENCE_ENGINES=1
export TP_SIZE=4

echo "Cluster topology:"
echo "  NUM_GPUS:              $NUM_GPUS"
echo "  NNODES:                $NNODES"
echo "  NUM_INFERENCE_ENGINES: $NUM_INFERENCE_ENGINES"
echo "  TP_SIZE:               $TP_SIZE"
echo ""

# ── WandB run ID persistence (resume same run across SLURM jobs) ─────────────
# Strategy: store the WandB run ID in the checkpoint directory after the first
# successful launch.  On subsequent jobs that find both a checkpoint AND the
# saved ID file, we set WANDB_RUN_ID + WANDB_RESUME=allow so WandB continues
# the same run.  Steps between the checkpoint and WandB's previous max_step
# may be re-logged and silently dropped by WandB (step monotonicity), but all
# new steps will land in the same run — which is the goal.
WANDB_RUN_ID_FILE="${SWESMITH_CKPT_PATH}/wandb_run_id.txt"
LATEST_CKPT=$(ls -d "${SWESMITH_CKPT_PATH}/global_step_"* 2>/dev/null \
              | sort -t_ -k3 -n | tail -1)
if [ -n "$LATEST_CKPT" ] && [ -f "$WANDB_RUN_ID_FILE" ]; then
    SAVED_WANDB_RUN_ID=$(cat "$WANDB_RUN_ID_FILE")
    echo "🔗 Resuming existing WandB run: $SAVED_WANDB_RUN_ID"
    echo "   (checkpoint: $(basename $LATEST_CKPT))"
    export WANDB_RUN_ID="$SAVED_WANDB_RUN_ID"
    export WANDB_RESUME=allow
else
    echo "🆕 Starting fresh WandB run (no saved run ID or no checkpoint found)"
    unset WANDB_RUN_ID
    unset WANDB_RESUME
fi
echo ""

# ── Helper: extract WandB run ID from the latest-run symlink ─────────────────
save_wandb_run_id() {
    local id_file="$1"
    if [ -L "wandb/latest-run" ]; then
        local run_dir
        run_dir=$(readlink -f "wandb/latest-run" 2>/dev/null)
        if [ -n "$run_dir" ]; then
            # Directory name format: run-YYYYMMDD_HHMMSS-{run_id}
            local run_id
            run_id=$(basename "$run_dir" | sed 's/^run-[0-9]*_[0-9]*-//')
            if [ -n "$run_id" ] && [ "$run_id" != "$(basename "$run_dir")" ]; then
                echo "$run_id" > "$id_file"
                echo "💾 Saved WandB run ID: $run_id → $id_file"
                # Export for subsequent retries within this job
                export WANDB_RUN_ID="$run_id"
                export WANDB_RESUME=allow
            fi
        fi
    fi
}

# ── Run GRPO training ─────────────────────────────────────────────────────────
echo "========================================="
echo "Starting GRPO training (4x H100, Narval)..."
echo "========================================="
echo ""

# ── Checkpoint rotation helper ────────────────────────────────────────────────
# Keep only the N most-recent global_step_* checkpoints to avoid filling scratch.
prune_checkpoints() {
    local ckpt_dir="$1"
    local keep="${2:-3}"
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

# Retry loop: on OOM kill or other transient crashes, restart from latest checkpoint.
# run_swesmith_grpo_1gpu.sh already sets trainer.resume_mode=latest — we just
# keep retrying until training completes or the job wall-clock expires.
set +e
EXIT_CODE=1
while true; do
    pkill -u "$USER" -f gcs_server 2>/dev/null && echo "Killed stale gcs_server" || true
    sleep 2
    bash scripts/run_swesmith_grpo_1gpu.sh \
      trainer.resume_mode=latest
    EXIT_CODE=$?
    echo "===== SCRIPT EXIT CODE: $EXIT_CODE at $(date) ====="
    # Persist the WandB run ID so the next retry (or next SLURM job) continues
    # in the same WandB run rather than starting a new one.
    save_wandb_run_id "$WANDB_RUN_ID_FILE"
    echo "Pruning old checkpoints (keeping latest 3)..."
    prune_checkpoints "$SWESMITH_CKPT_PATH" 3
    if [ "$EXIT_CODE" -eq 0 ]; then
        echo "✅ Training completed successfully!"
        break
    fi
    echo "⚠️  Training exited with code $EXIT_CODE — checking if job still has time..."
    TIME_LEFT=$(squeue -j "$SLURM_JOB_ID" -h -o "%L" 2>/dev/null || echo "0:00")
    echo "Time left in job: $TIME_LEFT"
    # Convert to seconds; if < 10 min remaining, stop retrying
    SECONDS_LEFT=$(echo "$TIME_LEFT" | awk -F: '{
        if (NF==3) print $1*3600+$2*60+$3
        else if (NF==2) print $1*60+$2
        else print 0}')
    if [ "$SECONDS_LEFT" -lt 600 ]; then
        echo "❌ Less than 10 min remaining — not retrying."
        break
    fi
    echo "🔄 Retrying in 30 seconds..."
    sleep 30
done

echo ""
echo "========================================="
echo "Training session ended"
echo "========================================="
echo "Exit code: $EXIT_CODE"
if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ Training failed with exit code $EXIT_CODE"
    echo "Check the logs:"
    echo "  - Main log: logs/swesmith-grpo-1gpu-${SLURM_JOB_ID}.out"
    echo "  - Error log: logs/swesmith-grpo-1gpu-${SLURM_JOB_ID}.err"
fi

exit $EXIT_CODE
