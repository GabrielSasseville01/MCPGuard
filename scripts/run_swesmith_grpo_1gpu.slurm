#!/bin/bash
#SBATCH --job-name=swesmith-grpo-1gpu
#SBATCH --account=mila
#SBATCH --output=logs/swesmith-grpo-1gpu-%j.out
#SBATCH --error=logs/swesmith-grpo-1gpu-%j.err
#SBATCH --time=1:59:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:a100l:4
#SBATCH --nodes=1

# SWE-smith GRPO Training Script (SLURM, Mila) — 1x A100L (80 GB) GPU
#
# Mila-specific adaptations vs the 4-GPU Narval script:
#   - account=mila, partition=main (no rrg-bengioy-ad or --exclude)
#   - Single A100L GPU (80 GB VRAM); change to gpu:l40s:1 for 48 GB alternative
#   - No localscratch; bin/podman falls back to /tmp/$USER/podman-storage-$SLURM_JOB_ID
#   - cuda/12.6.0 module name used on Mila (alias for cudatoolkit/12.6.0)
#   - $SLURM_TMPDIR used for trajectories and filtered data (node-local, no quota)
#   - resume_mode=latest so resubmitting after a 24h timeout just resumes
#
# Prerequisites:
#   1. Preprocess the dataset (run once):
#      python scripts/preprocess_swesmith.py --output_dir $SCRATCH/swesmith
#   2. bin/podman wrapper handles Podman module loading automatically.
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
echo "SWE-SMITH GRPO TRAINING (1-GPU, Mila)"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     1x A100L (80 GB)"
echo "Settings:"
echo "  - Podman graphroot: /tmp/$USER/podman-storage-$SLURM_JOB_ID (node-local)"
echo "  - Image cache:      $SCRATCH/podman-storage (additionalimagestores, read-only)"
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
# Mila provides cuda/12.6.0 (alias for cudatoolkit/12.6.0).
module load cuda/12.6.0

# ── Podman configuration ─────────────────────────────────────────────────────
# All Podman temp state lives in /tmp (node-local, no quota).
# bin/podman will select /tmp/$USER/podman-storage-$SLURM_JOB_ID as graphroot
# (no localscratch on Mila).  $SCRATCH/podman-storage serves as a read-only
# additionalimagestores so previously pulled images don't need re-downloading.
export TMPDIR=${SLURM_TMPDIR:-/tmp/$USER}/podman-tmp
mkdir -p $TMPDIR

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

# Persistent pip wheel cache (mounted into swerex containers so packages are
# installed from disk after the first pull, not re-downloaded from PyPI).
mkdir -p /tmp/$USER/pip-cache

export PATH="$(pwd)/bin:$PATH"

# Write storage.conf for Mila.  graphroot here is a fallback default; the
# bin/podman wrapper always overrides it with a per-job /tmp path via --root.
echo "Writing storage.conf for user $USER..."
mkdir -p $HOME/.config/containers
cat > $HOME/.config/containers/storage.conf << EOF
[storage]
driver = "overlay"
graphroot = "/tmp/$USER/podman-storage"
runroot = "/tmp/$USER/containers"

[storage.options]
# Read-only image store: images pulled in earlier jobs remain accessible here
# so the training job does not need to re-pull them from Docker Hub.
additionalimagestores = ["$SCRATCH/podman-storage"]

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings (Mila policy)
ignore_chown_errors = "true"
mount_program = ""
EOF

# ── Clean stale Podman state ───────────────────────────────────────────────────
# Mila has no localscratch, so we only need to clean /tmp and the persistent
# $SCRATCH graphroot (used as additionalimagestores).
echo "Cleaning stale Podman state..."
rm -rf /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/podman-runtime/libpod/tmp
# Clear stale libpod container state from the persistent image store so
# re-submitted jobs don't see ghost containers from a previously killed job.
rm -rf $SCRATCH/podman-storage/libpod
mkdir -p $SCRATCH/podman-storage/libpod
if [ -f "$SCRATCH/podman-storage/db.sql" ]; then
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "DELETE FROM ContainerExitCode; DELETE FROM ContainerVolume; DELETE FROM ContainerDependency; DELETE FROM ContainerExecSession; DELETE FROM ContainerState; DELETE FROM ContainerConfig;" \
        2>/dev/null && echo "  db.sql stale records cleared" \
        || echo "  WARNING: db.sql clear failed (non-fatal)"
    sqlite3 "$SCRATCH/podman-storage/db.sql" \
        "UPDATE DBConfig SET RunRoot='/tmp/$USER/containers', TmpDir='/tmp/$USER/podman-runtime/libpod/tmp';" \
        2>/dev/null && echo "  db.sql RunRoot patched to /tmp" \
        || echo "  WARNING: db.sql patch failed (non-fatal)"
fi
echo "✅ Podman state cleaned"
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

# ── Pre-pull validation Docker images into persistent cache ───────────────────
# SWE-bench evaluation images (e.g. swebench/sweb.eval.x86_64.astropy_1776_*) are
# 3-10 GB each and take 30-45 min to pull from Docker Hub on a compute node.  By
# pulling them once into $SCRATCH/podman-storage before training starts, every
# subsequent job finds them via additionalimagestores and skips the pull entirely.
# This avoids the 2700 s trajectory timeout that fires when an image pull consumes
# the entire per-trajectory budget before any agent steps can execute.
echo "========================================="
echo "Pre-pulling validation Docker images..."
echo "========================================="
PODMAN_BIN=$(command -v podman || true)
if [ -z "$PODMAN_BIN" ]; then
    module load podman 2>/dev/null || true
    PODMAN_BIN=$(command -v podman || true)
fi
if [ -n "$PODMAN_BIN" ]; then
python3 - << PYEOF || echo "⚠️  Image pre-pull encountered errors (non-fatal, training will continue)"
import os, sys, subprocess, json
try:
    import pyarrow.parquet as pq
except ImportError:
    print("pyarrow not available, skipping image pre-pull")
    sys.exit(0)

scratch      = os.environ.get('SCRATCH', '')
val_parquet  = os.path.join(scratch, 'swesmith', 'validation.parquet')
graphroot    = os.path.join(scratch, 'podman-storage')
user         = os.environ.get('USER', 'unknown')
runroot      = f'/tmp/{user}/containers'
podman_bin   = '${PODMAN_BIN}'
os.makedirs(graphroot, exist_ok=True)
os.makedirs(runroot, exist_ok=True)

if not os.path.exists(val_parquet):
    print(f"Validation parquet not found at {val_parquet}, skipping image pre-pull")
    sys.exit(0)

def get_image_name(iid, image_name_field):
    if image_name_field:
        img = str(image_name_field)
        if not img.startswith(('docker.io/', 'quay.io/', 'ghcr.io/')):
            return f"docker.io/{img}"
        return img
    id_docker = iid.replace('__', '_1776_')
    return f"docker.io/swebench/sweb.eval.x86_64.{id_docker}:latest".lower()

table = pq.read_table(val_parquet)
cols  = table.column_names
iids  = table.column('instance_id').to_pylist()
imgs  = table.column('image_name').to_pylist() if 'image_name' in cols else [None] * len(iids)

unique_images = sorted(set(get_image_name(i, m) for i, m in zip(iids, imgs)))
print(f"Found {len(unique_images)} unique validation Docker images to pre-pull")

base_args = [
    podman_bin,
    f'--root={graphroot}',
    f'--runroot={runroot}',
    '--storage-driver=overlay',
    '--storage-opt=overlay.ignore_chown_errors=true',
]

for img in unique_images:
    # Check if already in the persistent store (images list)
    check = subprocess.run(
        base_args + ['image', 'exists', img],
        capture_output=True,
    )
    if check.returncode == 0:
        print(f"  ✅ Already cached: {img}")
        continue
    print(f"  ⬇  Pulling {img} ...")
    result = subprocess.run(
        base_args + ['pull', img],
        timeout=2700,   # 45 min per image
        check=False,
    )
    if result.returncode == 0:
        print(f"  ✅ Pulled: {img}")
    else:
        print(f"  ⚠️  Failed to pull {img} (will retry during trajectory execution)")
print("Image pre-pull complete.")
PYEOF
else
    echo "⚠️  podman not found, skipping image pre-pull (images will be pulled during training)"
fi
echo ""

# ── Filter training data to cached repos ──────────────────────────────────────
# Only keep instances whose repo is in REPO_CACHE_DIR.  Mila compute nodes
# have restricted internet access; filtering avoids 45-minute clone timeouts.
echo "Filtering training data to cached repos..."
FILTERED_DATA_DIR="${SLURM_TMPDIR:-/tmp/$USER}/swesmith_filtered"
mkdir -p "$FILTERED_DATA_DIR"
ln -sf "$SWESMITH_DATA_DIR/validation.parquet" "$FILTERED_DATA_DIR/validation.parquet" 2>/dev/null || true

python3 - << 'PYEOF' || true  # exit 137 (OOM) must not abort via set -e
import os, sys
try:
    import datasets as hf_datasets
    scratch     = os.environ.get('SCRATCH', '')
    repo_cache  = os.path.join(scratch, 'repo_cache')
    train_parquet = os.environ.get('SWESMITH_DATA_DIR',
                                   os.path.join(scratch, 'swesmith')) + '/train.parquet'
    user        = os.environ.get('USER', '')
    slurm_tmp   = os.environ.get('SLURM_TMPDIR', f'/tmp/{user}')
    output_path = f'{slurm_tmp}/swesmith_filtered/train.parquet'
    if os.path.exists(output_path) and os.path.getsize(output_path) > 10_000_000:
        print(f"Filtered data already exists ({os.path.getsize(output_path)//1024//1024} MB), skipping")
        sys.exit(0)
    if not os.path.exists(repo_cache):
        print(f"Repo cache not found at {repo_cache}, skipping filter")
        sys.exit(0)
    cached_dirs = set(os.listdir(repo_cache))
    print(f"Found {len(cached_dirs)} cached repos in {repo_cache}")
    hf_cache = f'{slurm_tmp}/hf_tmp_cache'
    os.makedirs(hf_cache, exist_ok=True)
    os.environ['HF_DATASETS_CACHE'] = hf_cache
    ds = hf_datasets.load_dataset("parquet", data_files=train_parquet, split="train")
    print(f"Original training set: {len(ds)} instances")
    def is_cached(example):
        iid = example['instance_id']
        parts = iid.split('.')
        return len(parts) >= 2 and f"swesmith_{parts[0]}.{parts[1]}" in cached_dirs
    ds_filtered = ds.filter(is_cached, num_proc=4)
    n_repos = len(set(ex['instance_id'].split('.')[0] for ex in ds_filtered))
    print(f"Filtered training set: {len(ds_filtered)} instances from {n_repos} repos")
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

# ── Cluster topology (1 GPU) ──────────────────────────────────────────────────
export NUM_GPUS=1
export NNODES=1
export NUM_INFERENCE_ENGINES=1
export TP_SIZE=1

echo "Cluster topology:"
echo "  NUM_GPUS:              $NUM_GPUS"
echo "  NNODES:                $NNODES"
echo "  NUM_INFERENCE_ENGINES: $NUM_INFERENCE_ENGINES"
echo "  TP_SIZE:               $TP_SIZE"
echo ""

# ── Run GRPO training ─────────────────────────────────────────────────────────
echo "========================================="
echo "Starting GRPO training (1 GPU, Mila)..."
echo "========================================="
echo ""

# All batch/epoch/eval settings are already baked into run_swesmith_grpo_1gpu.sh.
# We only add resume_mode=latest so resubmitting after a 24h wall-clock timeout
# automatically picks up from the last checkpoint.
bash scripts/run_swesmith_grpo_1gpu.sh \
  trainer.resume_mode=latest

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
    echo "Check the logs:"
    echo "  - Main log: logs/swesmith-grpo-1gpu-${SLURM_JOB_ID}.out"
    echo "  - Error log: logs/swesmith-grpo-1gpu-${SLURM_JOB_ID}.err"
fi

exit $EXIT_CODE
