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
echo "  - Podman graphroot: ${SLURM_TMPDIR:-/tmp/$USER}/podman-storage (node-local)"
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
# Mila provides cuda/12.6.0 (alias for cudatoolkit/12.6.0).
module load cuda/12.6.0

# ── Podman configuration ─────────────────────────────────────────────────────
# bin/podman (updated) will use $SLURM_TMPDIR/podman-storage as the graphroot.
# Images are pre-loaded from $SCRATCH/image-tars/*.tar (see step below) so no
# network pull is required during trajectory execution.
export TMPDIR=${SLURM_TMPDIR:-/tmp/$USER}/podman-tmp
mkdir -p $TMPDIR

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

# Persistent pip wheel cache (mounted into swerex containers).
mkdir -p /tmp/$USER/pip-cache

export PATH="$(pwd)/bin:$PATH"

# Write storage.conf.  graphroot is a fallback default; the bin/podman wrapper
# always overrides it via --root (using $SLURM_TMPDIR when available).
echo "Writing storage.conf for user $USER..."
mkdir -p $HOME/.config/containers
cat > $HOME/.config/containers/storage.conf << EOF
[storage]
driver = "overlay"
graphroot = "${SLURM_TMPDIR:-/tmp/$USER}/podman-storage"
runroot = "/tmp/$USER/containers"

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings (Mila policy)
ignore_chown_errors = "true"
mount_program = ""
EOF

# ── Clean stale Podman state ──────────────────────────────────────────────────
# Each job gets a fresh $SLURM_TMPDIR, so no stale layers carry over.
# Only clean the /tmp runroot and runtime dirs.
echo "Cleaning stale Podman state..."
rm -rf /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/podman-runtime/libpod/tmp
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
