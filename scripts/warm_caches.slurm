#!/bin/bash
#SBATCH --job-name=warm-caches
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=logs/warm-caches-%j.out
#SBATCH --error=logs/warm-caches-%j.err
#SBATCH --time=2:59:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1

# Cache Warming Script (SLURM)
#
# This script pre-pulls Docker images and clones git repositories on a CPU node
# to avoid these slow operations during expensive GPU training time.
#
# Usage:
#   sbatch scripts/warm_caches.slurm

set -e  # Exit on error

echo "========================================="
echo "CACHE WARMING (DOCKER + REPOS)"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "CPUs:    $SLURM_CPUS_PER_TASK"
echo "========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# ── Load Podman module ────────────────────────────────────────────────────────
echo "Loading Podman module..."
module load podman/5.7.1
echo "✅ Podman loaded: $(podman --version)"
echo ""

# ── Verify storage configuration ──────────────────────────────────────────────
echo "Checking Podman storage configuration..."
if [ -f ~/.config/containers/storage.conf ]; then
    echo "✅ Storage config found:"
    cat ~/.config/containers/storage.conf
else
    echo "⚠️  No storage.conf found, using defaults"
fi
echo ""
echo "NOTE: Docker images are stored in /tmp/\$USER/podman-storage on each compute node"
echo "This is local to each node, so images need to be pulled on each node separately"
echo ""

# ── Check current quota ────────────────────────────────────────────────────────
echo "Current disk quota:"
quota | grep scratch || true
echo ""

# ── Activate virtual environment ──────────────────────────────────────────────
echo "Activating virtual environment..."
source .venv/bin/activate
echo "✅ Virtual environment activated"
echo ""

# ── Set paths ──────────────────────────────────────────────────────────────────
export SWESMITH_DATA_DIR="${SWESMITH_DATA_DIR:-$SCRATCH/data/swesmith}"
export REPO_CACHE_DIR="${REPO_CACHE_DIR:-$SCRATCH/repo_cache}"

mkdir -p "$REPO_CACHE_DIR"

if [ ! -f "$SWESMITH_DATA_DIR/train.parquet" ]; then
    echo "❌ Dataset not found at $SWESMITH_DATA_DIR/train.parquet"
    echo "Please run: python scripts/preprocess_swesmith.py --output_dir $SWESMITH_DATA_DIR"
    exit 1
fi

echo "✅ Dataset found at $SWESMITH_DATA_DIR"
echo "✅ Cache directory: $REPO_CACHE_DIR"
echo ""

# ── Pre-pull Docker images ─────────────────────────────────────────────────────
echo "========================================="
echo "STEP 1/2: Pre-pulling Docker images..."
echo "========================================="
echo "This will pull the top 100 most common images"
echo "Estimated time: 30-60 minutes"
echo ""

python scripts/prepull_docker_images.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --top-n 100 \
  --skip-existing || echo "⚠️  Some images failed to pull"

echo ""
echo "✅ Docker image pre-pull complete"
echo ""

# ── Cache repositories ─────────────────────────────────────────────────────────
echo "========================================="
echo "STEP 2/2: Caching repositories..."
echo "========================================="
echo "This will clone the top 50 most common repos"
echo "Estimated time: 20-40 minutes"
echo ""

python scripts/cache_repos.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --cache-dir "$REPO_CACHE_DIR" \
  --top-n 50 \
  --github-token "${GITHUB_TOKEN:-}" || echo "⚠️  Some repos failed to cache"

echo ""
echo "✅ Repository caching complete"
echo ""

# ── Final quota check ──────────────────────────────────────────────────────────
echo "========================================="
echo "FINAL STATUS"
echo "========================================="
echo ""
echo "Disk quota:"
quota | grep scratch || true
echo ""

echo "Docker images (on local /tmp):"
du -sh /tmp/$USER/podman-storage 2>/dev/null || echo "No storage found (images are on compute node /tmp)"
echo ""

echo "Repository cache:"
du -sh "$REPO_CACHE_DIR" 2>/dev/null || echo "No cache found"
echo ""

echo "========================================="
echo "✅ Cache warming complete!"
echo "You can now submit the training job:"
echo "  sbatch scripts/run_swesmith_grpo.slurm"
echo "========================================="
