#!/bin/bash
# Warm all caches for SWE-smith GRPO training
# This script pre-pulls Docker images and clones git repositories to local cache
# to eliminate overhead during training.
#
# Usage:
#   bash scripts/warm_all_caches.sh

set -e

# Default paths (can be overridden by environment variables)
SWESMITH_DATA_DIR="${SWESMITH_DATA_DIR:-$SCRATCH/data/swesmith}"
REPO_CACHE_DIR="${REPO_CACHE_DIR:-$SCRATCH/repo_cache}"

# Configuration
TOP_N_IMAGES=100
TOP_N_REPOS=50

echo "========================================="
echo "WARMING CACHES FOR SWE-SMITH TRAINING"
echo "========================================="
echo "Dataset: $SWESMITH_DATA_DIR"
echo "Repo cache: $REPO_CACHE_DIR"
echo "Top images: $TOP_N_IMAGES"
echo "Top repos: $TOP_N_REPOS"
echo "========================================="
echo ""

# Check if dataset exists
if [ ! -f "$SWESMITH_DATA_DIR/train.parquet" ]; then
    echo "❌ Error: Dataset not found at $SWESMITH_DATA_DIR/train.parquet"
    echo "Please run: python scripts/preprocess_swesmith.py --output_dir $SWESMITH_DATA_DIR"
    exit 1
fi

# Create cache directories
mkdir -p "$REPO_CACHE_DIR"

# Activate virtual environment
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
else
    echo "❌ Error: Virtual environment not found at .venv/bin/activate"
    exit 1
fi

# Load Podman module (for HPC environments)
if command -v module &> /dev/null; then
    echo "Loading Podman module..."
    module load podman/5.7.1 || true
fi

# ── Step 1: Pre-pull Docker images ───────────────────────────────────────────
echo ""
echo "========================================="
echo "Step 1: Pre-pulling Docker images"
echo "========================================="
python scripts/prepull_docker_images.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --top-n $TOP_N_IMAGES \
  --skip-existing

if [ $? -eq 0 ]; then
    echo "✅ Docker images pre-pulled successfully"
else
    echo "⚠️  Some Docker images failed to pull (training will still work but may be slower)"
fi

# ── Step 2: Clone git repositories ───────────────────────────────────────────
echo ""
echo "========================================="
echo "Step 2: Cloning git repositories"
echo "========================================="
python scripts/cache_repos.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --cache-dir "$REPO_CACHE_DIR" \
  --top-n $TOP_N_REPOS \
  --github-token "${GITHUB_TOKEN:-}"

if [ $? -eq 0 ]; then
    echo "✅ Repositories cached successfully"
else
    echo "⚠️  Some repositories failed to cache (training will still work but may be slower)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "========================================="
echo "CACHE WARMING COMPLETE"
echo "========================================="

# Get cache sizes
if command -v du &> /dev/null; then
    echo "Cache sizes:"
    
    # Podman storage size
    if [ -d "$SCRATCH/podman-storage" ]; then
        PODMAN_SIZE=$(du -sh "$SCRATCH/podman-storage" 2>/dev/null | cut -f1)
        echo "  Podman storage: $PODMAN_SIZE"
    fi
    
    # Repo cache size
    if [ -d "$REPO_CACHE_DIR" ]; then
        REPO_SIZE=$(du -sh "$REPO_CACHE_DIR" 2>/dev/null | cut -f1)
        echo "  Repository cache: $REPO_SIZE"
    fi
fi

echo ""
echo "To use these caches during training, ensure these environment variables are set:"
echo "  export REPO_CACHE_DIR=$REPO_CACHE_DIR"
echo ""
echo "The optimized SLURM script already sets these variables automatically."
echo "========================================="

