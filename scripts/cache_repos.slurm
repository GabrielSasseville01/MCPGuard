#!/bin/bash
#SBATCH --job-name=cache-repos
#SBATCH --account=rrg-bengioy-ad
#SBATCH --partition=cpubase_bynode_b1
#SBATCH --output=logs/cache-repos-%j.out
#SBATCH --error=logs/cache-repos-%j.err
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --nodes=1

# Repository Caching Script (SLURM)
#
# This script pre-clones git repositories on a CPU node to avoid cloning
# during expensive GPU training time.
#
# Usage:
#   sbatch scripts/cache_repos.slurm

set -e  # Exit on error

echo "========================================="
echo "REPOSITORY CACHING"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "CPUs:    $SLURM_CPUS_PER_TASK"
echo "========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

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

# ── Check current quota ────────────────────────────────────────────────────────
echo "Current disk quota:"
quota | grep scratch || true
echo ""

# ── Cache repositories ─────────────────────────────────────────────────────────
echo "========================================="
echo "Caching repositories..."
echo "========================================="
echo "This will clone the top 50 most common repos"
echo "Estimated time: 20-40 minutes"
echo ""

python scripts/cache_repos.py \
  --dataset "$SWESMITH_DATA_DIR/train.parquet" \
  --cache-dir "$REPO_CACHE_DIR" \
  --top-n 50 \
  --github-token "${GITHUB_TOKEN:-}"

EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ All repositories cached successfully!"
else
    echo "⚠️  Some repositories failed to cache (exit code: $EXIT_CODE)"
    echo "Training can still proceed, but may be slower for those repos"
fi
echo "========================================="
echo ""

# ── Final quota check ──────────────────────────────────────────────────────────
echo "Final disk quota:"
quota | grep scratch || true
echo ""

# ── Show cache usage ───────────────────────────────────────────────────────────
echo "Repository cache usage:"
du -sh "$REPO_CACHE_DIR" 2>/dev/null || echo "No cache found"
echo ""

echo "========================================="
echo "Repository caching complete!"
echo "You can now submit the training job:"
echo "  sbatch scripts/run_swesmith_grpo.slurm"
echo "========================================="

exit $EXIT_CODE
