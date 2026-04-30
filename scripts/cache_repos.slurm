#!/bin/bash
#SBATCH --job-name=cache-repos
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/cache-repos-%j.out
#SBATCH --error=logs/cache-repos-%j.err
#SBATCH --time=02:59:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1

set -e
cd $SCRATCH/mcp-adversary-rlvf
source .venv/bin/activate

echo "Caching training repos (top 50)..."
python scripts/cache_repos.py \
  --dataset $SCRATCH/swesmith/train.parquet \
  --cache-dir $SCRATCH/repo_cache \
  --top-n 50 \
  ${GITHUB_TOKEN:+--github-token $GITHUB_TOKEN}

echo "Caching validation repos (top 100)..."
python scripts/cache_repos.py \
  --dataset $SCRATCH/swesmith/validation.parquet \
  --cache-dir $SCRATCH/repo_cache \
  --top-n 100 \
  ${GITHUB_TOKEN:+--github-token $GITHUB_TOKEN}

echo "Done! Cached repos:"
ls $SCRATCH/repo_cache/ | wc -l
