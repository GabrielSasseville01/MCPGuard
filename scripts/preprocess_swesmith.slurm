#!/bin/bash
#SBATCH --job-name=preprocess-swesmith
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=logs/preprocess-swesmith-%j.out
#SBATCH --error=logs/preprocess-swesmith-%j.err
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --nodes=1

# SWE-smith Dataset Preprocessing Script (SLURM)
#
# This script preprocesses the SWE-smith dataset to SkyRL parquet format.
# It converts 59,136 training examples and 500 validation examples.
#
# The preprocessing includes:
#   - Loading SWE-bench/SWE-smith (train split)
#   - Loading SumanthRH/SWE-bench_Verified (test split for validation)
#   - Converting to SkyRL format with JSON-serialized instance data
#   - Writing to parquet files in $SCRATCH/swesmith
#
# Usage:
#   sbatch scripts/preprocess_swesmith.slurm

set -e  # Exit on error

echo "========================================="
echo "SWE-SMITH DATASET PREPROCESSING"
echo "========================================="
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "CPUs:    $SLURM_CPUS_PER_TASK"
echo "Memory:  $SLURM_MEM_PER_NODE MB"
echo "Time:    4 hours"
echo "========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# ── Hugging Face cache ────────────────────────────────────────────────────────
# Use $SCRATCH for HuggingFace cache to avoid filling up home directory quota
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache/transformers
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
mkdir -p $HF_DATASETS_CACHE

echo "HuggingFace cache directory: $HF_DATASETS_CACHE"
echo ""

# ── Output directory ──────────────────────────────────────────────────────────
# Output parquet files to $SCRATCH to avoid home directory quota issues
export OUTPUT_DIR="${SWESMITH_DATA_DIR:-$SCRATCH/swesmith}"
mkdir -p $OUTPUT_DIR

echo "Output directory: $OUTPUT_DIR"
echo ""

# ── Check disk space ──────────────────────────────────────────────────────────
echo "Checking disk space..."
echo "Home directory:"
df -h ~ | tail -1
echo ""
echo "Scratch directory:"
df -h $SCRATCH | tail -1
echo ""

# ── Activate virtual environment ──────────────────────────────────────────────
echo "Activating virtual environment..."
source .venv/bin/activate
echo "✅ Virtual environment activated"
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo ""

# ── Run preprocessing ─────────────────────────────────────────────────────────
echo "========================================="
echo "Starting preprocessing..."
echo "========================================="
echo "This will process:"
echo "  - Training data: SWE-bench/SWE-smith (59,136 examples)"
echo "  - Validation data: SumanthRH/SWE-bench_Verified (500 examples)"
echo ""
echo "Estimated time: 30-60 minutes"
echo ""

python scripts/preprocess_swesmith.py --output_dir "$OUTPUT_DIR"

EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Preprocessing completed successfully!"
    echo ""
    echo "Output files:"
    ls -lh "$OUTPUT_DIR"/*.parquet 2>/dev/null || echo "No parquet files found"
    echo ""
    echo "Total size:"
    du -sh "$OUTPUT_DIR"
else
    echo "❌ Preprocessing failed with exit code $EXIT_CODE"
    echo "Check the logs for errors:"
    echo "  - Main log: logs/preprocess-swesmith-${SLURM_JOB_ID}.out"
    echo "  - Error log: logs/preprocess-swesmith-${SLURM_JOB_ID}.err"
fi
echo "========================================="

exit $EXIT_CODE
