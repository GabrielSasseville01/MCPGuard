#!/bin/bash
#SBATCH --job-name=lexitrust-tests
#SBATCH --account=rrg-bengioy-ad_gpu
#SBATCH --output=logs/tests-%j.out
#SBATCH --error=logs/tests-%j.err
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

# Run the unit test suite (no GPU needed).
# Usage: sbatch scripts/run_tests.slurm

set -e

mkdir -p logs

cd "$(dirname "$0")/.."

echo "=============================="
echo "LexiTrust unit tests"
echo "Job: $SLURM_JOB_ID  Node: $(hostname)"
echo "=============================="

# Install dev deps if pytest is missing
source .venv/bin/activate
if ! python -m pytest --version &>/dev/null 2>&1; then
    echo "pytest not found — installing dev extras..."
    pip install -e ".[dev]" --quiet
fi

echo ""
python -m pytest tests/ -v --tb=short
echo ""
echo "All tests done."
