#!/bin/bash
#SBATCH --job-name=lexitrust-tests
#SBATCH --account=rrg-bengioy-ad_gpu
#SBATCH --output=logs/tests-%j.out
#SBATCH --error=logs/tests-%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

# Run the unit test suite (no GPU needed).
# Usage: sbatch scripts/run_tests.slurm
#
# On first run this creates .venv and installs the minimal CPU-only deps.
# Heavy training-stack packages (ray, sweagent, skyrl_train, torch, vllm)
# are NOT installed — tests/conftest.py stubs them out automatically.

set -e

# On Compute Canada, SLURM copies the script to a temp dir so $0 is wrong.
# SLURM_SUBMIT_DIR is always the directory from which sbatch was invoked.
cd "$SLURM_SUBMIT_DIR"

mkdir -p logs

echo "=============================="
echo "LexiTrust unit tests"
echo "Job: $SLURM_JOB_ID  Node: $(hostname)"
echo "=============================="

# ── Load Python 3.12 (Compute Canada module system) ──────────────────────────
module load python/3.12

# ── Create venv if it doesn't exist ──────────────────────────────────────────
if [ ! -f .venv/bin/activate ]; then
    echo "Creating .venv …"
    python -m venv .venv
fi
source .venv/bin/activate

# ── Install minimal deps (only what the pure-Python tests actually need) ──────
# Heavy packages (ray, sweagent, skyrl_train, torch, vllm) are stubbed in
# tests/conftest.py — no need to install them for unit tests.
python -m pip install --quiet --upgrade pip
python -m pip install --quiet \
    pytest \
    pytest-cov \
    mcp \
    numpy \
    pyyaml

# Install the subagent_rlvf package itself (no heavy deps)
python -m pip install --quiet --no-deps -e .

echo ""
python -m pytest tests/ -v --tb=short --no-cov
echo ""
echo "All tests done."
