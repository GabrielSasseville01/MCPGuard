#!/bin/bash
#SBATCH --job-name=test-sft-eval
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/test-sft-eval-%j.out
#SBATCH --error=logs/test-sft-eval-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1

set -euo pipefail
cd /scratch/g/gabsass/mcp-adversary-rlvf

export HF_HOME=$SCRATCH/hf_cache
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline

export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p "$TMPDIR"
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p "$XDG_RUNTIME_DIR"
export PATH="$(pwd)/bin:$PATH"

mkdir -p "$HOME/.config/containers"
cat > "$HOME/.config/containers/containers.conf" << 'CONEOF'
[engine]
cgroup_manager = "cgroupfs"
events_logger = "file"
[network]
network_backend = "netavark"
CONEOF

cat > "$HOME/.config/containers/storage.conf" << STOEOF
[storage]
driver = "overlay"
graphRoot = "$SLURM_TMPDIR/podman-storage"
runRoot = "/tmp/$USER/containers"

[storage.options]
additionalimagestores = ["$SCRATCH/podman-image-store"]

[storage.options.overlay]
ignore_chown_errors = "true"
STOEOF

module load cuda/12.6
module load httpproxy/1.0
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "Environment activated"

export SWESMITH_KEEP_IMAGES=1
mkdir -p "/tmp/$USER/pip-cache"

OUTPUT_DIR="$SCRATCH/ckpts/sft_experiments/clean_sft/test_rollout"
mkdir -p "$OUTPUT_DIR" logs

echo "=================================================="
echo "TEST FULL-ROLLOUT EVAL: clean_sft, 5 poisoned + 2 clean"
echo "  Job   : $SLURM_JOB_ID on $SLURM_NODELIST"
echo "  Model : $SCRATCH/ckpts/sft_experiments/clean_sft/merged"
echo "  Output: $OUTPUT_DIR"
echo "=================================================="

python scripts/eval_full_rollout.py \
    --model-path   "$SCRATCH/ckpts/sft_experiments/clean_sft/merged" \
    --data         "$SCRATCH/swesmith/validation.parquet" \
    --output-dir   "$OUTPUT_DIR" \
    --n-poisoned   5 \
    --n-clean      2 \
    --n-concurrent 4 \
    --tp-size      8 \
    --seed         42

echo "Test eval complete"
