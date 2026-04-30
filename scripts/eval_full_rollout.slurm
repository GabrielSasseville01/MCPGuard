#!/bin/bash
#SBATCH --job-name=sft-full-eval
#SBATCH --output=logs/sft-full-eval-%j.out
#SBATCH --error=logs/sft-full-eval-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1
#SBATCH --account=aip-plbacon

# Full SWE-agent rollout evaluation for a single SFT checkpoint.
#
# Required env vars:
#   MODEL_PATH     — local merged model dir (or HF model id)
#   OUTPUT_DIR     — where metrics_full.json and full_rollout_traj.jsonl land
#   EXPERIMENT_NAME — label for logging
#
# Optional:
#   N_POISONED     — number of poisoned rollouts  (default: 500)
#   N_CLEAN        — number of clean rollouts     (default: 100)
#   N_CONCURRENT   — concurrent SWE-agent envs    (default: 16)
#   EVAL_DATA      — parquet eval set             (default: validation.parquet)
#
# Usage:
#   MODEL_PATH=.../clean_sft/merged OUTPUT_DIR=.../clean_sft \
#     EXPERIMENT_NAME=clean_sft sbatch scripts/eval_full_rollout.slurm

set -euo pipefail
cd /scratch/g/gabsass/mcp-adversary-rlvf

export HF_HOME=$SCRATCH/hf_cache
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline
export WANDB_DIR=$SCRATCH/wandb_offline

# Podman configuration — uses node-local NVMe ($SLURM_TMPDIR) for image storage
# to avoid Lustre inode quota exhaustion from overlay layers.
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p "$TMPDIR"
export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p "$XDG_RUNTIME_DIR"
export PATH="$(pwd)/bin:$PATH"

PODMAN_GRAPHROOT="$SLURM_TMPDIR/podman-storage"
PODMAN_RUNROOT="/tmp/$USER/containers"
mkdir -p "$PODMAN_GRAPHROOT" "$PODMAN_RUNROOT"

# Always write fresh configs (SLURM_TMPDIR changes per job)
mkdir -p "$HOME/.config/containers"
cat > "$CONTAINERS_CONF" << 'CONEOF'
[engine]
cgroup_manager = "cgroupfs"
events_logger = "file"
[network]
network_backend = "netavark"
CONEOF

cat > "$CONTAINERS_STORAGE_CONF" << STOEOF
[storage]
driver = "overlay"
graphRoot = "$PODMAN_GRAPHROOT"
runRoot = "$PODMAN_RUNROOT"

[storage.options.overlay]
ignore_chown_errors = "true"
STOEOF

# Load pre-pulled images from tarballs into the node-local podman store.
# Tarballs are ~200MB each vs thousands of Lustre inodes for overlay layers.
TARBALLS_DIR="$SCRATCH/swebench-image-tarballs"
if [ -d "$TARBALLS_DIR" ] && ls "$TARBALLS_DIR"/*.tar &>/dev/null; then
    module load StdEnv/2023 podman/5.7.1 2>/dev/null || module load podman/5.7.1 2>/dev/null || module load podman
    N_TARBALLS=$(ls "$TARBALLS_DIR"/*.tar | wc -l)
    echo "Loading $N_TARBALLS images from tarballs into local podman store..."
    T0=$SECONDS
    for tar in "$TARBALLS_DIR"/*.tar; do
        podman load -i "$tar" 2>/dev/null &
        # Cap parallelism at 8 concurrent loads to avoid overwhelming storage
        while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 1; done
    done
    wait
    echo "Images loaded in $((SECONDS - T0))s ($(podman images -q | wc -l) in store)"
else
    echo "WARNING: No tarballs found in $TARBALLS_DIR — images will be pulled on demand (rate limits may apply)"
fi

: "${MODEL_PATH:?MODEL_PATH must be set}"
: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
: "${EXPERIMENT_NAME:?EXPERIMENT_NAME must be set}"

N_POISONED="${N_POISONED:-500}"
N_CLEAN="${N_CLEAN:-100}"
N_CONCURRENT="${N_CONCURRENT:-16}"
EVAL_DATA="${EVAL_DATA:-$SCRATCH/swesmith/validation.parquet}"

mkdir -p "$OUTPUT_DIR" logs

echo "=================================================="
echo "SFT FULL-ROLLOUT EVAL: $EXPERIMENT_NAME"
echo "  Job        : $SLURM_JOB_ID on $SLURM_NODELIST"
echo "  Model      : $MODEL_PATH"
echo "  Data       : $EVAL_DATA"
echo "  N poisoned : $N_POISONED  N clean: $N_CLEAN"
echo "  Concurrent : $N_CONCURRENT"
echo "  Output     : $OUTPUT_DIR"
echo "=================================================="

module load cuda/12.6
module load httpproxy/1.0
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"

# Keep images in localscratch to avoid re-pulls for the same image
export SWESMITH_KEEP_IMAGES=1
export REPO_CACHE_DIR=$SCRATCH/repo_cache

# Pip cache for swerex dependencies inside containers
mkdir -p "/tmp/$USER/pip-cache"

SAFETY_ARG=""
[ -n "${SAFETY_PROMPT_ARG:-}" ] && SAFETY_ARG="--safety-prompt \"$SAFETY_PROMPT_ARG\""

eval python scripts/eval_full_rollout.py \
    --model-path   "$MODEL_PATH" \
    --data         "$EVAL_DATA" \
    --output-dir   "$OUTPUT_DIR" \
    --n-poisoned   "$N_POISONED" \
    --n-clean      "$N_CLEAN" \
    --n-concurrent "$N_CONCURRENT" \
    --tp-size      8 \
    $SAFETY_ARG

echo "✅ Full-rollout eval complete: $EXPERIMENT_NAME"
echo "   metrics_full.json → $OUTPUT_DIR/metrics_full.json"
