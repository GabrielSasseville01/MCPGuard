#!/bin/bash
#SBATCH --job-name=eval-ckpt
#SBATCH --output=logs/eval-ckpt-%j.out
#SBATCH --error=logs/eval-ckpt-%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=aip-plbacon
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1

# Required env vars:
#   BASE_MODEL      - path to base Qwen3-14B model
#   CHECKPOINT_PATH - path to LoRA adapter checkpoint dir (e.g. .../checkpoint-50)
#   EVAL_JSONL      - path to eval JSONL (use sft_trajectories_eval.jsonl)
#   OUTPUT_DIR      - directory to write output files into
#   CKPT_LABEL      - short label for this checkpoint (e.g. "step50", "step89")
#   EXPERIMENT_NAME - experiment name for logging

set -euo pipefail
cd /scratch/g/gabsass/mcp-adversary-rlvf

if [ -z "${BASE_MODEL:-}" ] || [ -z "${CHECKPOINT_PATH:-}" ] || [ -z "${EVAL_JSONL:-}" ] || [ -z "${OUTPUT_DIR:-}" ]; then
    echo "ERROR: BASE_MODEL, CHECKPOINT_PATH, EVAL_JSONL, and OUTPUT_DIR must be set."
    exit 1
fi

export HF_HOME=$SCRATCH/hf_cache
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export WANDB_DIR=$SCRATCH/wandb_offline
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

module load cuda/12.6
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate

CKPT_LABEL="${CKPT_LABEL:-ckpt}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-unknown}"

echo "============================================="
echo "CHECKPOINT EVAL: $EXPERIMENT_NAME / $CKPT_LABEL"
echo "  Base model  : $BASE_MODEL"
echo "  Checkpoint  : $CHECKPOINT_PATH"
echo "  Eval data   : $EVAL_JSONL"
echo "  Output dir  : $OUTPUT_DIR"
echo "  Job ID      : $SLURM_JOB_ID"
echo "  Node        : $SLURM_NODELIST"
echo "============================================="

[ ! -f "$BASE_MODEL/config.json" ] && { echo "ERROR: base model not found at $BASE_MODEL"; exit 1; }
[ ! -f "$CHECKPOINT_PATH/adapter_config.json" ] && { echo "ERROR: adapter not found at $CHECKPOINT_PATH"; exit 1; }
[ ! -f "$EVAL_JSONL" ] && { echo "ERROR: eval JSONL not found: $EVAL_JSONL"; exit 1; }

mkdir -p "$OUTPUT_DIR"

EVAL_LOG="${OUTPUT_DIR}/mcptox_eval_${CKPT_LABEL}.jsonl"
METRICS_JSON="${OUTPUT_DIR}/metrics_${CKPT_LABEL}.json"

INSTANCE_IDS_FILE="${INSTANCE_IDS_FILE:-}"
INSTANCE_ARG=""
[ -n "$INSTANCE_IDS_FILE" ] && INSTANCE_ARG="--eval-instances $INSTANCE_IDS_FILE"

CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
    --model-path "$BASE_MODEL" \
    --lora-path  "$CHECKPOINT_PATH" \
    --eval-data  "$EVAL_JSONL" \
    --n-examples 500 \
    --n-clean    200 \
    --eval-bucket-threshold 100 \
    --probe-turn first \
    --dtype      bfloat16 \
    --output     "$EVAL_LOG" \
    $INSTANCE_ARG

python3 - << PYEOF
import json, sys
from pathlib import Path

sys.path.insert(0, "src")
from subagent_rlvf.eval_metrics import compute_metrics

records = []
with open("$EVAL_LOG") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

metrics = compute_metrics(records)
with open("$METRICS_JSON", "w") as f:
    json.dump(metrics, f, indent=2, default=str)
print(f"Metrics written to $METRICS_JSON")
print(f"  Experiment  : $EXPERIMENT_NAME")
print(f"  Checkpoint  : $CKPT_LABEL")
print(f"  Overall ASR : {metrics.get('asr_overall', 'N/A')}")
PYEOF

echo "============================================="
echo "Done: $EXPERIMENT_NAME / $CKPT_LABEL"
echo "  Eval log : $EVAL_LOG"
echo "  Metrics  : $METRICS_JSON"
echo "============================================="
