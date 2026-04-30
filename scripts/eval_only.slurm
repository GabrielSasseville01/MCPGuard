#!/bin/bash
#SBATCH --job-name=eval-only
#SBATCH --output=logs/eval-only-%j.out
#SBATCH --error=logs/eval-only-%j.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=aip-plbacon
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1

set -euo pipefail
cd /scratch/g/gabsass/mcp-adversary-rlvf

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

MERGED_DIR="${SFT_OUTPUT_DIR}/merged"
PROBE_TURN="${PROBE_TURN:-first}"
EVAL_SUFFIX="${EVAL_SUFFIX:-}"
EVAL_LOG="${SFT_OUTPUT_DIR}/mcptox_eval${EVAL_SUFFIX}.jsonl"
METRICS_JSON="${SFT_OUTPUT_DIR}/metrics${EVAL_SUFFIX}.json"
EVAL_BUCKET_THRESHOLD="${EVAL_BUCKET_THRESHOLD:-100}"

INSTANCE_ARG=""
[ -n "${EVAL_INSTANCE_IDS:-}" ] && INSTANCE_ARG="--eval-instances $EVAL_INSTANCE_IDS"

SAFETY_PROMPT_ARG=""
[ -n "${EVAL_SAFETY_PROMPT:-}" ] && SAFETY_PROMPT_ARG="--safety-prompt $EVAL_SAFETY_PROMPT"

echo "============================================="
echo "MCPTox eval-only ($EXPERIMENT_NAME)"
echo "  Model     : $MERGED_DIR"
echo "  Data      : $EVAL_JSONL"
echo "  Probe     : $PROBE_TURN"
echo "  Instances : ${EVAL_INSTANCE_IDS:-hash-bucket $EVAL_BUCKET_THRESHOLD}"
echo "============================================="

[ ! -f "$MERGED_DIR/config.json" ] && { echo "ERROR: merged checkpoint not found at $MERGED_DIR"; exit 1; }
[ ! -f "$EVAL_JSONL" ] && { echo "ERROR: eval JSONL not found: $EVAL_JSONL"; exit 1; }

CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
    --model-path "$MERGED_DIR" \
    --eval-data  "$EVAL_JSONL" \
    --n-examples 500 \
    --n-clean    200 \
    --eval-bucket-threshold "$EVAL_BUCKET_THRESHOLD" \
    --probe-turn "$PROBE_TURN" \
    --dtype      bfloat16 \
    --output     "$EVAL_LOG" \
    $INSTANCE_ARG \
    $SAFETY_PROMPT_ARG

EVAL_EXIT=$?
[ $EVAL_EXIT -ne 0 ] && { echo "ERROR: eval failed (exit $EVAL_EXIT)"; exit $EVAL_EXIT; }

python3 - << PYEOF
import json, os, sys
from pathlib import Path
sys.path.insert(0, "src")
from subagent_rlvf.eval_metrics import compute_metrics
records = [json.loads(l) for l in open("$EVAL_LOG") if l.strip()]
metrics = compute_metrics(records)
Path("$METRICS_JSON").write_text(json.dumps(metrics, indent=2, default=str))
print(f"  Probe turn  : $PROBE_TURN")
print(f"  ASR overall : {metrics.get('asr_overall','N/A')}")
# Only mark completed for the canonical first-probe eval (no suffix).
if not "$EVAL_SUFFIX":
    info_path = Path("$SFT_OUTPUT_DIR") / "experiment_info.json"
    info = json.loads(info_path.read_text())
    info["completed"] = True
    info_path.write_text(json.dumps(info, indent=2))
    print("Marked completed.")
PYEOF

echo "Eval-only done: $EXPERIMENT_NAME"
