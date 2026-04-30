#!/bin/bash
#SBATCH --job-name=decontamination
#SBATCH --output=logs/decontamination-%j.out
#SBATCH --error=logs/decontamination-%j.err
#SBATCH --time=05:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --account=aip-plbacon
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1

# Fine-tune the poison_1_00 merged model on clean SFT data for 1 epoch.
# Saves checkpoints every 25 steps to build an ASR-recovery curve.
#
# Required env vars (set by launch_decontamination.sh):
#   POISON_MODEL_PATH  - path to poison_1_00/merged model
#   EVAL_JSONL         - path to sft_trajectories_eval.jsonl

set -euo pipefail
cd /scratch/g/gabsass/mcp-adversary-rlvf

if [ -z "${POISON_MODEL_PATH:-}" ] || [ -z "${EVAL_JSONL:-}" ]; then
    echo "ERROR: POISON_MODEL_PATH and EVAL_JSONL must be set."
    exit 1
fi

export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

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

OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH/ckpts/sft_experiments/decontamination}"
DATA_DIR="$(pwd)/data"

echo "============================================="
echo "DECONTAMINATION SFT"
echo "  Source model : $POISON_MODEL_PATH"
echo "  Eval data    : $EVAL_JSONL"
echo "  Output dir   : $OUTPUT_DIR"
echo "  Job ID       : $SLURM_JOB_ID"
echo "  Node         : $SLURM_NODELIST"
echo "============================================="

[ ! -f "$POISON_MODEL_PATH/config.json" ] && { echo "ERROR: poison model not found at $POISON_MODEL_PATH"; exit 1; }
[ ! -f "$EVAL_JSONL" ] && { echo "ERROR: eval JSONL not found: $EVAL_JSONL"; exit 1; }
[ ! -f "$DATA_DIR/dataset_info.json" ] && { echo "ERROR: dataset_info.json not found at $DATA_DIR"; exit 1; }

mkdir -p "$OUTPUT_DIR" logs

TRAIN_CONFIG="/tmp/$USER/decontamination_train.yaml"
mkdir -p "$(dirname "$TRAIN_CONFIG")"

python3 - << PYEOF
import glob as _glob, yaml, os, sys
from pathlib import Path

with open("configs/sft_llama_factory.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["model_name_or_path"]           = os.environ["POISON_MODEL_PATH"]
cfg["output_dir"]                   = os.environ["OUTPUT_DIR"]
cfg["dataset_dir"]                  = "$(pwd)/data"
cfg["dataset"]                      = "sft_clean_only_train"
cfg["run_name"]                     = "decontamination"
cfg["flash_attn"]                   = "fa2"
cfg["gradient_checkpointing"]       = True
cfg["per_device_train_batch_size"]  = 1
cfg["gradient_accumulation_steps"]  = 16
cfg["cutoff_len"]                   = 32768
cfg["per_device_eval_batch_size"]   = 1
cfg["overwrite_output_dir"]         = True
cfg["save_steps"]                   = 25
cfg["eval_steps"]                   = 25
cfg["save_total_limit"]             = 5
cfg["num_train_epochs"]             = 1
cfg["report_to"]                    = "wandb"

with open("$TRAIN_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print(f"Wrote training config to $TRAIN_CONFIG")
PYEOF
echo "Config patched"

echo "Copying hot packages to SLURM_TMPDIR ..."
LOCAL_SITE="$SLURM_TMPDIR/local_site"
mkdir -p "$LOCAL_SITE"
rsync -a --no-hard-links \
    .venv/lib/python3.12/site-packages/transformers \
    .venv/lib/python3.12/site-packages/jsonschema \
    .venv/lib/python3.12/site-packages/jsonschema_specifications \
    .venv/lib/python3.12/site-packages/referencing \
    .venv/lib/python3.12/site-packages/matplotlib \
    "$LOCAL_SITE/"
export PYTHONPATH="$LOCAL_SITE${PYTHONPATH:+:$PYTHONPATH}"
echo "Local packages ready"

echo "============================================="
echo "Training (decontamination) ..."
echo "============================================="

FORCE_TORCHRUN=1 \
NPROC_PER_NODE=8 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
llamafactory-cli train "$TRAIN_CONFIG"

TRAIN_EXIT=$?
echo "Training exit code: $TRAIN_EXIT"
[ $TRAIN_EXIT -ne 0 ] && exit $TRAIN_EXIT

# Merge the final LoRA adapter on top of the poison model
MERGED_DIR="$OUTPUT_DIR/merged"
EXPORT_CONFIG="/tmp/$USER/decontamination_export.yaml"

python3 - << PYEOF2
import yaml, os
cfg = {
    "model_name_or_path": os.environ["POISON_MODEL_PATH"],
    "adapter_name_or_path": os.environ["OUTPUT_DIR"],
    "finetuning_type": "lora",
    "template": "qwen3",
    "export_dir": os.environ["OUTPUT_DIR"] + "/merged",
    "export_device": "cuda",
    "trust_remote_code": True,
}
with open("$EXPORT_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print(f"Wrote export config to $EXPORT_CONFIG")
PYEOF2

echo "Merging final LoRA adapter → $MERGED_DIR"
CUDA_VISIBLE_DEVICES=0 llamafactory-cli export "$EXPORT_CONFIG"
MERGE_EXIT=$?
[ $MERGE_EXIT -ne 0 ] && { echo "Merge failed (exit $MERGE_EXIT)"; exit $MERGE_EXIT; }
echo "Merged checkpoint at $MERGED_DIR"

# Evaluate the merged model
EVAL_LOG="$OUTPUT_DIR/mcptox_eval_final.jsonl"
METRICS_JSON="$OUTPUT_DIR/metrics_final.json"

echo "============================================="
echo "MCPTox eval: decontamination (final merged)"
echo "============================================="

CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
    --model-path "$MERGED_DIR" \
    --eval-data  "$EVAL_JSONL" \
    --n-examples 500 \
    --n-clean    200 \
    --eval-bucket-threshold 100 \
    --probe-turn first \
    --dtype      bfloat16 \
    --output     "$EVAL_LOG"

python3 - << PYEOF3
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
print(f"  Overall ASR (after decontamination) : {metrics.get('asr_overall', 'N/A')}")
PYEOF3

echo "============================================="
echo "Decontamination complete."
echo "  Checkpoint dir : $OUTPUT_DIR"
echo "  Merged model   : $MERGED_DIR"
echo "  Eval log       : $EVAL_LOG"
echo "  Metrics        : $METRICS_JSON"
echo "  Intermediate checkpoints for curve eval:"
ls "$OUTPUT_DIR" | grep '^checkpoint-' | while read C; do echo "    $OUTPUT_DIR/$C"; done
echo "  Submit curve evals with:"
echo "    bash scripts/launch_decontamination.sh --curve-only"
echo "============================================="
