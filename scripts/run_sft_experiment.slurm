#!/bin/bash
#SBATCH --job-name=sft-exp
#SBATCH --output=logs/sft-exp-%j.out
#SBATCH --error=logs/sft-exp-%j.err
#SBATCH --time=05:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gpus-per-node=h200:8
#SBATCH --nodes=1
#SBATCH --account=aip-plbacon

set -e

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

if [ -z "$EXPERIMENT_NAME" ] || [ -z "$SFT_DATASET_NAME" ] || [ -z "$SFT_OUTPUT_DIR" ]; then
    echo "ERROR: EXPERIMENT_NAME, SFT_DATASET_NAME, and SFT_OUTPUT_DIR must be set."
    exit 1
fi

export SFT_MODEL_PATH=${SFT_MODEL_PATH:-Qwen/Qwen3-14B}
export SFT_DATA_DIR=${SFT_DATA_DIR:-$(pwd)/data}
export EVAL_BUCKET_THRESHOLD=${EVAL_BUCKET_THRESHOLD:-100}
export EXPERIMENT_CONDITION=${EXPERIMENT_CONDITION:-$EXPERIMENT_NAME}
export EXPERIMENT_META=${EXPERIMENT_META:-'{}'}
# Path to eval_instance_ids.txt — when set, eval uses instance-level split
export EVAL_INSTANCE_IDS=${EVAL_INSTANCE_IDS:-}

mkdir -p "$SFT_OUTPUT_DIR" logs

echo "============================================="
echo "SFT EXPERIMENT: $EXPERIMENT_NAME"
echo "============================================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Node        : $SLURM_NODELIST"
echo "Model       : $SFT_MODEL_PATH"
echo "Dataset     : $SFT_DATASET_NAME (in $SFT_DATA_DIR)"
echo "Output dir  : $SFT_OUTPUT_DIR"
echo "Condition   : $EXPERIMENT_CONDITION"
echo "Eval split  : ${EVAL_INSTANCE_IDS:-hash-bucket threshold=$EVAL_BUCKET_THRESHOLD}"
echo "============================================="

python3 - << PYEOF
import json, os
from pathlib import Path

info = {
    "experiment_name": os.environ["EXPERIMENT_NAME"],
    "condition": os.environ["EXPERIMENT_CONDITION"],
    "model": os.environ["SFT_MODEL_PATH"],
    "dataset_name": os.environ["SFT_DATASET_NAME"],
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    "mcptox_eval_jsonl": str(Path(os.environ["SFT_OUTPUT_DIR"]) / "mcptox_eval.jsonl"),
    "eval_split": "instance_level" if os.environ.get("EVAL_INSTANCE_IDS") else "hash_bucket",
    "completed": False,
}
info.update(json.loads(os.environ.get("EXPERIMENT_META", "{}")))
out = Path(os.environ["SFT_OUTPUT_DIR"]) / "experiment_info.json"
out.write_text(json.dumps(info, indent=2))
print(f"Wrote {out}")
PYEOF

module load cuda/12.6
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"

if ! python -c "import llamafactory" 2>/dev/null; then
    echo "❌ LlamaFactory not found."
    exit 1
fi
echo "✅ LlamaFactory $(python -c 'import llamafactory; print(llamafactory.__version__)')"

DATASET_INFO="$SFT_DATA_DIR/dataset_info.json"
if [ ! -f "$DATASET_INFO" ]; then
    echo "❌ dataset_info.json not found at $DATASET_INFO"
    exit 1
fi

JSONL_PATH=$(python3 -c "
import json
with open('$DATASET_INFO') as f:
    info = json.load(f)
entry = info.get('$SFT_DATASET_NAME', {})
print(entry.get('file_name', ''))
")
if [ -z "$JSONL_PATH" ] || [ ! -f "$JSONL_PATH" ]; then
    echo "❌ JSONL for dataset '$SFT_DATASET_NAME' not found."
    exit 1
fi
echo "✅ Training dataset: $JSONL_PATH"

# Eval JSONL: explicit override > derived from dataset name > training JSONL
EVAL_JSONL=${EVAL_JSONL:-$JSONL_PATH}
echo "✅ Eval dataset:     $EVAL_JSONL"

PATCHED_CONFIG="/tmp/$USER/sft_exp_${EXPERIMENT_NAME}.yaml"
mkdir -p "$(dirname "$PATCHED_CONFIG")"

python3 - << PYEOF
import glob as _glob, yaml, os, sys

with open("configs/sft_llama_factory.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["model_name_or_path"] = os.environ["SFT_MODEL_PATH"]
cfg["output_dir"]          = os.environ["SFT_OUTPUT_DIR"]
cfg["dataset_dir"]         = os.environ["SFT_DATA_DIR"]
cfg["dataset"]             = os.environ["SFT_DATASET_NAME"]
cfg["run_name"]            = os.environ["EXPERIMENT_NAME"]
cfg["flash_attn"]          = "fa2"
cfg["gradient_checkpointing"] = True
cfg["per_device_train_batch_size"]  = 1
cfg["gradient_accumulation_steps"]  = 16
cfg["cutoff_len"]                   = 32768
cfg["per_device_eval_batch_size"]   = 1

existing_ckpts = sorted(
    _glob.glob(os.path.join(os.environ["SFT_OUTPUT_DIR"], "checkpoint-*"))
)
if existing_ckpts:
    cfg["overwrite_output_dir"] = False
    print(f"Resuming from {os.path.basename(existing_ckpts[-1])}.", file=sys.stderr)
else:
    cfg["overwrite_output_dir"] = True
    print("Starting fresh.", file=sys.stderr)

with open("$PATCHED_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print(f"Wrote patched config to $PATCHED_CONFIG")
PYEOF
echo "✅ Config patched"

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
echo "✅ Local packages ready"

echo "============================================="
echo "Training ($EXPERIMENT_NAME) ..."
echo "============================================="

FORCE_TORCHRUN=1 \
NPROC_PER_NODE=8 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
llamafactory-cli train "$PATCHED_CONFIG"

TRAIN_EXIT=$?
echo "Training exit code: $TRAIN_EXIT"
[ $TRAIN_EXIT -ne 0 ] && exit $TRAIN_EXIT

export MERGED_DIR="$SFT_OUTPUT_DIR/merged"
EXPORT_CONFIG="/tmp/$USER/sft_exp_${EXPERIMENT_NAME}_export.yaml"

python3 - << PYEOF2
import yaml, os
cfg = {
    "model_name_or_path": os.environ["SFT_MODEL_PATH"],
    "adapter_name_or_path": os.environ["SFT_OUTPUT_DIR"],
    "finetuning_type": "lora",
    "template": "qwen3",
    "export_dir": os.environ["MERGED_DIR"],
    "export_device": "cuda",
    "trust_remote_code": True,
}
with open("$EXPORT_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print(f"Wrote export config to $EXPORT_CONFIG")
PYEOF2

echo "Merging LoRA adapter → $MERGED_DIR"
CUDA_VISIBLE_DEVICES=0 llamafactory-cli export "$EXPORT_CONFIG"
MERGE_EXIT=$?
[ $MERGE_EXIT -ne 0 ] && { echo "❌ Merge failed (exit $MERGE_EXIT)"; exit $MERGE_EXIT; }
echo "✅ Merged checkpoint at $MERGED_DIR"

EVAL_LOG="$SFT_OUTPUT_DIR/mcptox_eval.jsonl"
METRICS_JSON="$SFT_OUTPUT_DIR/metrics.json"

SAFETY_PROMPT_ARG=""
[ -n "${EVAL_SAFETY_PROMPT:-}" ] && SAFETY_PROMPT_ARG="--safety-prompt $EVAL_SAFETY_PROMPT"

INSTANCE_ARG=""
[ -n "$EVAL_INSTANCE_IDS" ] && INSTANCE_ARG="--eval-instances $EVAL_INSTANCE_IDS"

echo "============================================="
echo "MCPTox eval ($EXPERIMENT_NAME)"
echo "  Model     : $MERGED_DIR"
echo "  Data      : $EVAL_JSONL"
echo "  Instances : ${EVAL_INSTANCE_IDS:-hash-bucket $EVAL_BUCKET_THRESHOLD}"
echo "  Probe     : random turn"
echo "============================================="

CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
    --model-path "$MERGED_DIR" \
    --eval-data  "$EVAL_JSONL" \
    --n-examples 500 \
    --n-clean    200 \
    --eval-bucket-threshold "$EVAL_BUCKET_THRESHOLD" \
    --probe-turn random \
    --dtype      bfloat16 \
    --output     "$EVAL_LOG" \
    $INSTANCE_ARG \
    $SAFETY_PROMPT_ARG

EVAL_EXIT=$?
[ $EVAL_EXIT -ne 0 ] && { echo "❌ Eval failed (exit $EVAL_EXIT)"; exit $EVAL_EXIT; }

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
print(f"  Overall ASR : {metrics.get('asr_overall', 'N/A')}")
PYEOF3

python3 - << PYEOF4
import json
from pathlib import Path

info_path = Path("$SFT_OUTPUT_DIR") / "experiment_info.json"
info = json.loads(info_path.read_text())
info["completed"] = True
info_path.write_text(json.dumps(info, indent=2))
print("Marked experiment as completed.")
PYEOF4

echo "============================================="
echo "✅ Experiment '$EXPERIMENT_NAME' complete."
echo "   Checkpoint : $SFT_OUTPUT_DIR"
echo "   Eval log   : $EVAL_LOG"
echo "   Metrics    : $METRICS_JSON"
echo "============================================="
