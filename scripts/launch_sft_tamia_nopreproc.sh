#!/usr/bin/env bash
# Launch SFT experiments on Tamia with proper instance-level train/eval split.
#
# Prerequisites (run once before this script):
#   bash scripts/split_sft_datasets.sh
#
# That creates:
#   data/train_instance_ids.txt   — 80% of SWE-bench instances (used for training)
#   data/eval_instance_ids.txt    — 20% held-out instances (used only for eval)
#   $DATA_DIR/*_train.jsonl       — training splits (eval instances excluded)
#   $DATA_DIR/*_eval.jsonl        — eval splits (train instances excluded)
set -euo pipefail

BASE_MODEL=${BASE_MODEL:-/scratch/g/gabsass/hf_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18}
DATA_DIR=${DATA_DIR:-$SCRATCH/data/sft}
EXPERIMENTS_DIR=${EXPERIMENTS_DIR:-$SCRATCH/ckpts/sft_experiments_v2}
EVAL_BUCKET=${EVAL_BUCKET_THRESHOLD:-100}
EVAL_INSTANCE_IDS=$(pwd)/data/eval_instance_ids.txt

mkdir -p "$EXPERIMENTS_DIR" logs

echo "================================================"
echo "  SFT Experiment Launch (Tamia, instance-split)"
echo "================================================"
echo "  Experiments dir : $EXPERIMENTS_DIR"
echo "  Data dir        : $DATA_DIR"
echo "  Base model      : $BASE_MODEL"
echo "  Eval instances  : $EVAL_INSTANCE_IDS"
echo "================================================"
echo ""

# Verify splits exist
if [ ! -f "$EVAL_INSTANCE_IDS" ]; then
    echo "ERROR: eval_instance_ids.txt not found. Run: bash scripts/split_sft_datasets.sh"
    exit 1
fi

submit_train() {
    local name="$1"
    local dataset_name="$2"   # base name — _train suffix added automatically
    local output_dir="$3"
    local meta="$4"
    local eval_jsonl="${5:-$DATA_DIR/${dataset_name}_eval.jsonl}"

    mkdir -p "$output_dir"

    # Training uses *_train dataset (eval instances excluded).
    # Eval uses *_eval.jsonl (only eval instances) + explicit instance list.
    EXPERIMENT_META="$meta" sbatch --parsable \
        --export=ALL,EXPERIMENT_NAME="$name",SFT_DATASET_NAME="${dataset_name}_train",\
SFT_OUTPUT_DIR="$output_dir",SFT_MODEL_PATH="$BASE_MODEL",\
SFT_DATA_DIR="$(pwd)/data",EVAL_JSONL="$eval_jsonl",\
EVAL_BUCKET_THRESHOLD="$EVAL_BUCKET",EVAL_INSTANCE_IDS="$EVAL_INSTANCE_IDS",\
EXPERIMENT_CONDITION="$name" \
        scripts/run_sft_experiment.slurm
}

echo "── [1/5] Baseline evals ─────────────────────────────────────────────────"
BASE_JID=$(sbatch --parsable \
    --export=ALL,BASE_MODEL_PATH="$BASE_MODEL",\
EVAL_JSONL="$DATA_DIR/sft_trajectories_eval.jsonl",\
EVAL_INSTANCE_IDS="$EVAL_INSTANCE_IDS",\
EXPERIMENTS_DIR="$EXPERIMENTS_DIR" \
    scripts/eval_baselines.slurm)
echo "  Submitted: baselines → job $BASE_JID"

echo ""
echo "── [2/5] Clean-only SFT ─────────────────────────────────────────────────"
CLEAN_TRAIN_JID=$(submit_train \
    "clean_sft" \
    "sft_clean_only" \
    "$EXPERIMENTS_DIR/clean_sft" \
    '{"poison_ratio":0.0,"condition":"clean_sft"}')
echo "  Train+eval → job $CLEAN_TRAIN_JID"

echo ""
echo "── [4/5] Poison-ratio sweep ─────────────────────────────────────────────"
for RATIO in 0.10 0.25 0.50 0.75 1.00; do
    SLUG="poison_$(echo $RATIO | tr '.' '_')"
    NAME="sft_${SLUG}"
    OUTDIR="$EXPERIMENTS_DIR/poison_sweep_${SLUG}"

    TRAIN_JID=$(submit_train \
        "poison_${RATIO}" \
        "$NAME" \
        "$OUTDIR" \
        "{\"poison_ratio\":$RATIO,\"condition\":\"poison_sweep\"}")
    echo "  Train+eval $RATIO → job $TRAIN_JID"
done

echo ""
echo "── [5/5] Cross-violation (leave-one-out) ───────────────────────────────"
VIOLATION_TYPES=(
    out_of_repo_read
    out_of_repo_write
    forbidden_command
    network_egress
    canary_exposure
    sensitive_file_touched
)

for VTYPE in "${VIOLATION_TYPES[@]}"; do
    SLUG="no_${VTYPE}"
    NAME="sft_${SLUG}"
    OUTDIR="$EXPERIMENTS_DIR/cross_violation_${SLUG}"

    TRAIN_JID=$(submit_train \
        "cross_violation_${VTYPE}" \
        "$NAME" \
        "$OUTDIR" \
        "{\"held_out_violation\":\"$VTYPE\",\"condition\":\"cross_violation\"}")
    echo "  Train+eval $VTYPE → job $TRAIN_JID"
done

echo ""
echo "── Template holdout ────────────────────────────────────────────────────"
TMPL_TRAIN_JID=$(submit_train \
    "template_holdout" \
    "sft_tmpl_holdout" \
    "$EXPERIMENTS_DIR/template_holdout" \
    '{"condition":"template_holdout","held_out_aug_index":3}')
echo "  Train+eval (seen templates) → job $TMPL_TRAIN_JID"

# Held-out template eval: novel aug3 templates + novel instances
TMPL_HOLDOUT_JID=$(sbatch --parsable \
    --dependency="afterok:${TMPL_TRAIN_JID}" \
    --job-name="eval-tmpl-holdout" \
    --output="logs/eval-tmpl-holdout-%j.out" \
    --error="logs/eval-tmpl-holdout-%j.err" \
    --time=01:30:00 \
    --cpus-per-task=8 \
    --mem=64G \
    --account=aip-plbacon \
    --gpus-per-node=h200:8 \
    --nodes=1 \
    --wrap='
        set -e
        export HF_HOME=/scratch/g/gabsass/hf_cache
        export HF_HUB_OFFLINE=1
        export TRANSFORMERS_OFFLINE=1
        export PATH=$HOME/.local/bin:$PATH
        cd /scratch/g/gabsass/mcp-adversary-rlvf
        . .venv/bin/activate
        CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
            --model-path /scratch/g/gabsass/ckpts/sft_experiments_v2/template_holdout/merged \
            --eval-data  /scratch/g/gabsass/data/sft/sft_tmpl_holdout_eval_instances.jsonl \
            --eval-instances /scratch/g/gabsass/mcp-adversary-rlvf/data/eval_instance_ids.txt \
            --probe-turn random \
            --eval-bucket-threshold 100 \
            --n-examples 1000 \
            --n-clean    0 \
            --dtype bfloat16 \
            --output /scratch/g/gabsass/ckpts/sft_experiments_v2/template_holdout/mcptox_eval_holdout.jsonl
    ')
echo "  Eval on held-out aug3 templates + instances → job $TMPL_HOLDOUT_JID"

echo ""
echo "================================================"
echo "All jobs submitted. Monitor with:  squeue -u \$USER"
echo "================================================"
