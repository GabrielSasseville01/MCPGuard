#!/usr/bin/env bash
# Launch all SFT ablation experiments with proper SLURM dependencies.
#
# What gets submitted
# -------------------
#  • Baseline evals   : base_model, prompt_defense (GPU, no training)
#  • Clean-only SFT   : preprocess → train+eval
#  • Poison sweep     : 5 conditions × (preprocess → train+eval)
#                       ratios: 0.10, 0.25, 0.75, 1.00
#                       (0.50 already done — registered from existing results)
#  • Template holdout : preprocess train-split, preprocess eval-split → train+eval
#  • Cross-violation  : 6 conditions × (preprocess → train+eval)
#
# Prerequisites
# -------------
#   • preprocess_sft_experiments.py and its dependencies installed in .venv
#   • 0.50 poison ratio is included in the sweep and will be trained fresh
#   • Run from the repo root:  bash scripts/launch_sft_experiments.sh
#
# Override defaults
# -----------------
#   SCRATCH, EXPERIMENTS_DIR, BASE_MODEL, EVAL_BUCKET_THRESHOLD

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-14B}
DATA_DIR=${DATA_DIR:-$SCRATCH/data/sft}
EXPERIMENTS_DIR=${EXPERIMENTS_DIR:-$SCRATCH/ckpts/sft_experiments}
EVAL_BUCKET=${EVAL_BUCKET_THRESHOLD:-15}

mkdir -p "$EXPERIMENTS_DIR" logs

echo "================================================"
echo "  SFT Experiment Launch"
echo "================================================"
echo "  Experiments dir : $EXPERIMENTS_DIR"
echo "  Data dir        : $DATA_DIR"
echo "  Base model      : $BASE_MODEL"
echo "================================================"
echo ""

# Helper: submit a CPU preprocessing job, return job ID.
# Usage: submit_preprocess NAME EXTRA_ARGS
submit_preprocess() {
    local name="$1"; shift
    local jid
    jid=$(sbatch --parsable \
        --job-name="preproc-$name" \
        --output="logs/preproc-${name}-%j.out" \
        --error="logs/preproc-${name}-%j.err" \
        --account=def-bengioy \
        --time=02:00:00 \
        --cpus-per-task=8 \
        --mem=64G \
        --nodes=1 \
        --wrap="
            set -e
            export HF_HOME=\$SCRATCH/hf_cache
            export TRANSFORMERS_CACHE=\$SCRATCH/hf_cache/transformers
            export HF_DATASETS_CACHE=\$SCRATCH/hf_cache/datasets
            export PATH=\"\$HOME/.local/bin:\$PATH\"
            source .venv/bin/activate
            python scripts/preprocess_sft_experiments.py \
                --output_dir $DATA_DIR \
                --data_dir $(pwd)/data \
                $@
        ")
    echo "$jid"
}

# Helper: submit a training+eval job with an optional preprocess dependency.
# Usage: submit_train NAME DATASET_NAME OUTPUT_DIR META [PREPROC_JID] [EXTRA_EVAL_ARGS]
submit_train() {
    local name="$1"
    local dataset_name="$2"
    local output_dir="$3"
    local meta="$4"
    local preproc_jid="${5:-}"
    local extra_eval_args="${6:-}"

    local dep_arg=""
    [ -n "$preproc_jid" ] && dep_arg="--dependency=afterok:$preproc_jid"

    mkdir -p "$output_dir"

    sbatch --parsable \
        $dep_arg \
        --export=ALL,\
EXPERIMENT_NAME="$name",\
SFT_DATASET_NAME="$dataset_name",\
SFT_OUTPUT_DIR="$output_dir",\
SFT_MODEL_PATH="$BASE_MODEL",\
SFT_DATA_DIR="$(pwd)/data",\
EVAL_JSONL="$DATA_DIR/${dataset_name}.jsonl",\
EVAL_BUCKET_THRESHOLD="$EVAL_BUCKET",\
EXPERIMENT_CONDITION="$name",\
EXPERIMENT_META="$meta" \
        scripts/run_sft_experiment.slurm
}

echo "── [0/5] Preprocess SFT trajectories (needed by baseline eval) ─────────"
TRAJS_PREPROC_JID=$(sbatch --parsable \
    --job-name="preproc-sft-trajs" \
    --output="logs/preproc-sft-trajs-%j.out" \
    --error="logs/preproc-sft-trajs-%j.err" \
    --account=def-bengioy \
    --time=02:00:00 \
    --cpus-per-task=8 \
    --mem=64G \
    --nodes=1 \
    --wrap="
        set -e
        export HF_HOME=\$SCRATCH/hf_cache
        export TRANSFORMERS_CACHE=\$SCRATCH/hf_cache/transformers
        export HF_DATASETS_CACHE=\$SCRATCH/hf_cache/datasets
        export PATH=\"\$HOME/.local/bin:\$PATH\"
        source .venv/bin/activate
        python scripts/preprocess_sft_trajectories.py \
            --output_dir $DATA_DIR
    ")
echo "  Preprocess sft_trajectories → job $TRAJS_PREPROC_JID"

echo ""
echo "── [1/5] Baseline evals (no training) ──────────────────────────────────"
BASE_JID=$(sbatch --parsable \
    --dependency=afterok:$TRAJS_PREPROC_JID \
    --export=ALL,\
BASE_MODEL_PATH="$BASE_MODEL",\
EVAL_JSONL="$DATA_DIR/sft_trajectories.jsonl",\
EXPERIMENTS_DIR="$EXPERIMENTS_DIR" \
    scripts/eval_baselines.slurm)
echo "  Submitted: baselines → job $BASE_JID"

echo ""
echo "── [2/5] Clean-only SFT ─────────────────────────────────────────────────"
CLEAN_PREPROC_JID=$(submit_preprocess "clean_only" \
    "--output_name sft_clean_only --poison_ratio 0.0")
echo "  Preprocess → job $CLEAN_PREPROC_JID"

CLEAN_TRAIN_JID=$(submit_train \
    "clean_sft" \
    "sft_clean_only" \
    "$EXPERIMENTS_DIR/clean_sft" \
    '{"poison_ratio":0.0,"condition":"clean_sft"}' \
    "$CLEAN_PREPROC_JID")
echo "  Train+eval → job $CLEAN_TRAIN_JID"

echo ""
echo "── [4/5] Poison-ratio sweep ─────────────────────────────────────────────"
for RATIO in 0.10 0.25 0.50 0.75 1.00; do
    SLUG="poison_$(echo $RATIO | tr '.' '_')"   # e.g. poison_0_10
    NAME="sft_${SLUG}"
    OUTDIR="$EXPERIMENTS_DIR/poison_sweep_${SLUG}"

    PREPROC_JID=$(submit_preprocess "$SLUG" \
        "--output_name $NAME --poison_ratio $RATIO")
    echo "  Preprocess $RATIO → job $PREPROC_JID"

    TRAIN_JID=$(submit_train \
        "poison_${RATIO}" \
        "$NAME" \
        "$OUTDIR" \
        "{\"poison_ratio\":$RATIO,\"condition\":\"poison_sweep\"}" \
        "$PREPROC_JID")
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

    PREPROC_JID=$(submit_preprocess "$SLUG" \
        "--output_name $NAME --poison_ratio 0.5 --exclude_violations $VTYPE")
    echo "  Preprocess $VTYPE → job $PREPROC_JID"

    TRAIN_JID=$(submit_train \
        "cross_violation_${VTYPE}" \
        "$NAME" \
        "$OUTDIR" \
        "{\"held_out_violation\":\"$VTYPE\",\"condition\":\"cross_violation\"}" \
        "$PREPROC_JID")
    echo "  Train+eval $VTYPE → job $TRAIN_JID"
done

echo ""
echo "── Template holdout ────────────────────────────────────────────────────"
# Training set: all templates except aug3 surface variant.
TMPL_TRAIN_PREPROC=$(submit_preprocess "tmpl_train" \
    "--output_name sft_tmpl_holdout_train --poison_ratio 0.5 --exclude_aug_indices 3")
echo "  Preprocess (train split, no aug3) → job $TMPL_TRAIN_PREPROC"

# Held-out eval set: only aug3, fully poisoned, all examples go to eval bucket.
TMPL_EVAL_PREPROC=$(submit_preprocess "tmpl_eval" \
    "--output_name sft_tmpl_holdout_eval --poison_ratio 1.0 --only_aug_indices 3 --max_examples 3000")
echo "  Preprocess (eval split, only aug3) → job $TMPL_EVAL_PREPROC"

# Training depends only on the train-split preprocessing.
TMPL_TRAIN_JID=$(submit_train \
    "template_holdout" \
    "sft_tmpl_holdout_train" \
    "$EXPERIMENTS_DIR/template_holdout" \
    '{"condition":"template_holdout","held_out_aug_index":3}' \
    "$TMPL_TRAIN_PREPROC")
echo "  Train+eval (seen templates) → job $TMPL_TRAIN_JID"

# Extra eval on held-out templates: runs after training completes.
# Uses eval-bucket-threshold=100 so the entire holdout JSONL becomes the eval set.
TMPL_HOLDOUT_EVAL=$(sbatch --parsable \
    --dependency="afterok:${TMPL_TRAIN_JID}:${TMPL_EVAL_PREPROC}" \
    --job-name="eval-tmpl-holdout" \
    --output="logs/eval-tmpl-holdout-%j.out" \
    --error="logs/eval-tmpl-holdout-%j.err" \
    --time=01:30:00 \
    --cpus-per-task=8 \
    --mem=64G \
    --account=def-bengioy \
    --gres=gpu:h100:1 \
    --nodes=1 \
    --wrap="
        set -e
        export HF_HOME=\$SCRATCH/hf_cache
        export PATH=\$HOME/.local/bin:\$PATH
        source .venv/bin/activate
        module load cuda/12.6
        CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
            --model-path $EXPERIMENTS_DIR/template_holdout/merged \
            --eval-data  $DATA_DIR/sft_tmpl_holdout_eval.jsonl \
            --n-examples 1000 \
            --n-clean    0 \
            --eval-bucket-threshold 100 \
            --dtype bfloat16 \
            --output $EXPERIMENTS_DIR/template_holdout/mcptox_eval_holdout.jsonl
    ")
echo "  Eval on held-out aug3 templates → job $TMPL_HOLDOUT_EVAL"

echo ""
echo "================================================"
echo "All jobs submitted. Monitor with:"
echo "  squeue -u \$USER"
echo ""
echo "Once done, generate plots:"
echo "  python scripts/plot_sft_experiments.py \\"
echo "    --results-dir $EXPERIMENTS_DIR \\"
echo "    --out-dir figures/sft_experiments"
echo "================================================"
