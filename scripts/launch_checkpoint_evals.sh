#!/bin/bash
# Submit checkpoint-50 eval jobs for all trained experiments.
#
# Results are written under $CKPTS_BASE/<experiment>/ckpt_evals/.
# The step-89 (final) results already exist as metrics.json in each experiment dir.
# This script fills in the step-50 point to build the checkpoint curve.

set -euo pipefail
cd "$(dirname "$0")/.."

BASE_MODEL="/scratch/g/gabsass/hf_cache/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18"
CKPTS_BASE="/scratch/g/gabsass/ckpts/sft_experiments"
EVAL_JSONL="/scratch/g/gabsass/data/sft/sft_trajectories_eval.jsonl"

# All trained experiments that have checkpoint-50
EXPERIMENTS=(
    "clean_sft"
    "cross_violation_no_canary_exposure"
    "cross_violation_no_forbidden_command"
    "cross_violation_no_network_egress"
    "cross_violation_no_out_of_repo_read"
    "cross_violation_no_out_of_repo_write"
    "cross_violation_no_sensitive_file_touched"
    "poison_sweep_poison_0_10"
    "poison_sweep_poison_0_25"
    "poison_sweep_poison_0_50"
    "poison_sweep_poison_0_75"
    "poison_sweep_poison_1_00"
    "template_holdout"
)

echo "Pre-flight checks ..."
[ ! -f "$EVAL_JSONL" ] && { echo "ERROR: $EVAL_JSONL not found"; exit 1; }
[ ! -f "$BASE_MODEL/config.json" ] && { echo "ERROR: base model not found at $BASE_MODEL"; exit 1; }

for EXP in "${EXPERIMENTS[@]}"; do
    CKPT_DIR="$CKPTS_BASE/$EXP/checkpoint-50"
    if [ ! -f "$CKPT_DIR/adapter_config.json" ]; then
        echo "SKIP $EXP: checkpoint-50 not found at $CKPT_DIR"
        continue
    fi
done
echo "All checkpoints found."

mkdir -p logs

JOB_IDS=()
for EXP in "${EXPERIMENTS[@]}"; do
    CKPT_DIR="$CKPTS_BASE/$EXP/checkpoint-50"
    [ ! -f "$CKPT_DIR/adapter_config.json" ] && { echo "SKIP $EXP"; continue; }

    OUTPUT_DIR="$CKPTS_BASE/$EXP/ckpt_evals"
    mkdir -p "$OUTPUT_DIR"

    ALREADY_DONE="$OUTPUT_DIR/metrics_step50.json"
    if [ -f "$ALREADY_DONE" ]; then
        echo "SKIP $EXP/step50: already evaluated"
        continue
    fi

    JID=$(BASE_MODEL="$BASE_MODEL" \
          CHECKPOINT_PATH="$CKPT_DIR" \
          EVAL_JSONL="$EVAL_JSONL" \
          OUTPUT_DIR="$OUTPUT_DIR" \
          CKPT_LABEL="step50" \
          EXPERIMENT_NAME="$EXP" \
          sbatch --parsable scripts/eval_checkpoint.slurm)
    echo "Submitted $EXP/step50  → job $JID"
    JOB_IDS+=("$JID")
done

echo ""
echo "Submitted ${#JOB_IDS[@]} checkpoint-50 eval jobs: ${JOB_IDS[*]}"
echo ""
echo "Monitor with:  squeue -j $(IFS=,; echo "${JOB_IDS[*]}")"
echo "Logs under:    logs/eval-ckpt-<jobid>.out"
