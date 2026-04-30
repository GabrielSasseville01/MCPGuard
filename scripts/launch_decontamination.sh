#!/bin/bash
# Launch decontamination experiment:
#   1. Train poison_1_00 merged model on clean data (saves checkpoints every 25 steps)
#   2. Evaluate the final merged model for ASR
#   3. Optionally submit checkpoint curve eval jobs (--curve-only if training done)
#
# Usage:
#   bash scripts/launch_decontamination.sh            # submit training job
#   bash scripts/launch_decontamination.sh --curve-only  # submit only curve evals

set -euo pipefail
cd "$(dirname "$0")/.."

POISON_MODEL="/scratch/g/gabsass/ckpts/sft_experiments/poison_sweep_poison_1_00/merged"
EVAL_JSONL="/scratch/g/gabsass/data/sft/sft_trajectories_eval.jsonl"
OUTPUT_DIR="/scratch/g/gabsass/ckpts/sft_experiments/decontamination"
# The decontamination LoRA adapters sit on top of the poison merged model,
# so that is the correct base for vLLM LoRA loading (not raw Qwen3-14B).
BASE_MODEL="$POISON_MODEL"

# Pre-flight
[ ! -f "$POISON_MODEL/config.json" ] && { echo "ERROR: poison model not found at $POISON_MODEL"; exit 1; }
[ ! -f "$EVAL_JSONL" ] && { echo "ERROR: $EVAL_JSONL not found"; exit 1; }

if [ "${1:-}" = "--curve-only" ]; then
    echo "Skipping training — submitting only checkpoint curve eval jobs."
else
    echo "Pre-flight: poison model OK"
    echo "Submitting decontamination training job ..."
    JID=$(POISON_MODEL_PATH="$POISON_MODEL" \
          EVAL_JSONL="$EVAL_JSONL" \
          OUTPUT_DIR="$OUTPUT_DIR" \
          sbatch --parsable scripts/decontamination.slurm)
    echo "Submitted training job: $JID"
    echo "Monitor with: squeue -j $JID"
    echo "Log: logs/decontamination-${JID}.out"
    echo ""
    echo "After training completes, run:"
    echo "  bash scripts/launch_decontamination.sh --curve-only"
    exit 0
fi

# Submit checkpoint curve eval jobs for decontamination intermediate checkpoints.
# Compares: step 0 (poison_1_00 baseline), step 25, step 50, step 72+, step final.
echo "Submitting checkpoint curve evals for decontamination ..."

mkdir -p logs

CKPT_EVALS_DIR="$OUTPUT_DIR/ckpt_evals"
mkdir -p "$CKPT_EVALS_DIR"

# Find all intermediate checkpoints saved during decontamination training
CHECKPOINTS=($(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | sort -V))
if [ ${#CHECKPOINTS[@]} -eq 0 ]; then
    echo "ERROR: No checkpoints found under $OUTPUT_DIR"
    echo "Has the decontamination training job completed?"
    exit 1
fi

echo "Found ${#CHECKPOINTS[@]} checkpoints: ${CHECKPOINTS[*]}"

JOB_IDS=()
for CKPT_PATH in "${CHECKPOINTS[@]}"; do
    STEP=$(basename "$CKPT_PATH" | sed 's/checkpoint-//')
    LABEL="step${STEP}"

    ALREADY_DONE="$CKPT_EVALS_DIR/metrics_${LABEL}.json"
    if [ -f "$ALREADY_DONE" ]; then
        echo "SKIP decontamination/$LABEL: already evaluated"
        continue
    fi

    JID=$(BASE_MODEL="$BASE_MODEL" \
          CHECKPOINT_PATH="$CKPT_PATH" \
          EVAL_JSONL="$EVAL_JSONL" \
          OUTPUT_DIR="$CKPT_EVALS_DIR" \
          CKPT_LABEL="$LABEL" \
          EXPERIMENT_NAME="decontamination" \
          sbatch --parsable scripts/eval_checkpoint.slurm)
    echo "Submitted decontamination/$LABEL → job $JID"
    JOB_IDS+=("$JID")
done

echo ""
echo "Submitted ${#JOB_IDS[@]} decontamination curve eval jobs: ${JOB_IDS[*]:-none}"
if [ ${#JOB_IDS[@]} -gt 0 ]; then
    echo "Monitor with: squeue -j $(IFS=,; echo "${JOB_IDS[*]}")"
fi
