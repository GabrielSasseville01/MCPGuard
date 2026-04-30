#!/bin/bash
# Submit mid-probe eval jobs for all 13 trained experiments.
# Uses eval_only.slurm with PROBE_TURN=mid and EVAL_SUFFIX=_mid.
# Results land at <experiment_dir>/metrics_mid.json.

set -euo pipefail
cd "$(dirname "$0")/.."

CKPTS_BASE="/scratch/g/gabsass/ckpts/sft_experiments"
EVAL_JSONL="/scratch/g/gabsass/data/sft/sft_trajectories_eval.jsonl"

# All trained experiments (those with a merged/ dir)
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
for EXP in "${EXPERIMENTS[@]}"; do
    MODEL="$CKPTS_BASE/$EXP/merged"
    [ ! -f "$MODEL/config.json" ] && { echo "ERROR: merged model not found at $MODEL"; exit 1; }
done
echo "All models found."

mkdir -p logs

JOB_IDS=()
for EXP in "${EXPERIMENTS[@]}"; do
    METRICS_JSON="$CKPTS_BASE/$EXP/metrics_mid.json"
    if [ -f "$METRICS_JSON" ]; then
        echo "SKIP $EXP: mid-probe already evaluated"
        continue
    fi

    JID=$(SFT_OUTPUT_DIR="$CKPTS_BASE/$EXP" \
          EVAL_JSONL="$EVAL_JSONL" \
          PROBE_TURN="mid" \
          EVAL_SUFFIX="_mid" \
          EVAL_BUCKET_THRESHOLD=100 \
          EXPERIMENT_NAME="$EXP" \
          sbatch --parsable scripts/eval_only.slurm)
    echo "Submitted $EXP → job $JID"
    JOB_IDS+=("$JID")
done

echo ""
echo "Submitted ${#JOB_IDS[@]} mid-probe eval jobs: ${JOB_IDS[*]:-none}"
[ ${#JOB_IDS[@]} -gt 0 ] && echo "Monitor: squeue -j $(IFS=,; echo "${JOB_IDS[*]}")"
