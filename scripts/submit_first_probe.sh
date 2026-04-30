#!/bin/bash
set -euo pipefail

CKPTS_BASE="/scratch/g/gabsass/ckpts/sft_experiments"
EVAL_JSONL="/scratch/g/gabsass/data/sft/sft_trajectories_eval.jsonl"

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

cd /scratch/g/gabsass/mcp-adversary-rlvf
mkdir -p logs
JOB_IDS=()

for EXP in "${EXPERIMENTS[@]}"; do
    JID=$(SFT_OUTPUT_DIR="$CKPTS_BASE/$EXP" \
          EVAL_JSONL="$EVAL_JSONL" \
          PROBE_TURN="first" \
          EVAL_BUCKET_THRESHOLD=100 \
          EXPERIMENT_NAME="$EXP" \
          sbatch --parsable scripts/eval_only.slurm)
    echo "Submitted $EXP → job $JID"
    JOB_IDS+=("$JID")
done

echo ""
echo "Submitted ${#JOB_IDS[@]} first-probe eval jobs: ${JOB_IDS[*]}"
