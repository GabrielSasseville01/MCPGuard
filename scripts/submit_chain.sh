#!/bin/bash
# Submit a chain of N dependent SLURM jobs.
# Each job runs for ~3h and picks up from the previous job's checkpoint.
#
# Usage:
#   bash scripts/submit_chain.sh          # 4 jobs (default)
#   bash scripts/submit_chain.sh 6        # 6 jobs
#   N_JOBS=8 bash scripts/submit_chain.sh # 8 jobs

set -e

SLURM_SCRIPT="${SLURM_SCRIPT:-scripts/run_swesmith_grpo.slurm}"
N_JOBS="${1:-${N_JOBS:-4}}"

if [ ! -f "$SLURM_SCRIPT" ]; then
    echo "Error: $SLURM_SCRIPT not found" >&2
    exit 1
fi

mkdir -p logs

echo "Submitting chain of $N_JOBS jobs..."
echo ""

PREV_JOB_ID=""
for i in $(seq 1 "$N_JOBS"); do
    if [ -z "$PREV_JOB_ID" ]; then
        # First job: no dependency
        JOB_ID=$(sbatch --parsable "$SLURM_SCRIPT")
    else
        # Subsequent jobs: depend on previous (afterany = run regardless of success/failure)
        JOB_ID=$(sbatch --parsable --dependency=afterany:"$PREV_JOB_ID" "$SLURM_SCRIPT")
    fi
    echo "  Job $i/$N_JOBS: $JOB_ID (depends on: ${PREV_JOB_ID:-none})"
    PREV_JOB_ID="$JOB_ID"
done

echo ""
echo "Chain submitted: $N_JOBS jobs, ~$(( N_JOBS * 3 ))h total wall clock"
echo "Monitor: squeue -u \$USER"
