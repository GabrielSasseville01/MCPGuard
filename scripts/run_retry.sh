#!/bin/bash
# Retry loop for GRPO training on compute node.
# Run via: srun --nodes=1 --ntasks=1 bash scripts/run_retry.sh
# (srun ensures this runs on the allocated compute node, not the login node)

set -u
cd /home/doseok/subagent-rlvf

LOG="logs/salloc_debug_run.log"
mkdir -p logs

echo "=== Retry loop started on $(hostname) at $(date) ===" | tee -a "$LOG"

while true; do
    # Kill any stale Ray GCS server from a previous failed run
    pkill -u "$USER" -f gcs_server 2>/dev/null && echo "Killed stale gcs_server" | tee -a "$LOG" || true
    sleep 2

    # Run the SLURM-style training script, capturing its exit code correctly
    bash scripts/run_swesmith_grpo.slurm 2>&1 | tee -a "$LOG"
    EXIT=${PIPESTATUS[0]}

    echo "===== SCRIPT EXIT CODE: $EXIT at $(date) =====" | tee -a "$LOG"

    if [ "$EXIT" -eq 0 ]; then
        echo "Training completed successfully!" | tee -a "$LOG"
        break
    fi

    echo "Script failed (exit $EXIT). Sleeping 30s then retrying..." | tee -a "$LOG"
    sleep 30
done

