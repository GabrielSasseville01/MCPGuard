#!/bin/bash
#SBATCH --job-name=prepull-tars
#SBATCH --account=rrg-bengioy-ad
#SBATCH --output=logs/prepull-tars-%j.out
#SBATCH --error=logs/prepull-tars-%j.err
#SBATCH --time=2:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --nodes=1

# Pull all training images and save as tars to $SCRATCH/image-tars/.
# Uses localscratch (fast NVMe) for all temp overlay + blob storage so
# the login node tmpfs is never touched.
#
# Usage:
#   sbatch scripts/prepull_to_tars.slurm

set -euo pipefail

echo "Job $SLURM_JOB_ID on $SLURM_NODELIST — $(date)"
mkdir -p logs

# ── Paths ─────────────────────────────────────────────────────────────────────
LOCALSCRATCH="/localscratch/$USER.$SLURM_JOB_ID.0"
TAR_DIR="$SCRATCH/image-tars"
IMAGE_LIST="$SCRATCH/image-tars-list.txt"
N_WORKERS=8   # parallel pullers

mkdir -p "$TAR_DIR"
mkdir -p "$LOCALSCRATCH"

# ── Podman ────────────────────────────────────────────────────────────────────
module load podman/5.7.1 2>/dev/null || true
REAL_PODMAN=$(which podman 2>/dev/null)
[ -z "$REAL_PODMAN" ] && { echo "ERROR: podman not found"; exit 1; }
echo "Podman: $REAL_PODMAN"

# Put ALL temp I/O on localscratch NVMe (avoids /tmp tmpfs RAM pressure)
export TMPDIR="$LOCALSCRATCH/tmp"
export REGISTRY_AUTH_FILE="$HOME/.config/containers/auth.json"
mkdir -p "$TMPDIR"

echo "TAR_DIR:    $TAR_DIR"
echo "LOCALSCRATCH: $LOCALSCRATCH"
echo "TMPDIR:     $TMPDIR"
echo ""

# ── Build remaining image list ─────────────────────────────────────────────────
if [ ! -f "$IMAGE_LIST" ]; then
    echo "ERROR: $IMAGE_LIST not found"; exit 1
fi

# Filter to only images not yet saved as tars
REMAINING=$(comm -23 \
    <(sort "$IMAGE_LIST") \
    <(ls "$TAR_DIR"/*.tar 2>/dev/null \
        | sed 's|.*/||;s/__latest\.tar//;s/__/\//1' \
        | sort))

TOTAL=$(echo "$REMAINING" | grep -c . || true)
echo "$TOTAL images still needed"

if [ "$TOTAL" -eq 0 ]; then
    echo "All images already saved. Done."
    exit 0
fi

# ── Pull one image: pull → save tar → rmi ─────────────────────────────────────
pull_one() {
    local image="$1"
    local worker="$2"
    local TEMP_ROOT="$LOCALSCRATCH/podman-root-$worker"
    local RUN_ROOT="$LOCALSCRATCH/podman-run-$worker"
    local ARGS=(
        --root="$TEMP_ROOT"
        --runroot="$RUN_ROOT"
        --storage-driver=overlay
        --storage-opt="overlay.ignore_chown_errors=true"
    )
    local FULL="docker.io/$image"
    local TAR_NAME="${image//\//__}:latest.tar"
    TAR_NAME="${TAR_NAME//:/__}"
    local TAR_FILE="$TAR_DIR/$TAR_NAME"

    mkdir -p "$TEMP_ROOT" "$RUN_ROOT"

    if [ -f "$TAR_FILE" ]; then
        echo "[worker-$worker] SKIP $image (tar exists)"
        return 0
    fi

    echo "[worker-$worker] Pulling $image..."
    if ! "$REAL_PODMAN" "${ARGS[@]}" pull "$FULL" 2>&1 | grep -v "^time="; then
        echo "[worker-$worker] FAIL pull $image"
        return 1
    fi

    echo "[worker-$worker] Saving $image → $TAR_FILE"
    if ! "$REAL_PODMAN" "${ARGS[@]}" save --output "$TAR_FILE" "$FULL"; then
        echo "[worker-$worker] FAIL save $image"
        rm -f "$TAR_FILE"
        return 1
    fi

    "$REAL_PODMAN" "${ARGS[@]}" rmi "$FULL" 2>/dev/null || true
    echo "[worker-$worker] DONE $image ($(du -sh "$TAR_FILE" | cut -f1))"
}

export -f pull_one
export REAL_PODMAN TAR_DIR LOCALSCRATCH

# ── Run with GNU parallel ──────────────────────────────────────────────────────
if command -v parallel &>/dev/null; then
    echo "Using GNU parallel with $N_WORKERS workers"
    echo "$REMAINING" | parallel -j "$N_WORKERS" --joblog "$LOCALSCRATCH/parallel.log" \
        pull_one {} {%}
else
    # Fallback: simple round-robin background jobs
    echo "GNU parallel not found — using $N_WORKERS background jobs"
    PIDS=()
    i=0
    while IFS= read -r image; do
        worker=$((i % N_WORKERS))
        pull_one "$image" "$worker" &
        PIDS+=($!)
        i=$((i + 1))
        # Throttle: wait for a slot every N_WORKERS jobs
        if (( i % N_WORKERS == 0 )); then
            wait "${PIDS[@]}"
            PIDS=()
        fi
    done <<< "$REMAINING"
    wait "${PIDS[@]}" 2>/dev/null || true
fi

# ── Summary ───────────────────────────────────────────────────────────────────
SAVED=$(ls "$TAR_DIR"/*.tar 2>/dev/null | wc -l)
echo ""
echo "============================================================"
echo "Done: $SAVED/222 tars in $TAR_DIR"
echo "Finished at $(date)"
echo "============================================================"
