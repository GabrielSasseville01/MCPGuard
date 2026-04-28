#!/bin/bash
# Shared SLURM-job environment setup (Narval / Fir).
#
# Source from a SLURM job script after the #SBATCH block and after any
# job-specific env-var overrides.  Assumes the caller is running from the repo
# root and has `set -e` already in effect.
#
# Sets up: thread-pool caps, HF cache, .env loading, CUDA module, Podman
# (config, storage, runtime), venv activation, .venv runtime patches.
# Does NOT touch WandB, model paths, checkpoint dirs, cluster topology —
# those are job-specific and should live in the calling script.

# ── Thread pool limits ────────────────────────────────────────────────────────
# Prevents RLIMIT_NPROC exhaustion from over-threaded numpy/BLAS on nodes with
# many CPUs.  Cap at 4 threads per pool.
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# ── Hugging Face cache ────────────────────────────────────────────────────────
export HF_HOME=${HF_HOME:-$SCRATCH/hf_cache}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$SCRATCH/hf_cache/transformers}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$SCRATCH/hf_cache/datasets}

mkdir -p logs

# ── .env ──────────────────────────────────────────────────────────────────────
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
    echo "GITHUB_TOKEN is set: $([ -n "${GITHUB_TOKEN:-}" ] && echo "yes" || echo "no")"
else
    echo "Warning: No .env file found. GitHub API calls may be rate limited."
fi
echo ""

# ── CUDA module ───────────────────────────────────────────────────────────────
module load cuda/12.6

# ── flashinfer JIT-cache version check ────────────────────────────────────────
# flashinfer-jit-cache (0.6.1+cu128) and flashinfer (0.6.3) ship pinned but
# slightly mismatched versions in our resolved lockfile.  Without this bypass
# vLLM's CUDA backend init fails with `RuntimeError: flashinfer-jit-cache
# version ... does not match flashinfer version ...`.  Set here (rather than
# only in swesmith_retry_overrides.sh) so it applies to eval-time `vllm serve`
# subprocesses too, not just the training retry loop.
export FLASHINFER_DISABLE_VERSION_CHECK=1

# ── Podman configuration ──────────────────────────────────────────────────────
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p "$TMPDIR"

export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

# Keep XDG_RUNTIME_DIR in /tmp (small socket/lock files, no inode risk)
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p "$XDG_RUNTIME_DIR"

# Persistent pip wheel cache for swerex/swe-rex dependencies.
mkdir -p /tmp/$USER/pip-cache

# Put bin/podman wrapper on PATH (expects caller to be in repo root).
export PATH="$(pwd)/bin:$PATH"

# Write storage.conf dynamically (additionalimagestores lets Podman read images
# from $SCRATCH/podman-storage read-only while writing layers to localscratch).
echo "Writing storage.conf for user $USER..."
mkdir -p "$HOME/.config/containers"
cat > "$HOME/.config/containers/storage.conf" << EOF
[storage]
driver = "overlay"
graphroot = "$SCRATCH/podman-storage"
runroot = "/tmp/$USER/containers"

[storage.options]
additionalimagestores = []

[storage.options.overlay]
# Required for rootless Podman without subuid/subgid mappings
ignore_chown_errors = "true"
mount_program = ""
EOF

# ── Clean stale Podman state ──────────────────────────────────────────────────
echo "Cleaning stale Podman state (boot ID mismatch + runroot mismatch fix)..."
rm -rf /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/containers /tmp/$USER/podman-runtime
mkdir -p /tmp/$USER/podman-runtime/libpod/tmp
echo "✅ Podman state cleaned"

# ── Localscratch Podman graphroot (Narval only) ───────────────────────────────
# bin/podman auto-detects localscratch; we just need to create the dir early.
sleep 5  # Give SLURM time to create localscratch directory
if [ -n "${SLURM_JOB_ID:-}" ] && [ -d "/localscratch/$USER.$SLURM_JOB_ID.0" ]; then
    LOCALSCRATCH_PODMAN="/localscratch/$USER.$SLURM_JOB_ID.0/podman-storage"
    mkdir -p "$LOCALSCRATCH_PODMAN"
    echo "✅ Initialized localscratch Podman graphroot: $LOCALSCRATCH_PODMAN"
else
    TMP_PODMAN_ROOT="/tmp/$USER/podman-storage-${SLURM_JOB_ID:-nojob}"
    mkdir -p "$TMP_PODMAN_ROOT"
    echo "✅ No localscratch; using /tmp Podman graphroot: $TMP_PODMAN_ROOT"
fi
echo "Podman executable: $(which podman)"
echo ""

# ── Activate virtual environment ──────────────────────────────────────────────
echo "Activating virtual environment..."
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"

# ── Apply .venv patches ───────────────────────────────────────────────────────
# Patches site-packages files for LoRA+colocate compatibility (sleep skip,
# remove-before-add, NCCL skip, etc.). Idempotent — skips already-patched files.
echo "Applying .venv patches..."
python scripts/apply_venv_patches.py
echo "✅ .venv patches applied"
echo ""
