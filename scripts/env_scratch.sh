#!/usr/bin/env bash
# Source this to use uv cache and venv on $SCRATCH (avoids filling home).
# Usage: source scripts/env_scratch.sh
# Prerequisites: create venv once with:
#   mkdir -p "$SCRATCH/uv-cache"
#   export UV_CACHE_DIR="$SCRATCH/uv-cache"
#   uv venv "$SCRATCH/mcp-adversary-rlvf-venv"
#   uv pip install --python "$SCRATCH/mcp-adversary-rlvf-venv/bin/python" mcp pytest

export SCRATCH="${SCRATCH:-/network/scratch/$(whoami)}"
export UV_CACHE_DIR="${SCRATCH}/uv-cache"
VENV="${SCRATCH}/mcp-adversary-rlvf-venv"
if [[ -x "${VENV}/bin/python" ]]; then
  export PATH="${VENV}/bin:${PATH}"
  echo "Using scratch venv: ${VENV}"
else
  echo "Warning: scratch venv not found at ${VENV}. Create it with the commands in README (Cluster: cache and venv on scratch)."
fi
