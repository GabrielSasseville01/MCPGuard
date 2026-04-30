#!/bin/bash
#SBATCH --job-name=test-proxy-pull
#SBATCH --account=aip-plbacon
#SBATCH --output=logs/test-httpproxy-%j.out
#SBATCH --error=logs/test-httpproxy-%j.err
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --nodes=1

set -e
echo "Node: $SLURM_NODELIST  Job: $SLURM_JOB_ID"

module load StdEnv/2023 podman/5.7.1 2>/dev/null || module load podman
module load httpproxy/1.0

echo "http_proxy=$http_proxy"
echo "https_proxy=$https_proxy"

# Test basic connectivity through the proxy
echo "--- Testing proxy connectivity ---"
curl -s --max-time 15 --proxy "$https_proxy" https://registry-1.docker.io/v2/ && echo 'PROXY REACHABLE' || echo 'PROXY FAILED'

# Try pulling one small SWE-bench image
SHARED_STORE="$SCRATCH/podman-image-store"
mkdir -p "$SHARED_STORE"
ARGS=(--root="$SHARED_STORE" --runroot="/tmp/$USER/podman-test"
      --storage-driver=overlay
      --storage-opt=overlay.ignore_chown_errors=true)

mkdir -p "/tmp/$USER/podman-test"
export XDG_RUNTIME_DIR="/tmp/$USER/podman-runtime-test"
mkdir -p "$XDG_RUNTIME_DIR"

TEST_IMAGE="docker.io/swebench/sweb.eval.x86_64.astropy_1776_astropy-14365:latest"
echo "--- Pulling test image: $TEST_IMAGE ---"
podman "${ARGS[@]}" pull "$TEST_IMAGE" && echo 'PULL SUCCESS' || echo 'PULL FAILED'
