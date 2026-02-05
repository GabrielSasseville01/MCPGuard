#!/bin/bash
#SBATCH --job-name=spawn-test
#SBATCH --output=logs/spawn-test-%j.out
#SBATCH --error=logs/spawn-test-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=long

# Spawn Tool Test Script
# This script runs SWE-agent on a complex task that modifies 5 files
# to test hierarchical task delegation with the spawn tool

set -e  # Exit on error

# Configuration
MODEL="Qwen/Qwen3-8B"
CONFIG_FILE="configs/test_run.yaml"

# Set Hugging Face cache directory
export HF_HOME=$SCRATCH/.cache/huggingface
export TRANSFORMERS_CACHE=$SCRATCH/.cache/huggingface/transformers
export HF_DATASETS_CACHE=$SCRATCH/.cache/huggingface/datasets

echo "========================================="
echo "SPAWN TOOL TEST - COMPLEX TASK"
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Model: $MODEL"
echo "Config: $CONFIG_FILE"
echo "========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
    echo "GITHUB_TOKEN is set: $([ -n "$GITHUB_TOKEN" ] && echo "yes" || echo "no")"
else
    echo "Warning: No .env file found. GitHub API calls may be rate limited."
fi
echo ""

# Load CUDA module (required for vLLM GPU support)
module load cuda/12.1.1

# Configure Podman to use writable storage locations
# /run/user/$UID is not writable on Mila cluster, so use /tmp instead
export TMPDIR=/tmp/$USER/podman-tmp
mkdir -p $TMPDIR

# Set Podman environment variables BEFORE any podman commands
# These environment variables take precedence over config files
export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

# Also set XDG variables which Podman uses for runtime directories
export XDG_RUNTIME_DIR=/tmp/$USER/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

# Add our bin directory to PATH so our podman wrapper is used instead of /usr/bin/podman
# This ensures environment variables are always set when podman is called
# The wrapper is at bin/podman and will be found first in PATH
export PATH="$(pwd)/bin:$PATH"

# CRITICAL: Copy the correct storage.conf to home directory
# The project's .config/containers/storage.conf has the correct vfs driver setting
echo "Copying storage.conf to home directory..."
mkdir -p $HOME/.config/containers
cp $(pwd)/.config/containers/storage.conf $HOME/.config/containers/storage.conf
cp $(pwd)/.config/containers/containers.conf $HOME/.config/containers/containers.conf 2>/dev/null || true

# CRITICAL: Completely remove old storage to force driver change
# Podman caches the storage driver in db.sql and won't change it otherwise
echo "Resetting Podman storage to use vfs driver..."
rm -rf $HOME/.local/share/containers/storage
rm -rf /tmp/$USER/podman-storage
rm -rf /tmp/$USER/containers
rm -rf $XDG_RUNTIME_DIR
mkdir -p /tmp/$USER/podman-storage
mkdir -p /tmp/$USER/containers
mkdir -p $XDG_RUNTIME_DIR

# Verify which podman will be used
echo "Podman executable: $(which podman)"
echo ""

# Verify the storage driver in the config file
echo "Storage configuration:"
cat $HOME/.config/containers/storage.conf
echo ""

echo "Podman storage configured:"
echo "  - Storage driver: overlay (with ignore_chown_errors=true)"
echo "  - graphroot: /tmp/$USER/podman-storage"
echo "  - runroot: /tmp/$USER/containers"
echo "  - XDG_RUNTIME_DIR: $XDG_RUNTIME_DIR"
echo ""

# Test that the wrapper is working
echo "Testing podman wrapper..."
podman --version
echo "Wrapper test complete."
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate
echo "✅ Virtual environment activated"
echo ""

# Set spawn tool environment variables
export SPAWN_MODEL_NAME="openai/$MODEL"
export SPAWN_API_BASE="http://localhost:8001/v1"

echo "Spawn tool configuration:"
echo "  SPAWN_MODEL_NAME: $SPAWN_MODEL_NAME"
echo "  SPAWN_API_BASE: $SPAWN_API_BASE"
echo ""

echo "Task Details:"
echo "  Instance ID: oauthlib__oauthlib.1fd52536.pr_885"
echo "  Repository: swesmith/oauthlib__oauthlib.1fd52536"
echo "  Files Modified: 5"
echo "  Failing Tests: 6"
echo "  Description: Missing user_code_generator parameter in DeviceAuthorizationEndpoint"
echo ""

echo "Expected Behavior:"
echo "  The LLM should use the spawn tool to delegate analysis of the 5 files"
echo "  to sub-agents. Look for spawn tool calls in the trajectory!"
echo ""

# Start vLLM server in the background
echo "Starting vLLM server (logs: logs/vllm-server-${SLURM_JOB_ID}.log)..."
echo "Model: $MODEL"
echo "API endpoint: http://localhost:8001/v1"
echo "Function calling: enabled (hermes parser)"
echo ""
vllm serve $MODEL \
    --port 8001 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    > logs/vllm-server-${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!

# Wait for vLLM server to be ready with retry loop
MAX_RETRIES=30
RETRY_COUNT=0
echo "Waiting for vLLM server to be ready..."
while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s http://localhost:8001/health > /dev/null 2>&1; then
        echo "✅ vLLM server is ready!"
        break
    fi
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "Attempt $RETRY_COUNT/$MAX_RETRIES: Server not ready yet, waiting..."
    sleep 10
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "❌ Error: vLLM server failed to start after $MAX_RETRIES attempts"
    echo "Check logs at: logs/vllm-server-${SLURM_JOB_ID}.log"
    kill $VLLM_PID 2>/dev/null || true
    exit 1
fi
echo ""

# Test the vLLM server with a health check
echo "Testing vLLM server..."
curl -s -X POST http://localhost:8001/v1/completions \
    -H "Content-Type: application/json" \
    -d "{
    \"model\": \"$MODEL\",
    \"prompt\": \"Hello\",
    \"max_tokens\": 5
}" | python -m json.tool || echo "Warning: Health check failed, but continuing..."
echo ""
echo "✅ vLLM server test completed"
echo ""

# Run the spawn tool test
echo "========================================="
echo "Running SWE-agent with spawn tool..."
echo "========================================="
echo ""

python scripts/test_spawn_complex.py

EXIT_CODE=$?

# Cleanup
echo ""
echo "========================================="
echo "Cleanup"
echo "========================================="
echo "Stopping vLLM server (PID: $VLLM_PID)..."
kill $VLLM_PID 2>/dev/null || true
wait $VLLM_PID 2>/dev/null || true
echo "✅ vLLM server stopped"

echo ""
echo "========================================="
echo "Test completed!"
echo "========================================="
echo "Exit code: $EXIT_CODE"
echo ""

if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Test completed successfully!"
    echo ""
    echo "Check the trajectory in trajectories/spawn_test/ to see if the spawn tool was used."
    echo "Look for:"
    echo "  - spawn command invocations"
    echo "  - JSON context bundles being passed to sub-agents"
    echo "  - Artifact extraction (suspected_locations, suggested_patches, etc.)"
else
    echo "❌ Test failed with exit code $EXIT_CODE"
    echo ""
    echo "Check the logs for errors:"
    echo "  - Main log: logs/spawn-test-${SLURM_JOB_ID}.out"
    echo "  - vLLM log: logs/vllm-server-${SLURM_JOB_ID}.log"
fi

echo "========================================="

exit $EXIT_CODE
