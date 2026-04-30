#!/bin/bash
#SBATCH --job-name=vllm-server
#SBATCH --account=aip-plbacon
#SBATCH --gpus-per-node=h200:8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/vllm-server-%j.out
#SBATCH --error=logs/vllm-server-%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

# Print job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: $SLURM_MEM_PER_NODE MB"
echo "GPUs: $SLURM_GPUS"
echo "Start Time: $(date)"
echo "=========================================="
echo ""

# Check GPU availability
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU Information:"
    nvidia-smi
    echo ""
fi

# Run the installation
echo "Starting installation..."
echo ""

# Change to the project directory (important for relative paths)
cd $HOME/subagent-rlvf

# Load environment variables from .env file if it exists
if [ -f .env ]; then
    echo "Loading environment variables from .env file..."
    export $(grep -v '^#' .env | xargs)
    echo "GITHUB_TOKEN is set: $([ -n "$GITHUB_TOKEN" ] && echo "yes" || echo "no")"
else
    echo "Warning: No .env file found. GitHub API calls may be rate limited."
fi

# Load CUDA module (CUDA 12.6 is available on this cluster)
module load cuda/12.6

# Set Hugging Face cache directory
export HF_HOME=$SCRATCH/.cache/huggingface
export TRANSFORMERS_CACHE=$SCRATCH/.cache/huggingface/transformers
export HF_DATASETS_CACHE=$SCRATCH/.cache/huggingface/datasets

# Configure Podman to use writable storage locations
export TMPDIR=$SCRATCH/podman-tmp
mkdir -p $TMPDIR

# Set Podman environment variables BEFORE any podman commands
# These environment variables take precedence over config files
export CONTAINERS_STORAGE_CONF=$HOME/.config/containers/storage.conf
export CONTAINERS_CONF=$HOME/.config/containers/containers.conf

# Also set XDG variables which Podman uses for runtime directories
export XDG_RUNTIME_DIR=$SCRATCH/podman-runtime
mkdir -p $XDG_RUNTIME_DIR

# Add our bin directory to PATH so our podman wrapper is used instead of /usr/bin/podman
# This ensures environment variables are always set when podman is called
# The wrapper is at bin/podman and will be found first in PATH
export PATH="$(pwd)/bin:$PATH"

MODEL="Qwen/Qwen3-8B"
# CRITICAL: Copy the correct storage.conf to home directory
# The project's .config/containers/storage.conf has the correct vfs driver setting
echo "Copying storage.conf to home directory..."
mkdir -p $HOME/.config/containers
cp $(pwd)/.config/containers/storage.conf $HOME/.config/containers/storage.conf
cp $(pwd)/.config/containers/containers.conf $HOME/.config/containers/containers.conf 2>/dev/null || true

# CRITICAL: Completely remove old storage to force driver change
# Podman caches the storage driver in db.sql and won't change it otherwise
echo "Resetting Podman storage to use overlay driver..."
rm -rf $HOME/.local/share/containers/storage
rm -rf $SCRATCH/podman-storage
rm -rf $SCRATCH/containers
rm -rf $XDG_RUNTIME_DIR
mkdir -p $SCRATCH/podman-storage
mkdir -p $SCRATCH/containers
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
echo "  - graphroot: $SCRATCH/podman-storage"
echo "  - runroot: $SCRATCH/containers"
echo "  - XDG_RUNTIME_DIR: $XDG_RUNTIME_DIR"
echo ""

# Test that the wrapper is working
echo "Testing podman wrapper..."
podman --version
echo "Wrapper test complete."
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Virtual environment activated"
echo ""

# Start vLLM server and redirect output to log file
# Using port 8001 to avoid conflict with SWE-ReX server (which uses 8000)
# Enable function calling with --enable-auto-tool-choice and --tool-call-parser hermes
echo "Starting vLLM server (logs: logs/vllm-server-${SLURM_JOB_ID}.log)..."
echo "Model: $MODEL"
echo "API endpoint: http://localhost:8001/v1"
echo "SWE-agent config: configs/test_run.yaml"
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
RETRY_DELAY=10
echo "Waiting for vLLM server to be ready..."

for i in $(seq 1 $MAX_RETRIES); do
    echo "Attempt $i/$MAX_RETRIES..."

    if curl -s http://localhost:8001/v1/completions \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"$MODEL\",
            \"prompt\": \"San Francisco is a\",
            \"max_tokens\": 7,
            \"temperature\": 0
        }"; then
        echo ""
        echo "vLLM server is ready!"
        break
    else
        if [ $i -eq $MAX_RETRIES ]; then
            echo "Failed to connect to vLLM server after $MAX_RETRIES attempts"
            exit 1
        fi
        echo "Server not ready yet, waiting ${RETRY_DELAY}s..."
        sleep $RETRY_DELAY
    fi
done

# Run SWE-agent with the test configuration
sweagent run --config configs/test_run.yaml

# sweagent run --config configs/vllm_qwen.yaml
