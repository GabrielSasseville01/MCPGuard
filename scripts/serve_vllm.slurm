#!/bin/bash
#SBATCH --job-name=subagent-rlvf-install
#SBATCH --partition=main
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/install-%j.out
#SBATCH --error=logs/install-%j.err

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

module load cuda/12.1.1
# Run make install-dev which will:
# 1. Clone SWE-agent if needed
# 2. Install vLLM with GPU support (A100 detected)
# 3. Install project dependencies
make install-dev

# Start vLLM server and redirect output to log file
echo "Starting vLLM server (logs: logs/vllm-server-${SLURM_JOB_ID}.log)..."
echo "Model: Qwen/Qwen2.5-1.5B-Instruct"
echo "API endpoint: http://localhost:8000/v1"
echo "SWE-agent config: configs/vllm_qwen.yaml"
echo ""
vllm serve Qwen/Qwen2.5-1.5B-Instruct > logs/vllm-server-${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!

# Wait for vLLM server to be ready with retry loop
MAX_RETRIES=30
RETRY_DELAY=10
echo "Waiting for vLLM server to be ready..."

for i in $(seq 1 $MAX_RETRIES); do
    echo "Attempt $i/$MAX_RETRIES..."

    if curl -s http://localhost:8000/v1/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "prompt": "San Francisco is a",
            "max_tokens": 7,
            "temperature": 0
        }'; then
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

sweagent run --config configs/vllm_qwen.yaml
