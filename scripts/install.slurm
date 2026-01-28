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

# Run make install-dev which will:
# 1. Clone SWE-agent if needed
# 2. Install vLLM with GPU support (A100 detected)
# 3. Install project dependencies
make install-dev
