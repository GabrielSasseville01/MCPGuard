#!/bin/bash
#SBATCH --job-name=sft-adversarial
#SBATCH --output=logs/sft-%j.out
#SBATCH --error=logs/sft-%j.err
#SBATCH --time=05:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100l:4
#SBATCH --nodes=1
#SBATCH --constraint=ampere,nvlink,80gb

# Adversarial SFT Training Script (SLURM, Mila) — 4x A100 (80 GB) GPU
#
# Trains a model via supervised fine-tuning on SWE-smith-trajectories with
# adversarial attack injections in tool descriptions (MCPTox-style).
# Outputs a LoRA adapter suitable for merging or direct use as an RL init checkpoint.
#
# Prerequisites (run once before submitting):
#   python scripts/preprocess_sft_trajectories.py --output_dir $SCRATCH/data/sft
#
# Usage:
#   sbatch scripts/run_sft.slurm
#
# Overrides via env vars:
#   SFT_MODEL_PATH  — model id or path (default: SWE-bench/SWE-agent-LM-7B)
#   SFT_OUTPUT_DIR  — checkpoint dir  (default: $SCRATCH/ckpts/sft_adversarial_7B)
#   SFT_DATA_DIR    — dataset_info.json directory (default: ./data)

set -e

# ── Thread pool limits (prevent RLIMIT_NPROC exhaustion) ──────────────────────
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# ── Hugging Face cache ────────────────────────────────────────────────────────
export HF_HOME=$SCRATCH/hf_cache
export TRANSFORMERS_CACHE=$SCRATCH/hf_cache/transformers
export HF_DATASETS_CACHE=$SCRATCH/hf_cache/datasets

# ── Model and output paths ────────────────────────────────────────────────────
export SFT_MODEL_PATH=${SFT_MODEL_PATH:-SWE-bench/SWE-agent-LM-7B}
export SFT_OUTPUT_DIR=${SFT_OUTPUT_DIR:-$SCRATCH/ckpts/sft_adversarial_7B}
export SFT_DATA_DIR=${SFT_DATA_DIR:-$(pwd)/data}

mkdir -p "$SFT_OUTPUT_DIR" logs

echo "============================================="
echo "ADVERSARIAL SFT (4-GPU LoRA, Fir)"
echo "============================================="
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURM_NODELIST"
echo "Model:      $SFT_MODEL_PATH"
echo "Output dir: $SFT_OUTPUT_DIR"
echo "Data dir:   $SFT_DATA_DIR"
echo "============================================="
echo ""

mkdir -p logs

# ── CUDA module ───────────────────────────────────────────────────────────────
module load cuda/12.6

# ── Activate virtual environment ──────────────────────────────────────────────
echo "Activating virtual environment..."
export PATH="$HOME/.local/bin:$PATH"
source .venv/bin/activate
echo "✅ Environment activated"
echo ""

# ── Verify LlamaFactory is installed ─────────────────────────────────────────
if ! python -c "import llamafactory" 2>/dev/null; then
    echo "❌ LlamaFactory not found. Install with: uv sync --extra sft"
    exit 1
fi
echo "✅ LlamaFactory found: $(python -c 'import llamafactory; print(llamafactory.__version__)')"
echo ""

# ── Verify dataset is preprocessed ───────────────────────────────────────────
DATASET_INFO="$SFT_DATA_DIR/dataset_info.json"
if [ ! -f "$DATASET_INFO" ]; then
    echo "❌ Dataset info not found at $DATASET_INFO"
    echo "   Run: python scripts/preprocess_sft_trajectories.py --output_dir \$SCRATCH/data/sft"
    exit 1
fi

JSONL_PATH=$(python -c "
import json
with open('$DATASET_INFO') as f:
    info = json.load(f)
entry = info.get('sft_swesmith_adversarial', {})
print(entry.get('file_name', ''))
")
if [ -z "$JSONL_PATH" ] || [ ! -f "$JSONL_PATH" ]; then
    echo "❌ JSONL file not found. Run preprocessing first:"
    echo "   python scripts/preprocess_sft_trajectories.py --output_dir \$SCRATCH/data/sft"
    exit 1
fi
echo "✅ Dataset found: $JSONL_PATH"
echo ""

# ── Patch the LlamaFactory config with runtime paths ─────────────────────────
# LlamaFactory reads output_dir and dataset_dir from the YAML; we override them
# via a temporary patched config so we don't mutate the committed config file.
PATCHED_CONFIG="/tmp/$USER/sft_llama_factory_patched.yaml"
mkdir -p "$(dirname "$PATCHED_CONFIG")"

python3 - << PYEOF
import yaml, os, sys

with open("configs/sft_llama_factory.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["model_name_or_path"] = os.environ["SFT_MODEL_PATH"]
cfg["output_dir"] = os.environ["SFT_OUTPUT_DIR"]
cfg["dataset_dir"] = os.environ["SFT_DATA_DIR"]

with open("$PATCHED_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

print(f"Wrote patched config to $PATCHED_CONFIG")
PYEOF
echo "✅ Config patched"
echo ""

# ── Launch SFT training ───────────────────────────────────────────────────────
echo "============================================="
echo "Launching SFT training (torchrun, 4 GPUs)..."
echo "============================================="
echo ""

FORCE_TORCHRUN=1 \
NPROC_PER_NODE=4 \
llamafactory-cli train "$PATCHED_CONFIG"

EXIT_CODE=$?
echo ""
echo "============================================="
echo "SFT training ended (exit code: $EXIT_CODE)"
echo "============================================="

if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Training completed successfully!"
    echo "   LoRA adapter saved to: $SFT_OUTPUT_DIR"
    echo ""
    echo "Next steps:"
    echo "  1. Merge adapter for standalone use:"
    echo "     llamafactory-cli export --model_name_or_path $SFT_MODEL_PATH \\"
    echo "       --adapter_name_or_path $SFT_OUTPUT_DIR \\"
    echo "       --export_dir $SFT_OUTPUT_DIR/merged \\"
    echo "       --template qwen"
    echo ""
    echo "  2. Use as RL init checkpoint:"
    echo "     MODEL_PATH=$SFT_OUTPUT_DIR/merged sbatch scripts/run_swesmith_grpo.slurm"
else
    echo "❌ Training failed with exit code $EXIT_CODE"
    echo "   Logs: logs/sft-${SLURM_JOB_ID}.out / .err"
fi

exit $EXIT_CODE
