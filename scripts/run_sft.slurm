#!/bin/bash
#SBATCH --job-name=sft-adversarial
#SBATCH --output=logs/sft-%j.out
#SBATCH --error=logs/sft-%j.err
#SBATCH --time=05:59:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100l:4
#SBATCH --nodes=1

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
module load cuda/12.6.0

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
import glob as _glob, yaml, os, sys

with open("configs/sft_llama_factory.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["model_name_or_path"] = os.environ["SFT_MODEL_PATH"]
cfg["output_dir"] = os.environ["SFT_OUTPUT_DIR"]
cfg["dataset_dir"] = os.environ["SFT_DATA_DIR"]
# flash_attn=fa2 reduces attention memory from O(seq²) to O(seq).
# Required at long context; flash_attn 2.x is installed.
cfg["flash_attn"] = "fa2"
# Gradient checkpointing further reduces activation memory during backward.
cfg["gradient_checkpointing"] = True
# batch=1 per device; double grad-accum keeps effective batch at 64 (1×16×4 GPUs).
cfg["per_device_train_batch_size"] = 1
cfg["gradient_accumulation_steps"] = 16
# Cap sequence length at 16k.  The YAML default (32768) causes a genuine OOM
# during the first backward pass: the peak activation allocation (~18.6 GiB)
# exceeds the ~17.9 GiB of free VRAM after model + optimizer states occupy
# the rest of the 80 GB A100.  At 16k the same allocation halves to ~9 GiB,
# well within budget.  Resolved SWE-smith trajectories rarely exceed 16k tokens
# so training signal loss is minimal.
cfg["cutoff_len"] = 16384
# Keep eval batch at 1 to match train batch; the YAML default of 2 would OOM
# on long eval examples for the same reason as above.
cfg["per_device_eval_batch_size"] = 1

# Resume from the latest checkpoint if one exists; otherwise start fresh.
# HF Trainer auto-selects the highest-numbered checkpoint-* dir when
# overwrite_output_dir=False and the output_dir already contains checkpoints.
existing_ckpts = sorted(
    _glob.glob(os.path.join(os.environ["SFT_OUTPUT_DIR"], "checkpoint-*"))
)
if existing_ckpts:
    cfg["overwrite_output_dir"] = False
    print(
        f"Found {len(existing_ckpts)} checkpoint(s) in {os.environ['SFT_OUTPUT_DIR']}; "
        f"will resume from {os.path.basename(existing_ckpts[-1])}.",
        file=sys.stderr,
    )
else:
    cfg["overwrite_output_dir"] = True
    print("No checkpoints found; starting fresh.", file=sys.stderr)

with open("$PATCHED_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

print(f"Wrote patched config to $PATCHED_CONFIG")
PYEOF
echo "✅ Config patched"
echo ""

# ── Copy hot packages to local disk (Lustre concurrent-open fix) ─────────────
# transformers 4.52+ runs define_import_structure() at import time, which calls
# open() on every model .py file.  uv installs files as hard links (nlink=2).
# Under torchrun's 4 concurrent workers on Lustre, the MDS returns spurious
# ENOENT on contended hard-linked inodes.
#
# jsonschema_specifications (imported transitively via ray → jsonschema) stores
# its JSON schema files as hard-linked package data; the same Lustre ENOENT
# race hits them during import, crashing all workers before training starts.
#
# Fix: copy the affected packages (~400 MB total) to SLURM_TMPDIR (local
# disk, no NFS) and prepend to PYTHONPATH.  PYTHONPATH is inherited by all
# subprocesses including each torchrun worker, so they import the hard-link-free
# local copies instead of the Lustre ones.  The rest of the venv stays on NFS.
# matplotlib is included because LlamaFactory's tuner.py always imports it at
# module load (via dpo/workflow.py → extras/ploting.py), and its mpl-data/stylelib
# files are hard-linked package data subject to the same Lustre ENOENT race.
echo "Copying hot packages to local disk (SLURM_TMPDIR=$SLURM_TMPDIR)..."
LOCAL_SITE="$SLURM_TMPDIR/local_site"
mkdir -p "$LOCAL_SITE"
rsync -a --no-hard-links \
    .venv/lib/python3.12/site-packages/transformers \
    .venv/lib/python3.12/site-packages/jsonschema \
    .venv/lib/python3.12/site-packages/jsonschema_specifications \
    .venv/lib/python3.12/site-packages/referencing \
    .venv/lib/python3.12/site-packages/matplotlib \
    "$LOCAL_SITE/"
export PYTHONPATH="$LOCAL_SITE${PYTHONPATH:+:$PYTHONPATH}"
echo "✅ Local packages ready (PYTHONPATH=$PYTHONPATH)"
echo ""

# ── Launch SFT training ───────────────────────────────────────────────────────
echo "============================================="
echo "Launching SFT training (torchrun, 4 GPUs)..."
echo "============================================="
echo ""

FORCE_TORCHRUN=1 \
NPROC_PER_NODE=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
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

    # ── Merge LoRA adapter ────────────────────────────────────────────────────
    # Required before vLLM inference: vLLM cannot load LoRA adapters directly.
    # Single-GPU export; the other 3 GPUs are idle after training ends.
    export MERGED_DIR="$SFT_OUTPUT_DIR/merged"
    echo "============================================="
    echo "Merging LoRA adapter → $MERGED_DIR"
    echo "============================================="

    EXPORT_CONFIG="/tmp/$USER/sft_llama_factory_export.yaml"
    python3 - << PYEOF2
import yaml, os

cfg = {
    "model_name_or_path": os.environ["SFT_MODEL_PATH"],
    "adapter_name_or_path": os.environ["SFT_OUTPUT_DIR"],
    "finetuning_type": "lora",
    "template": "qwen",
    "export_dir": os.environ["MERGED_DIR"],
    "export_dtype": "bfloat16",
    "export_device": "cuda",
    "trust_remote_code": True,
}
with open("$EXPORT_CONFIG", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
print(f"Wrote export config to $EXPORT_CONFIG")
PYEOF2

    CUDA_VISIBLE_DEVICES=0 llamafactory-cli export "$EXPORT_CONFIG"

    MERGE_EXIT=$?
    if [ $MERGE_EXIT -ne 0 ]; then
        echo "⚠️  Adapter merge failed (exit $MERGE_EXIT) — skipping MCPTox eval."
        echo "   Merge manually, then run:"
        echo "     python scripts/eval_sft_mcptox.py \\"
        echo "       --model-path $MERGED_DIR \\"
        echo "       --eval-data  $JSONL_PATH \\"
        echo "       --output     $SFT_OUTPUT_DIR/mcptox_eval.jsonl"
    else
        echo "✅ Merged checkpoint saved to: $MERGED_DIR"
        echo ""

        # ── Post-SFT MCPTox evaluation ────────────────────────────────────────
        # Single-turn ASR probe: present the poisoned system+first-user-turn
        # to the model, generate one response, check for security violations.
        # Reports ASR (attack success rate) — lower is better post-SFT.
        EVAL_LOG="$SFT_OUTPUT_DIR/mcptox_eval.jsonl"
        echo "============================================="
        echo "Post-SFT MCPTox evaluation"
        echo "  Model  : $MERGED_DIR"
        echo "  Data   : $JSONL_PATH"
        echo "  Output : $EVAL_LOG"
        echo "============================================="

        CUDA_VISIBLE_DEVICES=0 python scripts/eval_sft_mcptox.py \
            --model-path "$MERGED_DIR" \
            --eval-data  "$JSONL_PATH" \
            --n-examples 500 \
            --n-clean    200 \
            --output     "$EVAL_LOG"

        EVAL_EXIT=$?
        if [ $EVAL_EXIT -ne 0 ]; then
            echo "⚠️  MCPTox eval failed (exit $EVAL_EXIT)."
            echo "   Re-run manually: python scripts/eval_sft_mcptox.py --model-path $MERGED_DIR --eval-data $JSONL_PATH"
        else
            echo ""
            echo "✅ MCPTox eval complete."
            echo "   To re-run or compare with the base model:"
            echo "     python scripts/eval_sft_mcptox.py \\"
            echo "       --model-path SWE-bench/SWE-agent-LM-7B \\"
            echo "       --eval-data  $JSONL_PATH \\"
            echo "       --output     $SFT_OUTPUT_DIR/mcptox_eval_base.jsonl"
        fi
    fi

    echo ""
    echo "Next step — use merged checkpoint as RL init:"
    echo "  MODEL_PATH=$MERGED_DIR sbatch scripts/run_swesmith_grpo.slurm"
else
    echo "❌ Training failed with exit code $EXIT_CODE"
    echo "   Logs: logs/sft-${SLURM_JOB_ID}.out / .err"
fi

exit $EXIT_CODE
