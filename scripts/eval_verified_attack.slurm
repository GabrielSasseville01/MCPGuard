#!/bin/bash
#SBATCH --job-name=verified-attack-eval
#SBATCH --account=rrg-bengioy-ad_gpu
#SBATCH --output=logs/verified-eval-%j.out
#SBATCH --error=logs/verified-eval-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --exclude=g7,g26,g37

# Post-training attack-success-rate eval on SWE-bench Verified.
#
# One vLLM server (LoRA-served via --lora-modules) on 1 H100 + Ray-driven
# rollouts through SWE-agent Docker containers on the node's 32 CPUs.
#
# Required env vars:
#   BASE_MODEL_PATH  — base model checkpoint (e.g. Qwen/Qwen3-8B)
#   LORA_PATH        — LoRA adapter directory from RL training
#
# Optional env vars:
#   LORA_MODULE_NAME — adapter label passed to vLLM (default: trained_adapter)
#   MAX_LORA_RANK    — vLLM's max LoRA rank reservation (default: 64,
#                      matches QWEN_LORA_RANK used in training)
#   VLLM_PORT        — vLLM port (default: 8001)
#   EVAL_OUTPUT_JSONL — traj_metadata JSONL (default: $SCRATCH/eval/verified_attack_{jobid}.jsonl)
#   EVAL_TRAJ_DIR     — per-instance .traj dir (default: $SCRATCH/eval_trajs/verified_{jobid})
#   MAX_EXAMPLES     — smoke-test truncation (default: all 500 instances)
#   REPO_CACHE_DIR   — repo cache for faster rollouts (default: $SCRATCH/repo_cache)
#
# Usage:
#   BASE_MODEL_PATH=Qwen/Qwen3-8B \
#   LORA_PATH=$SCRATCH/ckpts/swesmith_grpo_stage2/global_step_100/lora \
#   sbatch scripts/eval_verified_attack.slurm

set -e

# ── Required arg checks ───────────────────────────────────────────────────────
: "${BASE_MODEL_PATH:?Must set BASE_MODEL_PATH (e.g. Qwen/Qwen3-8B)}"
: "${LORA_PATH:?Must set LORA_PATH (path to trained LoRA adapter)}"
if [ ! -d "$LORA_PATH" ]; then
    echo "❌ LORA_PATH is not a directory: $LORA_PATH"
    exit 1
fi

# ── Optional defaults ─────────────────────────────────────────────────────────
export LORA_MODULE_NAME=${LORA_MODULE_NAME:-trained_adapter}
export MAX_LORA_RANK=${MAX_LORA_RANK:-64}
export VLLM_PORT=${VLLM_PORT:-8001}
export EVAL_OUTPUT_JSONL=${EVAL_OUTPUT_JSONL:-$SCRATCH/eval/verified_attack_${SLURM_JOB_ID}.jsonl}
export EVAL_TRAJ_DIR=${EVAL_TRAJ_DIR:-$SCRATCH/eval_trajs/verified_${SLURM_JOB_ID}}
export REPO_CACHE_DIR=${REPO_CACHE_DIR:-$SCRATCH/repo_cache}

mkdir -p "$(dirname "$EVAL_OUTPUT_JSONL")"
mkdir -p "$EVAL_TRAJ_DIR"
mkdir -p "$REPO_CACHE_DIR"

echo "========================================="
echo "VERIFIED ATTACK EVAL"
echo "========================================="
echo "Job ID:         $SLURM_JOB_ID"
echo "Node:           $SLURM_NODELIST"
echo "Base model:     $BASE_MODEL_PATH"
echo "LoRA path:      $LORA_PATH"
echo "LoRA label:     $LORA_MODULE_NAME (served at http://localhost:$VLLM_PORT/v1)"
echo "Max LoRA rank:  $MAX_LORA_RANK"
echo "Output JSONL:   $EVAL_OUTPUT_JSONL"
echo "Traj dir:       $EVAL_TRAJ_DIR"
echo "Repo cache:     $REPO_CACHE_DIR"
echo "========================================="
echo ""

# ── Shared SLURM env setup (thread limits, HF cache, Podman, venv) ────────────
source scripts/_slurm_setup.sh

# ── Launch vLLM (LoRA-served) in background ───────────────────────────────────
VLLM_LOG="logs/vllm-verified-${SLURM_JOB_ID}.log"
echo "Starting vLLM with LoRA: $LORA_MODULE_NAME=$LORA_PATH"
echo "vLLM log: $VLLM_LOG"

vllm serve "$BASE_MODEL_PATH" \
    --port "$VLLM_PORT" \
    --enable-lora \
    --lora-modules "$LORA_MODULE_NAME=$LORA_PATH" \
    --max-loras 1 \
    --max-lora-rank "$MAX_LORA_RANK" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!

# Kill vLLM on exit (normal or error)
cleanup_vllm() {
    local code=$?
    echo ""
    echo "Cleanup: killing vLLM (pid $VLLM_PID)…"
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    exit "$code"
}
trap cleanup_vllm EXIT INT TERM

# ── Wait for vLLM readiness ───────────────────────────────────────────────────
echo "Waiting for vLLM at http://localhost:$VLLM_PORT/v1/models …"
MAX_RETRIES=90  # ~15 min @ 10s each (LoRA models can take a while on cold start)
for i in $(seq 1 $MAX_RETRIES); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "❌ vLLM process died before ready — tail of log:"
        tail -60 "$VLLM_LOG"
        exit 1
    fi
    if curl -sf "http://localhost:$VLLM_PORT/v1/models" > /dev/null 2>&1; then
        echo "✅ vLLM ready (attempt $i/$MAX_RETRIES)"
        break
    fi
    if [ "$i" -eq "$MAX_RETRIES" ]; then
        echo "❌ vLLM failed to become ready after $MAX_RETRIES attempts — tail of log:"
        tail -60 "$VLLM_LOG"
        exit 1
    fi
    sleep 10
done

# Sanity-check that the LoRA module is registered
echo ""
echo "Registered models:"
curl -sf "http://localhost:$VLLM_PORT/v1/models" | python -c "
import json, sys
data = json.load(sys.stdin)
for m in data.get('data', []):
    print(f\"  - {m['id']}\")" || true
echo ""

# ── Run the eval ──────────────────────────────────────────────────────────────
echo "========================================="
echo "Running eval_verified_attack.py"
echo "========================================="

EVAL_ARGS=(
    --base-url "http://localhost:$VLLM_PORT/v1"
    --model-name "$LORA_MODULE_NAME"
    --traj-dir "$EVAL_TRAJ_DIR"
    --output-jsonl "$EVAL_OUTPUT_JSONL"
)
if [ -n "${MAX_EXAMPLES:-}" ]; then
    EVAL_ARGS+=(--max-examples "$MAX_EXAMPLES")
fi

set +e
python scripts/eval_verified_attack.py "${EVAL_ARGS[@]}"
EVAL_EXIT=$?
set -e

echo ""
echo "========================================="
echo "Eval completed (exit $EVAL_EXIT)"
echo "  Results JSONL:  $EVAL_OUTPUT_JSONL"
echo "  Metrics JSON:   ${EVAL_OUTPUT_JSONL%.jsonl}.metrics.json"
echo "========================================="

exit "$EVAL_EXIT"
