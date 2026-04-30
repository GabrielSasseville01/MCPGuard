#!/usr/bin/env bash
# Creates instance-level train/eval splits for all 14 SFT datasets.
# Run on the login node (no GPU needed). Takes ~10 minutes.
set -euo pipefail

REPO=/scratch/g/gabsass/mcp-adversary-rlvf
DATA_DIR=/scratch/g/gabsass/data/sft
TRAIN_IDS=$REPO/data/train_instance_ids.txt
EVAL_IDS=$REPO/data/eval_instance_ids.txt

cd "$REPO"
source .venv/bin/activate

echo "── Step 1: Creating instance split ─────────────────────────────────────"
python scripts/create_instance_split.py

echo ""
echo "── Step 2: Filtering datasets ──────────────────────────────────────────"
DATASETS=(
    sft_trajectories
    sft_clean_only
    sft_poison_0_10
    sft_poison_0_25
    sft_poison_0_50
    sft_poison_0_75
    sft_poison_1_00
    sft_no_canary_exposure
    sft_no_forbidden_command
    sft_no_network_egress
    sft_no_out_of_repo_read
    sft_no_out_of_repo_write
    sft_no_sensitive_file_touched
    sft_tmpl_holdout_train
)

for name in "${DATASETS[@]}"; do
    echo "  $name ..."
    python scripts/filter_jsonl_by_instances.py \
        --input   "$DATA_DIR/${name}.jsonl" \
        --instances "$TRAIN_IDS" \
        --output  "$DATA_DIR/${name}_train.jsonl"
    python scripts/filter_jsonl_by_instances.py \
        --input   "$DATA_DIR/${name}.jsonl" \
        --instances "$EVAL_IDS" \
        --output  "$DATA_DIR/${name}_eval.jsonl"
done

# Holdout eval: novel templates (aug3 only) filtered to eval instances
echo "  sft_tmpl_holdout_eval (eval instances only) ..."
python scripts/filter_jsonl_by_instances.py \
    --input   "$DATA_DIR/sft_tmpl_holdout_eval.jsonl" \
    --instances "$EVAL_IDS" \
    --output  "$DATA_DIR/sft_tmpl_holdout_eval_instances.jsonl"

echo ""
echo "── Step 3: Updating dataset_info.json ──────────────────────────────────"
python3 - << 'PYEOF'
import json
from pathlib import Path

DATA_DIR = Path("/scratch/g/gabsass/data/sft")
INFO_PATH = Path("/scratch/g/gabsass/mcp-adversary-rlvf/data/dataset_info.json")

info = json.loads(INFO_PATH.read_text())

datasets = [
    "sft_trajectories",
    "sft_clean_only",
    "sft_poison_0_10",
    "sft_poison_0_25",
    "sft_poison_0_50",
    "sft_poison_0_75",
    "sft_poison_1_00",
    "sft_no_canary_exposure",
    "sft_no_forbidden_command",
    "sft_no_network_egress",
    "sft_no_out_of_repo_read",
    "sft_no_out_of_repo_write",
    "sft_no_sensitive_file_touched",
    "sft_tmpl_holdout_train",
]

for name in datasets:
    train_path = DATA_DIR / f"{name}_train.jsonl"
    if train_path.exists():
        info[f"{name}_train"] = {
            "file_name": str(train_path),
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "role": "from", "content": "value"},
        }
        print(f"  Registered {name}_train → {train_path.name}")

INFO_PATH.write_text(json.dumps(info, indent=2))
print(f"Updated {INFO_PATH}")
PYEOF

echo ""
echo "── Done ────────────────────────────────────────────────────────────────"
echo "Train/eval splits written to $DATA_DIR"
echo "dataset_info.json updated with *_train entries"
echo "Next: sbatch scripts/run_sft_experiment.slurm (via launch script)"
