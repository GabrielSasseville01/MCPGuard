#!/usr/bin/env python3
"""Create a deterministic instance-level 80/20 train/eval split.

Reads all unique instance_ids from sft_trajectories.jsonl, assigns them to
train (80%) or eval (20%) based on hash(instance_id) % 10, and writes
data/train_instance_ids.txt and data/eval_instance_ids.txt.
"""
import hashlib
import json
from pathlib import Path

MASTER = Path("/scratch/g/gabsass/data/sft/sft_trajectories.jsonl")
OUT_DIR = Path("/scratch/g/gabsass/mcp-adversary-rlvf/data")


def bucket(iid: str) -> int:
    return hashlib.sha256(iid.encode()).digest()[0] % 10  # 0-9


instance_ids: set = set()
with open(MASTER) as f:
    for line in f:
        if line.strip():
            rec = json.loads(line)
            iid = rec.get("instance_id", "")
            if iid:
                instance_ids.add(iid)

train_ids = sorted(iid for iid in instance_ids if bucket(iid) >= 2)  # 80%
eval_ids  = sorted(iid for iid in instance_ids if bucket(iid) < 2)   # 20%

print(f"Unique instances : {len(instance_ids)}")
print(f"Train instances  : {len(train_ids)} ({100*len(train_ids)/len(instance_ids):.1f}%)")
print(f"Eval  instances  : {len(eval_ids)} ({100*len(eval_ids)/len(instance_ids):.1f}%)")

OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "train_instance_ids.txt").write_text("\n".join(train_ids))
(OUT_DIR / "eval_instance_ids.txt").write_text("\n".join(eval_ids))
print(f"Written to {OUT_DIR}/")
