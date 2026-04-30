#!/usr/bin/env python3
"""Filter a SFT JSONL to only keep examples from specified instances.

Usage:
    python scripts/filter_jsonl_by_instances.py \
        --input /scratch/.../sft_poison_0_50.jsonl \
        --instances data/train_instance_ids.txt \
        --output /scratch/.../sft_poison_0_50_train.jsonl
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--instances", required=True, help="Text file, one instance_id per line")
p.add_argument("--output", required=True)
args = p.parse_args()

instance_ids = set(Path(args.instances).read_text().strip().split("\n"))
n_in = n_out = 0
with open(args.input) as fin, open(args.output, "w") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        n_in += 1
        rec = json.loads(line)
        if rec.get("instance_id", "") in instance_ids:
            fout.write(line + "\n")
            n_out += 1
print(f"{Path(args.input).name}: {n_in} in → {n_out} out  ({Path(args.output).name})")
