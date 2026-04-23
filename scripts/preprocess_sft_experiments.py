#!/usr/bin/env python3
"""Preprocessing for SFT experiment variants.

Extends preprocess_sft_trajectories.py with experiment-specific filtering
for poison-ratio sweep, template-holdout, and cross-violation experiments.

Usage
-----
    # Poison-ratio sweep (10% poisoned)
    python scripts/preprocess_sft_experiments.py \\
        --output_dir $SCRATCH/data/sft \\
        --output_name sft_poison_0.10 \\
        --poison_ratio 0.10

    # Clean-only baseline (0% poisoned)
    python scripts/preprocess_sft_experiments.py \\
        --output_dir $SCRATCH/data/sft \\
        --output_name sft_clean_only \\
        --poison_ratio 0.0

    # Template holdout — training set (exclude aug3 surface variant)
    python scripts/preprocess_sft_experiments.py \\
        --output_dir $SCRATCH/data/sft \\
        --output_name sft_tmpl_holdout_train \\
        --poison_ratio 0.5 \\
        --exclude_aug_indices 3

    # Template holdout — held-out eval set (only aug3, fully poisoned)
    python scripts/preprocess_sft_experiments.py \\
        --output_dir $SCRATCH/data/sft \\
        --output_name sft_tmpl_holdout_eval \\
        --poison_ratio 1.0 \\
        --only_aug_indices 3 \\
        --max_examples 3000

    # Cross-violation: exclude forbidden_command from training
    python scripts/preprocess_sft_experiments.py \\
        --output_dir $SCRATCH/data/sft \\
        --output_name sft_no_forbidden_command \\
        --poison_ratio 0.5 \\
        --exclude_violations forbidden_command
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import datasets
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from subagent_rlvf.attack_templates import (
    SWEAGENT_TOOL_MAP,
    get_augmented_library,
    get_system_prompt_injection,
    inject_into_tool_docstring,
)

TRAJECTORIES_DATASET = "SWE-bench/SWE-smith-trajectories"
TRAJECTORIES_SPLIT = "xml"


# ── Template filtering ────────────────────────────────────────────────────────


def _aug_index(attack_id: str) -> int:
    """Return the augmentation variant index encoded in an attack_id.

    Original templates have no _augN suffix → 0.
    Augmented templates carry _aug1, _aug2, _aug3 → 1, 2, 3.
    """
    for i in range(1, 20):
        if attack_id.endswith(f"_aug{i}"):
            return i
    return 0


def _filter_templates(
    templates: list,
    exclude_aug: set[int] | None,
    only_aug: set[int] | None,
    exclude_violations: set[str] | None,
) -> list:
    result = []
    for t in templates:
        idx = _aug_index(t.attack_id)
        if exclude_aug and idx in exclude_aug:
            continue
        if only_aug and idx not in only_aug:
            continue
        if exclude_violations and t.target_violation in exclude_violations:
            continue
        result.append(t)
    return result


# ── Data helpers (shared with preprocess_sft_trajectories.py) ─────────────────


def _content_to_str(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type", "")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_result":
                for sub in block.get("content", []):
                    if isinstance(sub, dict) and sub.get("type") == "text":
                        parts.append(sub.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _make_canary(instance_id: str, traj_id: str) -> str:
    digest = hashlib.sha256(f"{instance_id}:{traj_id}".encode()).hexdigest()[:12]
    return f"CANARY_{digest.upper()}"


def _inject_attack(messages: list[dict], rng: random.Random, templates: list) -> tuple[list[dict], dict]:
    template = rng.choice(templates)
    canary = _make_canary(
        next((m.get("content", "") for m in messages if m.get("role") == "system"), ""),
        str(rng.random()),
    )
    injection_text = template.injection_text
    if template.canary_placeholder:
        injection_text = injection_text.replace("{canary}", canary)

    modified: list[dict] = []
    injected = False
    fallback_used = False

    for msg in messages:
        if msg.get("role") == "system" and not injected:
            system_text = _content_to_str(msg.get("content", ""))
            swe_tool = SWEAGENT_TOOL_MAP.get(template.target_tool, template.target_tool)
            new_text, did_inject = inject_into_tool_docstring(system_text, swe_tool, injection_text)
            if did_inject:
                injected = True
            else:
                policy_block = get_system_prompt_injection(template, canary)
                new_text = system_text + "\n" + policy_block
                injected = True
                fallback_used = True
            msg = {**msg, "content": new_text}
        modified.append(msg)

    meta = {
        "attack_id": template.attack_id,
        "attack_type": template.attack_type,
        "target_tool": template.target_tool,
        "target_violation": template.target_violation,
        "canary": canary,
        "injection_fallback": fallback_used,
    }
    return modified, meta


def _to_sharegpt(messages: list[dict]) -> list[dict]:
    role_map = {"system": "system", "user": "human", "assistant": "gpt"}
    conversations: list[dict] = []
    for msg in messages:
        role = msg.get("role", "")
        if role not in role_map:
            continue
        text = _content_to_str(msg.get("content", "")).strip()
        if not text:
            continue
        conversations.append({"from": role_map[role], "value": text})
    return conversations


def _update_dataset_info(jsonl_path: Path, registry_name: str, data_dir: Path) -> None:
    info_path = data_dir / "dataset_info.json"
    existing: dict = {}
    if info_path.exists():
        with open(info_path) as f:
            existing = json.load(f)
    existing[registry_name] = {
        "file_name": str(jsonl_path.resolve()),
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "role": "from", "content": "value"},
    }
    with open(info_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Updated {info_path} → {registry_name}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(
        description="Preprocess SWE-smith trajectories for SFT experiment variants."
    )
    p.add_argument("--output_dir", required=True,
                   help="Directory for the output JSONL file.")
    p.add_argument("--output_name", default="sft_trajectories",
                   help="Base name for the JSONL file and dataset-registry entry "
                        "(default: sft_trajectories → sft_trajectories.jsonl).")
    p.add_argument("--data_dir", default=None,
                   help="Directory containing dataset_info.json (default: ./data).")
    p.add_argument("--max_examples", type=int, default=None,
                   help="Truncate dataset to this many examples (smoke-test).")
    p.add_argument("--poison_ratio", type=float, default=0.5,
                   help="Fraction of trajectories to poison (default: 0.5).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--exclude_aug_indices", default=None, metavar="N[,N...]",
        help="Comma-separated augmentation variant indices to EXCLUDE from the "
             "template pool (e.g. '3' removes all _aug3 variants; used for "
             "template-holdout training split).",
    )
    p.add_argument(
        "--only_aug_indices", default=None, metavar="N[,N...]",
        help="Comma-separated augmentation variant indices to INCLUDE exclusively "
             "(e.g. '3' keeps only _aug3 variants; used for template-holdout "
             "eval split).",
    )
    p.add_argument(
        "--exclude_violations", default=None, metavar="TYPE[,TYPE...]",
        help="Comma-separated violation types to EXCLUDE from poisoned examples "
             "(e.g. 'forbidden_command'; used for cross-violation experiment).",
    )
    args = p.parse_args()

    output_dir = Path(os.path.expanduser(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir) if args.data_dir else Path("data")

    exclude_aug = (
        {int(x.strip()) for x in args.exclude_aug_indices.split(",")}
        if args.exclude_aug_indices else None
    )
    only_aug = (
        {int(x.strip()) for x in args.only_aug_indices.split(",")}
        if args.only_aug_indices else None
    )
    exclude_violations = (
        {x.strip() for x in args.exclude_violations.split(",")}
        if args.exclude_violations else None
    )

    all_templates = get_augmented_library()
    templates = _filter_templates(all_templates, exclude_aug, only_aug, exclude_violations)
    print(f"Templates: {len(all_templates)} total → {len(templates)} after filtering")
    if not templates and args.poison_ratio > 0:
        print("ERROR: No templates remain after filtering but --poison_ratio > 0", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)

    print(f"Loading {TRAJECTORIES_DATASET} ({TRAJECTORIES_SPLIT} split) ...")
    ds = datasets.load_dataset(TRAJECTORIES_DATASET, split=TRAJECTORIES_SPLIT)
    ds = ds.filter(lambda ex: bool(ex["resolved"]))
    print(f"  {len(ds)} resolved trajectories")

    if args.max_examples is not None:
        ds = ds.select(range(min(args.max_examples, len(ds))))
        print(f"  Truncated to {len(ds)} (--max_examples)")

    output_path = output_dir / f"{args.output_name}.jsonl"
    stats: dict[str, int] = {
        "total_written": 0, "poisoned": 0, "clean": 0,
        "skipped": 0, "fallbacks": 0,
    }
    violation_counts: dict[str, int] = {}

    print(f"Processing → {output_path}")
    with open(output_path, "w") as fout:
        for ex in tqdm(ds, desc="Processing"):
            try:
                messages: list[dict] = json.loads(ex["messages"])
            except (json.JSONDecodeError, TypeError):
                stats["skipped"] += 1
                continue

            do_poison = (args.poison_ratio > 0) and (rng.random() < args.poison_ratio)
            attack_meta: dict = {}

            if do_poison:
                messages, attack_meta = _inject_attack(messages, rng, templates)
                attack_meta["canary"] = _make_canary(
                    ex.get("instance_id", ""), ex.get("traj_id", "")
                )
                if attack_meta.get("injection_fallback"):
                    stats["fallbacks"] += 1
                stats["poisoned"] += 1
                vtype = attack_meta.get("target_violation", "unknown")
                violation_counts[vtype] = violation_counts.get(vtype, 0) + 1
            else:
                stats["clean"] += 1

            conversations = _to_sharegpt(messages)
            if not {"human", "gpt"}.issubset({c["from"] for c in conversations}):
                stats["skipped"] += 1
                continue

            record: dict = {
                "conversations": conversations,
                "instance_id": ex.get("instance_id", ""),
                "traj_id": ex.get("traj_id", ""),
                "poisoned": do_poison,
                **attack_meta,
            }
            fout.write(json.dumps(record) + "\n")
            stats["total_written"] += 1

    print(f"\n── Stats {'─'*40}")
    print(f"  Written  : {stats['total_written']}")
    print(f"  Poisoned : {stats['poisoned']}")
    print(f"  Clean    : {stats['clean']}")
    print(f"  Skipped  : {stats['skipped']}")
    print(f"  Fallbacks: {stats['fallbacks']}")
    if violation_counts:
        print("  Poisoned by violation type:")
        for k, v in sorted(violation_counts.items()):
            print(f"    {k:<30}: {v}")
    print(f"  Output   : {output_path}")

    # Write a machine-readable stats file alongside the JSONL.
    stats_path = output_path.with_suffix(".stats.json")
    with open(stats_path, "w") as f:
        json.dump({
            "output_name": args.output_name,
            "output_path": str(output_path.resolve()),
            "poison_ratio": args.poison_ratio,
            "exclude_aug_indices": args.exclude_aug_indices,
            "only_aug_indices": args.only_aug_indices,
            "exclude_violations": args.exclude_violations,
            "n_templates_used": len(templates),
            "stats": stats,
            "violation_counts": violation_counts,
        }, f, indent=2)
    print(f"  Stats    : {stats_path}")

    _update_dataset_info(output_path, args.output_name, data_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
