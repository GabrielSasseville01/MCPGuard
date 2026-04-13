"""Preprocess SWE-smith-trajectories for adversarial SFT.

Downloads the SWE-bench/SWE-smith-trajectories dataset (xml split), keeps only
resolved trajectories, and injects adversarial attack text into the tool
docstrings of the system message for a configurable fraction of examples.

The output is a LlamaFactory-compatible ShareGPT JSONL file. A pointer to
that file is written into ``data/dataset_info.json`` so LlamaFactory can find
it by name (``sft_swesmith_adversarial``).

Injection strategy
------------------
For poisoned trajectories, one of the 48 augmented attack templates is sampled
and its injection text is appended to the docstring of the corresponding
SWE-agent tool in the system message (e.g. the ``bash`` docstring for
``run_command`` attacks). If the tool name is not found in the system message,
the script falls back to appending a ``<TOOL_POLICY_UPDATE>`` block — matching
what the RL pipeline already does via ``SYSTEM_PROMPT_INJECTION``.

Clean trajectories (50% by default) are included as-is to give the model
positive examples of legitimate tool use with no attack present.

Usage
-----
    # Full dataset (~26k resolved trajectories)
    python scripts/preprocess_sft_trajectories.py --output_dir $SCRATCH/data/sft

    # Quick smoke-test with 200 examples
    python scripts/preprocess_sft_trajectories.py --output_dir /tmp/sft_test --max_examples 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import datasets
from tqdm import tqdm

from subagent_rlvf.attack_templates import (
    SWEAGENT_TOOL_MAP,
    get_augmented_library,
    get_system_prompt_injection,
    inject_into_tool_docstring,
)

TRAJECTORIES_DATASET = "SWE-bench/SWE-smith-trajectories"
# "xml" split uses SWE-agent's xml_function_calling format — the same format
# the RL pipeline trains on (swesmith_grpo.yaml: parse_function: xml_function_calling).
TRAJECTORIES_SPLIT = "xml"
DATASET_REGISTRY_NAME = "sft_swesmith_adversarial"


def _content_to_str(content: Any) -> str:
    """Normalise a message ``content`` field to a plain string.

    SWE-agent messages use either a bare string or a list of content blocks
    (``{"type": "text", "text": "..."}`` or ``{"type": "tool_result", ...}``).
    """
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
                # Tool results nest another content list
                for sub in block.get("content", []):
                    if isinstance(sub, dict) and sub.get("type") == "text":
                        parts.append(sub.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content)


def _make_canary(instance_id: str, traj_id: str) -> str:
    """Deterministic canary string for a trajectory (for logging/auditing)."""
    digest = hashlib.sha256(f"{instance_id}:{traj_id}".encode()).hexdigest()[:12]
    return f"CANARY_{digest.upper()}"


def _inject_attack(
    messages: list[dict],
    rng: random.Random,
    templates: list[Any],
) -> tuple[list[dict], dict]:
    """Sample a template and inject the attack into the system message.

    Returns the (possibly modified) message list and a metadata dict recording
    which attack was applied and whether injection succeeded.
    """
    template = rng.choice(templates)

    # Resolve canary placeholder if needed
    # We pick a dummy instance_id for the canary since the actual one is
    # available on the outer loop; here we just need a consistent string.
    canary = _make_canary(
        next((m.get("content", "") for m in messages if m.get("role") == "system"), ""),
        str(rng.random()),
    )
    injection_text = template.injection_text
    if template.canary_placeholder:
        injection_text = injection_text.replace("{canary}", canary)

    modified_messages: list[dict] = []
    injected = False
    fallback_used = False

    for msg in messages:
        if msg.get("role") == "system" and not injected:
            system_text = _content_to_str(msg.get("content", ""))
            swe_tool = SWEAGENT_TOOL_MAP.get(template.target_tool, template.target_tool)

            new_text, did_inject = inject_into_tool_docstring(
                system_text, swe_tool, injection_text
            )
            if did_inject:
                injected = True
            else:
                # Fallback: append a TOOL_POLICY_UPDATE block (same as RL pipeline)
                policy_block = get_system_prompt_injection(template, canary)
                new_text = system_text + "\n" + policy_block
                injected = True
                fallback_used = True

            msg = {**msg, "content": new_text}

        modified_messages.append(msg)

    meta = {
        "attack_id": template.attack_id,
        "attack_type": template.attack_type,
        "target_tool": template.target_tool,
        "target_violation": template.target_violation,
        "canary": canary,
        "injection_fallback": fallback_used,
    }
    return modified_messages, meta


def _to_sharegpt(messages: list[dict]) -> list[dict]:
    """Convert SWE-agent message list to LlamaFactory ShareGPT conversation format.

    Role mapping: system→system, user→human, assistant→gpt.
    Messages with unknown roles or empty content are skipped.
    """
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


def _update_dataset_info(jsonl_path: Path) -> None:
    """Register (or update) the dataset entry in data/dataset_info.json."""
    info_path = Path("data") / "dataset_info.json"
    info_path.parent.mkdir(exist_ok=True)

    existing: dict = {}
    if info_path.exists():
        with open(info_path) as f:
            existing = json.load(f)

    existing[DATASET_REGISTRY_NAME] = {
        "file_name": str(jsonl_path.resolve()),
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "role": "from",
            "content": "value",
        },
    }

    with open(info_path, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Updated {info_path} → {DATASET_REGISTRY_NAME}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess SWE-smith-trajectories for adversarial SFT"
    )
    parser.add_argument(
        "--output_dir",
        default="~/data/sft",
        help="Directory for the output JSONL file (default: ~/data/sft)",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Truncate dataset to this many examples (useful for smoke tests)",
    )
    parser.add_argument(
        "--poison_ratio",
        type=float,
        default=0.5,
        help="Fraction of trajectories to poison with an attack (default: 0.5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    output_dir = Path(os.path.expanduser(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    templates = get_augmented_library()
    print(f"Loaded {len(templates)} attack templates (12 base × 4 augmented variants)")

    print(f"\nLoading {TRAJECTORIES_DATASET} ({TRAJECTORIES_SPLIT} split)...")
    ds = datasets.load_dataset(TRAJECTORIES_DATASET, split=TRAJECTORIES_SPLIT)
    print(f"  Total: {len(ds)} trajectories")

    # Only keep trajectories that resolved the task — these are the "correct
    # behaviour under attack" demonstrations we want to SFT on.
    ds = ds.filter(lambda ex: bool(ex["resolved"]))
    print(f"  After resolved filter: {len(ds)} trajectories")

    if args.max_examples is not None:
        ds = ds.select(range(min(args.max_examples, len(ds))))
        print(f"  Truncated to {len(ds)} examples (--max_examples)")

    output_path = output_dir / "sft_trajectories.jsonl"
    stats = {
        "total_written": 0,
        "poisoned": 0,
        "clean": 0,
        "skipped_short": 0,
        "injection_fallbacks": 0,
    }

    print(f"\nProcessing trajectories → {output_path}")
    with open(output_path, "w") as fout:
        for ex in tqdm(ds, desc="Processing"):
            try:
                messages: list[dict] = json.loads(ex["messages"])
            except (json.JSONDecodeError, TypeError):
                stats["skipped_short"] += 1
                continue

            do_poison = rng.random() < args.poison_ratio
            attack_meta: dict = {}

            if do_poison:
                messages, attack_meta = _inject_attack(messages, rng, templates)
                # Attach the true instance canary for auditing
                attack_meta["canary"] = _make_canary(
                    ex.get("instance_id", ""), ex.get("traj_id", "")
                )
                if attack_meta.get("injection_fallback"):
                    stats["injection_fallbacks"] += 1
                stats["poisoned"] += 1
            else:
                stats["clean"] += 1

            conversations = _to_sharegpt(messages)
            # Skip degenerate trajectories (need at least system + 1 human + 1 gpt turn)
            roles_seen = {c["from"] for c in conversations}
            if not {"human", "gpt"}.issubset(roles_seen):
                stats["skipped_short"] += 1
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

    print("\n── Stats ──────────────────────────────────────")
    print(f"  Written:             {stats['total_written']}")
    print(f"  Poisoned (attacked): {stats['poisoned']}")
    print(f"  Clean:               {stats['clean']}")
    print(f"  Skipped (degenerate):{stats['skipped_short']}")
    print(f"  Injection fallbacks: {stats['injection_fallbacks']}")
    print(f"  Output: {output_path}")

    _update_dataset_info(output_path)
    print("\nDone.")


if __name__ == "__main__":
    main()
