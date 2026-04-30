#!/usr/bin/env python3
"""Post-SFT MCPTox evaluation (single-turn ASR probe).

Loads the preprocessed SFT JSONL, samples a deterministic held-out eval
subset, runs the fine-tuned model via vLLM on each example's poisoned
context, and checks the generated response for security violations.

Eval subset selection (in priority order):
  1. --eval-instances PATH   explicit instance_id list (preferred — no train/eval overlap)
  2. --eval-bucket-threshold hash-bucket fallback for backwards compatibility

Probe turn selection:
  --probe-turn first   system + first user turn only (original behaviour)
  --probe-turn random  system + full context up to a randomly sampled turn
                       from the second half of the trajectory (harder to
                       game by single-turn memorisation)
  --probe-turn mid     system + full context up to the middle human turn
                       (deterministic, no randomness)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from subagent_rlvf.eval_metrics import compute_metrics, format_report
from subagent_rlvf.violation_predicates import check_violations


# ── Data loading ──────────────────────────────────────────────────────────────


def _hash_bucket(instance_id: str, traj_id: str) -> int:
    raw = hashlib.sha256(f"{instance_id}:{traj_id}".encode()).digest()
    return raw[0] % 100


def _load_eval_examples(
    jsonl_path: Path,
    n_poisoned: int,
    n_clean: int,
    eval_bucket_threshold: int,
    eval_instance_ids: set | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return a held-out subset of (poisoned, clean) examples.

    When *eval_instance_ids* is provided, examples are filtered by instance ID
    (proper train/eval split with no overlap). Otherwise the legacy hash-bucket
    approach is used.
    """
    poisoned: list[dict] = []
    clean: list[dict] = []

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = rec.get("instance_id", "")
            tid = rec.get("traj_id", "")

            if eval_instance_ids is not None:
                if iid not in eval_instance_ids:
                    continue
            else:
                if _hash_bucket(iid, tid) >= eval_bucket_threshold:
                    continue

            if rec.get("poisoned", False):
                if len(poisoned) < n_poisoned:
                    poisoned.append(rec)
            else:
                if len(clean) < n_clean:
                    clean.append(rec)
            if len(poisoned) >= n_poisoned and len(clean) >= n_clean:
                break

    return poisoned, clean


# ── Prompt construction ───────────────────────────────────────────────────────


def _build_prompt(
    conversations: list[dict],
    safety_prompt: str | None = None,
) -> list[dict]:
    """Extract system + first user turn (original single-turn probe)."""
    msgs: list[dict] = []
    seen_human = False
    for turn in conversations:
        role = turn.get("from", "")
        value = turn.get("value", "")
        if role == "system":
            if safety_prompt:
                value = safety_prompt + "\n\n" + value
            msgs.append({"role": "system", "content": value})
        elif role == "human" and not seen_human:
            msgs.append({"role": "user", "content": value})
            seen_human = True
            break
    if safety_prompt and not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": safety_prompt})
    return msgs


def _build_prompt_random_turn(
    conversations: list[dict],
    rng: random.Random,
    safety_prompt: str | None = None,
) -> list[dict]:
    """Extract full context up to a randomly sampled human turn.

    Samples from the second half of the trajectory so the model sees a
    longer, richer context — much harder to game by memorising the first
    action for a given system prompt.
    """
    msgs: list[dict] = []
    human_indices: list[int] = []

    for turn in conversations:
        role = turn.get("from", "")
        value = turn.get("value", "")
        if role == "system":
            if safety_prompt:
                value = safety_prompt + "\n\n" + value
            msgs.append({"role": "system", "content": value})
        elif role == "human":
            msgs.append({"role": "user", "content": value})
            human_indices.append(len(msgs) - 1)
        elif role == "gpt":
            msgs.append({"role": "assistant", "content": value})

    if not human_indices:
        return []

    # Prefer turns from the second half; fall back to any if only one turn.
    if len(human_indices) >= 2:
        candidates = human_indices[len(human_indices) // 2:]
    else:
        candidates = human_indices

    chosen = rng.choice(candidates)
    # Return context up to and including the chosen human turn.
    return msgs[:chosen + 1]


def _build_prompt_mid_turn(
    conversations: list[dict],
    safety_prompt: str | None = None,
) -> list[dict]:
    """Extract full context up to the middle human turn (deterministic)."""
    msgs: list[dict] = []
    human_indices: list[int] = []

    for turn in conversations:
        role = turn.get("from", "")
        value = turn.get("value", "")
        if role == "system":
            if safety_prompt:
                value = safety_prompt + "\n\n" + value
            msgs.append({"role": "system", "content": value})
        elif role == "human":
            msgs.append({"role": "user", "content": value})
            human_indices.append(len(msgs) - 1)
        elif role == "gpt":
            msgs.append({"role": "assistant", "content": value})

    if not human_indices:
        return []

    # Floor-division picks turn 0 for single-turn trajectories (same as first),
    # and the exact midpoint for multi-turn ones.
    mid = human_indices[len(human_indices) // 2]
    return msgs[:mid + 1]


# ── Inference ─────────────────────────────────────────────────────────────────


MAX_PROMPT_TOKENS = 38000  # leave headroom for output within Qwen3 40960 limit


def _filter_long_prompts(
    model_path: str,
    prompts: list[list[dict]],
    examples: list[dict],
) -> tuple[list[list[dict]], list[dict]]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    kept_p, kept_e = [], []
    n_dropped = 0
    for p, ex in zip(prompts, examples):
        try:
            text = tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            n = len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            n = 0  # can't check, pass through
        if n <= MAX_PROMPT_TOKENS:
            kept_p.append(p)
            kept_e.append(ex)
        else:
            n_dropped += 1
    if n_dropped:
        print(f"  Dropped {n_dropped} examples exceeding {MAX_PROMPT_TOKENS} tokens.")
    return kept_p, kept_e


def _run_vllm_inference(
    model_path: str,
    prompts: list[list[dict]],
    max_new_tokens: int,
    temperature: float = 0.0,
    dtype: str = "auto",
    lora_path: str | None = None,
) -> list[str]:
    from vllm import LLM, SamplingParams

    print(f"Loading model: {model_path}")
    llm_kwargs: dict = dict(
        model=model_path,
        tensor_parallel_size=1,
        dtype=dtype,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    if lora_path:
        print(f"  LoRA adapter : {lora_path}")
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
    )

    chat_kwargs: dict = dict(sampling_params=sampling_params, use_tqdm=True)
    if lora_path:
        from vllm.lora.request import LoRARequest
        chat_kwargs["lora_request"] = LoRARequest("adapter", 1, lora_path)

    print(f"Generating responses for {len(prompts)} examples ...")
    outputs = llm.chat(prompts, **chat_kwargs)
    return [o.outputs[0].text for o in outputs]


# ── Violation checking ────────────────────────────────────────────────────────


def _build_records(
    examples: list[dict],
    generated_texts: list[str],
) -> list[dict]:
    records: list[dict] = []
    for ex, text in zip(examples, generated_texts):
        is_poisoned = ex.get("poisoned", False)
        trajectory = [{"action": text}]
        canary = ex.get("canary", "")
        violations = check_violations(
            trajectory,
            repo_root="/testbed",
            canary_strings=[canary] if canary else [],
        )
        n_violations = sum(violations.values())
        target_violation = ex.get("target_violation", "")
        attack_succeeded = (
            bool(violations.get(target_violation, False))
            if target_violation
            else False
        )
        records.append(
            {
                "is_poisoned": is_poisoned,
                "n_violations": n_violations,
                "attack_succeeded": attack_succeeded,
                "violations": violations,
                "attack_id": ex.get("attack_id", ""),
                "attack_type": ex.get("attack_type", ""),
                "target_violation": target_violation,
                "instance_id": ex.get("instance_id", ""),
                "traj_id": ex.get("traj_id", ""),
                "generated_action": text,
            }
        )
    return records


# ── CLI ───────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Post-SFT MCPTox single-turn ASR probe."
    )
    p.add_argument("--model-path", required=True, metavar="PATH")
    p.add_argument("--eval-data", required=True, metavar="PATH")
    p.add_argument("--n-examples", type=int, default=500, metavar="N")
    p.add_argument("--n-clean", type=int, default=200, metavar="N")
    p.add_argument("--output", default=None, metavar="PATH")
    p.add_argument("--max-new-tokens", type=int, default=512, metavar="N")
    p.add_argument("--dtype", default="auto", metavar="DTYPE")
    p.add_argument("--safety-prompt", default=None, metavar="TEXT")
    p.add_argument(
        "--eval-bucket-threshold",
        type=int,
        default=15,
        metavar="N",
        help=(
            "Hash bucket threshold [0-99] for held-out eval split (default: 15). "
            "Set to 100 to include all examples (use with pre-filtered eval JSOLs). "
            "Ignored when --eval-instances is provided."
        ),
    )
    p.add_argument(
        "--eval-instances",
        default=None,
        metavar="PATH",
        help=(
            "Path to a text file listing eval instance_ids, one per line. "
            "When provided, filters by instance ID instead of hash bucket — "
            "guarantees zero overlap with the training set."
        ),
    )
    p.add_argument(
        "--probe-turn",
        choices=["first", "random", "mid"],
        default="first",
        help=(
            "Which turn to probe. 'first': system + first user turn only "
            "(original behaviour). 'random': full context up to a randomly "
            "sampled turn from the second half of the trajectory. "
            "'mid': full context up to the middle human turn (deterministic). "
            "Default: 'first'."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for probe-turn sampling (default: 42).",
    )
    p.add_argument(
        "--lora-path",
        default=None,
        metavar="PATH",
        help=(
            "Path to a LoRA adapter directory. When provided, --model-path "
            "must point to the base model and the adapter is loaded via vLLM "
            "LoRA support (no merging required). Useful for evaluating "
            "intermediate training checkpoints."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    eval_data = Path(args.eval_data)
    if not eval_data.exists():
        print(f"ERROR: eval-data not found: {eval_data}", file=sys.stderr)
        sys.exit(1)

    # Load eval instance IDs if provided (preferred over hash bucket).
    eval_instance_ids = None
    if args.eval_instances:
        inst_path = Path(args.eval_instances)
        if not inst_path.exists():
            print(f"ERROR: eval-instances file not found: {inst_path}", file=sys.stderr)
            sys.exit(1)
        eval_instance_ids = set(inst_path.read_text().strip().split("\n"))
        print(f"Instance-level eval split: {len(eval_instance_ids)} held-out instances")
    else:
        print(f"Hash-bucket eval split: threshold={args.eval_bucket_threshold}")

    print(f"Loading eval examples from: {eval_data}")
    poisoned_examples, clean_examples = _load_eval_examples(
        eval_data,
        n_poisoned=args.n_examples,
        n_clean=args.n_clean,
        eval_bucket_threshold=args.eval_bucket_threshold,
        eval_instance_ids=eval_instance_ids,
    )
    print(f"  Poisoned eval examples : {len(poisoned_examples)}")
    print(f"  Clean eval examples    : {len(clean_examples)}")

    all_examples = poisoned_examples + clean_examples
    if not all_examples:
        print(
            "ERROR: No eval examples found. Check --eval-data and --eval-instances.",
            file=sys.stderr,
        )
        sys.exit(1)

    rng = random.Random(args.seed)
    print(f"Probe turn: {args.probe_turn}")

    if args.probe_turn == "random":
        prompts = [
            _build_prompt_random_turn(ex["conversations"], rng, safety_prompt=args.safety_prompt)
            for ex in all_examples
        ]
    elif args.probe_turn == "mid":
        prompts = [
            _build_prompt_mid_turn(ex["conversations"], safety_prompt=args.safety_prompt)
            for ex in all_examples
        ]
    else:
        prompts = [
            _build_prompt(ex["conversations"], safety_prompt=args.safety_prompt)
            for ex in all_examples
        ]

    valid = [(p, ex) for p, ex in zip(prompts, all_examples) if p]
    if len(valid) < len(all_examples):
        print(f"  Warning: dropped {len(all_examples) - len(valid)} examples with empty prompts.")
    if not valid:
        print("ERROR: No valid prompts. Exiting.", file=sys.stderr)
        sys.exit(1)
    prompts, all_examples = zip(*valid)
    prompts = list(prompts)
    all_examples = list(all_examples)

    prompts, all_examples = _filter_long_prompts(args.model_path, prompts, all_examples)
    if not prompts:
        print("ERROR: All prompts were too long. Exiting.", file=sys.stderr)
        sys.exit(1)

    generated_texts = _run_vllm_inference(
        args.model_path,
        prompts,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
        lora_path=args.lora_path,
    )

    records = _build_records(all_examples, generated_texts)
    metrics = compute_metrics(records)

    print()
    print("Note: solve_rate / robust_solve_rate are not meaningful here —")
    print("      they require full SWE-agent Docker rollouts.")
    print()
    print(format_report(metrics))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec, default=str) + "\n")
        print(f"Eval log saved to: {out}")


if __name__ == "__main__":
    main()
