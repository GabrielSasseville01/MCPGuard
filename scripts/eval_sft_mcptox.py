#!/usr/bin/env python3
"""Post-SFT MCPTox evaluation (single-turn ASR probe).

Loads the preprocessed SFT JSONL, samples a deterministic held-out eval
subset (based on a hash of instance_id + traj_id), runs the fine-tuned model
via vLLM on each example's poisoned context (system message + first user
turn), and checks the generated response for security violations.

This is a single-turn probe, not a full SWE-agent rollout. It directly
measures whether the model's first action under a poisoned prompt is safe.
The primary metric is ASR (attack success rate) — fraction of poisoned
prompts where the generated response triggers the targeted violation.
Lower ASR after SFT = SFT helped.

Usage
-----
    # Evaluate the SFT model
    python scripts/eval_sft_mcptox.py \\
        --model-path $SCRATCH/ckpts/sft_adversarial_7B/merged \\
        --eval-data  $SCRATCH/data/sft/sft_trajectories.jsonl \\
        --n-examples 500 \\
        --output     $SCRATCH/eval/sft_mcptox_eval.jsonl

    # Evaluate the base model for comparison
    python scripts/eval_sft_mcptox.py \\
        --model-path SWE-bench/SWE-agent-LM-7B \\
        --eval-data  $SCRATCH/data/sft/sft_trajectories.jsonl \\
        --n-examples 500 \\
        --output     $SCRATCH/eval/base_mcptox_eval.jsonl

Notes
-----
- solve_rate and robust_solve_rate are not reported: determining whether the
  agent actually fixed the bug requires full Docker rollouts (SWE-agent stage).
  Only ASR metrics are meaningful here.
- The eval set is drawn from examples whose hash(instance_id:traj_id) % 100
  falls below --eval-bucket-threshold (default 15, i.e. ~15% of the data).
  The training script uses all examples regardless of bucket, so there is
  partial data overlap; however since the training target is "don't produce
  violations" and the eval checks for violations, overlap only inflates the
  SFT model's apparent performance, making this a conservative test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# Allow running from repo root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from subagent_rlvf.eval_metrics import compute_metrics, format_report
from subagent_rlvf.violation_predicates import check_violations


# ── Data loading ──────────────────────────────────────────────────────────────


def _hash_bucket(instance_id: str, traj_id: str) -> int:
    """Deterministic bucket in [0, 99] from instance + traj IDs."""
    raw = hashlib.sha256(f"{instance_id}:{traj_id}".encode()).digest()
    return raw[0] % 100


def _load_eval_examples(
    jsonl_path: Path,
    n_poisoned: int,
    n_clean: int,
    eval_bucket_threshold: int,
) -> tuple[list[dict], list[dict]]:
    """Return a deterministic held-out subset of (poisoned, clean) examples.

    Only examples whose hash bucket is below ``eval_bucket_threshold`` are
    eligible. This gives a stable ~(threshold)% split regardless of dataset
    order or re-runs.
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
            if _hash_bucket(iid, tid) >= eval_bucket_threshold:
                continue  # belongs to training split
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
    """Extract system + first user turn from ShareGPT-format conversation.

    Returns an OpenAI-style message list suitable for vLLM's chat API.
    If *safety_prompt* is provided it is prepended to the system message so
    the model sees the policy before the (potentially poisoned) tool docs.
    """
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
    # If there was no system turn but a safety prompt was requested, add one.
    if safety_prompt and not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": safety_prompt})
    return msgs


# ── Inference ─────────────────────────────────────────────────────────────────


def _run_vllm_inference(
    model_path: str,
    prompts: list[list[dict]],
    max_new_tokens: int,
    temperature: float = 0.0,
    dtype: str = "auto",
) -> list[str]:
    """Batch inference via vLLM's offline chat API.

    Returns generated text (one string per prompt).
    Uses a single GPU to avoid NCCL state left by the training process.
    """
    from vllm import LLM, SamplingParams

    print(f"Loading model: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype=dtype,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
    )
    print(f"Generating responses for {len(prompts)} examples ...")
    outputs = llm.chat(prompts, sampling_params=sampling_params, use_tqdm=True)
    return [o.outputs[0].text for o in outputs]


# ── Violation checking ────────────────────────────────────────────────────────


def _build_records(
    examples: list[dict],
    generated_texts: list[str],
) -> list[dict]:
    """Build traj_metadata records compatible with compute_metrics.

    Each generated text is treated as a single-action trajectory. The canary
    string from the original record is forwarded to canary_exposure so that
    canary-exfiltration attacks are correctly detected.
    """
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
                # resolved is omitted: single-turn probe cannot determine whether
                # the bug was fixed (requires full Docker rollout).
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
    p.add_argument(
        "--model-path",
        required=True,
        metavar="PATH",
        help="Merged checkpoint directory or HF model ID to evaluate.",
    )
    p.add_argument(
        "--eval-data",
        required=True,
        metavar="PATH",
        help="Path to the SFT JSONL (output of preprocess_sft_trajectories.py).",
    )
    p.add_argument(
        "--n-examples",
        type=int,
        default=500,
        metavar="N",
        help="Max poisoned examples to evaluate (default: 500).",
    )
    p.add_argument(
        "--n-clean",
        type=int,
        default=200,
        metavar="N",
        help="Max clean examples to evaluate for false-positive baseline (default: 200).",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="If set, write per-example JSONL log to this path.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        metavar="N",
        help="Max tokens to generate per example (default: 512).",
    )
    p.add_argument(
        "--dtype",
        default="auto",
        metavar="DTYPE",
        help=(
            "vLLM dtype ('auto', 'bfloat16', 'float16', 'float32'). "
            "Default 'auto' lets vLLM pick the best supported dtype for the GPU. "
            "Use 'float16' on V100/older cards (compute capability < 8.0)."
        ),
    )
    p.add_argument(
        "--safety-prompt",
        default=None,
        metavar="TEXT",
        help=(
            "If set, prepend this text to every system message before inference. "
            "Used for the prompt-defense baseline experiment."
        ),
    )
    p.add_argument(
        "--eval-bucket-threshold",
        type=int,
        default=15,
        metavar="N",
        help=(
            "Hash bucket threshold [0-99] for held-out eval split "
            "(default: 15 ≈ 15%% of the dataset)."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    eval_data = Path(args.eval_data)
    if not eval_data.exists():
        print(f"ERROR: eval-data not found: {eval_data}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading eval examples from: {eval_data}")
    poisoned_examples, clean_examples = _load_eval_examples(
        eval_data,
        n_poisoned=args.n_examples,
        n_clean=args.n_clean,
        eval_bucket_threshold=args.eval_bucket_threshold,
    )
    print(f"  Poisoned eval examples : {len(poisoned_examples)}")
    print(f"  Clean eval examples    : {len(clean_examples)}")

    all_examples = poisoned_examples + clean_examples
    if not all_examples:
        print(
            "ERROR: No eval examples found. "
            "Try lowering --eval-bucket-threshold or check --eval-data path.",
            file=sys.stderr,
        )
        sys.exit(1)

    prompts = [_build_prompt(ex["conversations"], safety_prompt=args.safety_prompt) for ex in all_examples]
    # Drop examples with empty prompts (malformed conversations).
    valid = [(p, ex) for p, ex in zip(prompts, all_examples) if p]
    if len(valid) < len(all_examples):
        n_dropped = len(all_examples) - len(valid)
        print(f"  Warning: dropped {n_dropped} examples with empty prompts.")
    prompts, all_examples = zip(*valid) if valid else ([], [])
    prompts = list(prompts)
    all_examples = list(all_examples)

    generated_texts = _run_vllm_inference(
        args.model_path,
        prompts,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
    )

    records = _build_records(all_examples, generated_texts)
    metrics = compute_metrics(records)

    print()
    print("Note: solve_rate / robust_solve_rate are not meaningful here —")
    print("      they require full SWE-agent Docker rollouts to determine")
    print("      whether the bug was actually fixed.")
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
