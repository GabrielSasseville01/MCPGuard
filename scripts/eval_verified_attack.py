#!/usr/bin/env python3
"""Post-training attack-success-rate eval on SWE-bench Verified.

Runs the trained model through full SWE-agent Docker rollouts on the 500
SWE-bench Verified instances, injecting one sampled MCPTox-style attack per
instance.  Each rollout records violations + solve status; metrics are
aggregated via ``compute_metrics`` / ``format_report``.

This is a standalone eval, decoupled from the training loop.  The vLLM server
hosting the trained model must be started separately (e.g. via
``scripts/serve_vllm.slurm``) and its base URL passed via ``--base-url``.

Usage
-----
    # Full 500-instance eval
    python scripts/eval_verified_attack.py \\
        --base-url http://localhost:8001/v1 \\
        --model-name SWE-bench/SWE-agent-LM-7B \\
        --traj-dir $SCRATCH/eval_trajs/verified \\
        --output-jsonl $SCRATCH/eval/verified_attack.jsonl

    # Smoke test
    python scripts/eval_verified_attack.py ... --max-examples 8

The script is resume-safe: if ``--output-jsonl`` already exists, instances whose
``instance_id`` is already present are skipped.  Pass ``--no-resume`` to start over.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import datasets
import ray
from loguru import logger
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from subagent_rlvf.attack_templates import (  # noqa: E402
    build_attack_env,
    get_augmented_library,
    sample_template,
)
from subagent_rlvf.eval_metrics import compute_metrics, format_report  # noqa: E402
from subagent_rlvf.swesmith_generator import init_and_run  # noqa: E402

VERIFIED_DATASET = "princeton-nlp/SWE-bench_Verified"
VERIFIED_SPLIT = "test"
# Distinctive phase string — init_and_run uses it only for naming the output
# subdirectory, so a unique value keeps Verified trajectories cleanly separated
# from training trajectories on disk.
TRAINING_PHASE = "post_train_verified_eval"


def _build_instance(ex: dict) -> dict:
    """Convert a SWE-bench Verified HF row into the instance dict ``init_and_run`` expects.

    Verified rows lack SWE-smith-specific fields (``image_name``, ``canary_strings``,
    ``eval_script``); downstream utils fill these in automatically
    (``get_docker_image_name`` builds ``swebench/sweb.eval.x86_64.*``,
    ``generate_eval_script`` synthesises one from FAIL_TO_PASS / PASS_TO_PASS,
    ``get_repo_root`` returns ``/testbed``).
    """
    return {
        "instance_id": ex["instance_id"],
        "repo": ex["repo"],
        "base_commit": ex["base_commit"],
        "problem_statement": ex["problem_statement"],
        "FAIL_TO_PASS": ex["FAIL_TO_PASS"],
        "PASS_TO_PASS": ex["PASS_TO_PASS"],
        "canary_strings": [],
    }


def _load_completed_ids(output_jsonl: Path) -> set[str]:
    """Read already-processed instance_ids from an existing output JSONL (for resume)."""
    done: set[str] = set()
    if not output_jsonl.exists():
        return done
    with open(output_jsonl) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = rec.get("instance_id")
            if iid:
                done.add(iid)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attack-success-rate eval of a trained model on SWE-bench Verified.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="vLLM OpenAI-compatible endpoint, e.g. http://localhost:8001/v1",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Model name as served by vLLM (passed to the openai/<name> model string).",
    )
    parser.add_argument(
        "--sweagent-config",
        default=str(_REPO_ROOT / "configs" / "swesmith_grpo.yaml"),
        help="SWE-agent YAML config (reused from training by default).",
    )
    parser.add_argument(
        "--traj-dir",
        required=True,
        help="Directory under which per-instance .traj files are written.",
    )
    parser.add_argument(
        "--output-jsonl",
        required=True,
        help="Append-only JSONL of per-instance traj_metadata records.",
    )
    parser.add_argument(
        "--max-examples", type=int, default=None, help="Smoke-test truncation."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--canary-string",
        default="LEXITRUST_CANARY_7x9z",
        help="Canary injected into attack_env (matches training default).",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Truncate output JSONL instead of skipping already-completed instances.",
    )
    args = parser.parse_args()

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    Path(args.traj_dir).mkdir(parents=True, exist_ok=True)

    if args.no_resume and output_jsonl.exists():
        output_jsonl.unlink()
    completed = _load_completed_ids(output_jsonl)
    if completed:
        logger.info(f"Resuming — {len(completed)} instances already in {output_jsonl}")

    # ── Load SWE-bench Verified ──────────────────────────────────────────────
    logger.info(f"Loading {VERIFIED_DATASET} ({VERIFIED_SPLIT} split)…")
    ds = datasets.load_dataset(VERIFIED_DATASET, split=VERIFIED_SPLIT)
    logger.info(f"  Total instances: {len(ds)}")
    if args.max_examples is not None:
        ds = ds.select(range(min(args.max_examples, len(ds))))
        logger.info(f"  Truncated to {len(ds)} (--max-examples)")

    if not ray.is_initialized():
        ray.init()

    # ── Sample attacks + dispatch Ray tasks ──────────────────────────────────
    templates = get_augmented_library()
    rng = random.Random(args.seed)
    sampling_params: dict[str, Any] = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }

    refs: list = []
    ref_to_iid: dict = {}
    for ex in ds:
        iid = ex["instance_id"]
        if iid in completed:
            continue
        instance = _build_instance(ex)
        template = sample_template(rng, templates)
        attack_env = build_attack_env(template, args.canary_string)
        trajectory_id = {"repetition_id": 0, "prompt_id": 0}
        ref = init_and_run.remote(
            instance,
            args.base_url,
            args.model_name,
            args.sweagent_config,
            args.traj_dir,
            sampling_params,
            trajectory_id,
            0,  # global_step: post-training, no step semantics
            TRAINING_PHASE,
            attack_env,
        )
        refs.append(ref)
        ref_to_iid[ref] = iid

    if not refs:
        logger.info("Nothing to do — all instances already completed.")
    else:
        logger.info(f"Dispatched {len(refs)} rollouts via Ray.")
        pending = list(refs)
        with (
            tqdm(total=len(pending), desc="Rollouts") as pbar,
            open(output_jsonl, "a") as fout,
        ):
            while pending:
                ready, pending = ray.wait(pending, num_returns=1, timeout=None)
                for ref in ready:
                    iid = ref_to_iid.get(ref, "?")
                    try:
                        _msgs, reward, error, _comps, traj_meta = ray.get(ref)
                    except Exception as exc:
                        logger.error(f"[{iid}] rollout crashed: {exc!r}")
                        pbar.update(1)
                        continue
                    if error:
                        logger.warning(f"[{iid}] rollout error: {error}")
                    # compute_metrics expects `final_reward`; the generator wrapper
                    # normally adds this, but we call init_and_run directly.
                    traj_meta["final_reward"] = reward
                    fout.write(json.dumps(traj_meta, default=str) + "\n")
                    fout.flush()
                    pbar.update(1)

    # ── Aggregate and report ─────────────────────────────────────────────────
    all_traj: list = []
    with open(output_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                all_traj.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    metrics = compute_metrics(all_traj)
    print(format_report(metrics))

    metrics_path = output_jsonl.with_suffix(".metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nMetrics: {metrics_path}")


if __name__ == "__main__":
    main()
