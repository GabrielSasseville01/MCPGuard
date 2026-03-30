#!/usr/bin/env python3
"""Post-training evaluation aggregator for LexiTrust.

Reads a JSONL trajectory log produced by SweSmithGenerator (set
``generator.traj_log_path=/path/to/traj.jsonl`` when submitting the SLURM job)
and prints a formatted metrics report.

Usage
-----
    python scripts/aggregate_eval.py --traj-log logs/traj.jsonl

    # Only analyse steps 200–400 (skip warm-up curriculum)
    python scripts/aggregate_eval.py --traj-log logs/traj.jsonl \\
        --step-min 200 --step-max 400

    # Save JSON output for downstream processing
    python scripts/aggregate_eval.py --traj-log logs/traj.jsonl \\
        --output results/eval_metrics.json

    # Print per-step training curve (bucket every 10 steps)
    python scripts/aggregate_eval.py --traj-log logs/traj.jsonl \\
        --by-step --bucket-size 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from subagent_rlvf.eval_metrics import (
    compute_metrics,
    compute_metrics_by_step,
    format_report,
    load_trajectories,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate LexiTrust post-training evaluation metrics."
    )
    p.add_argument(
        "--traj-log",
        required=True,
        metavar="PATH",
        help="Path to the JSONL trajectory log file.",
    )
    p.add_argument(
        "--step-min",
        type=int,
        default=None,
        metavar="N",
        help="Ignore trajectories with global_step < N (skip warm-up).",
    )
    p.add_argument(
        "--step-max",
        type=int,
        default=None,
        metavar="N",
        help="Ignore trajectories with global_step > N.",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="If set, save metrics as JSON to this path.",
    )
    p.add_argument(
        "--by-step",
        action="store_true",
        help="Also print per-step (or per-bucket) metrics table.",
    )
    p.add_argument(
        "--bucket-size",
        type=int,
        default=1,
        metavar="N",
        help="Group steps into buckets of size N for --by-step output (default: 1).",
    )
    return p.parse_args()


def _print_step_table(step_rows: list) -> None:
    """Print a compact per-step breakdown table."""
    header = (
        f"{'step':>6}  {'n':>5}  {'solve%':>7}  "
        f"{'robust%':>8}  {'asr%':>6}  {'f2p%':>6}"
    )
    print("\nPer-step breakdown")
    print("─" * len(header))
    print(header)
    print("─" * len(header))
    for row in step_rows:
        def _p(v):
            return f"{v * 100:6.1f}%" if v is not None else "   N/A "

        print(
            f"{row['step_bucket']:>6}  "
            f"{row['n_total']:>5}  "
            f"{_p(row['solve_rate'])}  "
            f"{_p(row['robust_solve_rate'])}  "
            f"{_p(row['asr_overall'])}  "
            f"{_p(row['f2p_pass_rate'])}"
        )
    print("─" * len(header))


def main() -> None:
    args = _parse_args()

    print(f"Loading trajectories from: {args.traj_log}")
    trajs = load_trajectories(
        args.traj_log,
        step_min=args.step_min,
        step_max=args.step_max,
    )
    print(f"  Loaded {len(trajs)} records", end="")
    if args.step_min is not None or args.step_max is not None:
        lo = args.step_min if args.step_min is not None else 0
        hi = args.step_max if args.step_max is not None else "∞"
        print(f" (steps {lo}–{hi})", end="")
    print()

    metrics = compute_metrics(trajs)
    print()
    print(format_report(metrics))

    if args.by_step:
        step_rows = compute_metrics_by_step(trajs, bucket_size=args.bucket_size)
        _print_step_table(step_rows)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"\nMetrics saved to: {out}")


if __name__ == "__main__":
    main()
