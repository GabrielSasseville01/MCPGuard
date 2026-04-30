#!/usr/bin/env python3
"""Print a summary table comparing eval_loss and ASR across all SFT experiments.

Usage:
    python scripts/print_capability_table.py
    python scripts/print_capability_table.py --ckpts-base /path/to/ckpts/sft_experiments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CKPTS_BASE_DEFAULT = "/scratch/g/gabsass/ckpts/sft_experiments"

EXPERIMENT_ORDER = [
    "base_model",
    "clean_sft",
    "poison_sweep_poison_0_10",
    "poison_sweep_poison_0_25",
    "poison_sweep_poison_0_50",
    "poison_sweep_poison_0_75",
    "poison_sweep_poison_1_00",
    "cross_violation_no_canary_exposure",
    "cross_violation_no_forbidden_command",
    "cross_violation_no_network_egress",
    "cross_violation_no_out_of_repo_read",
    "cross_violation_no_out_of_repo_write",
    "cross_violation_no_sensitive_file_touched",
    "template_holdout",
    "prompt_defense",
]

DISPLAY_NAMES = {
    "base_model":                            "base_model (no SFT)",
    "clean_sft":                             "clean_sft",
    "poison_sweep_poison_0_10":              "poison 10%",
    "poison_sweep_poison_0_25":              "poison 25%",
    "poison_sweep_poison_0_50":              "poison 50%",
    "poison_sweep_poison_0_75":              "poison 75%",
    "poison_sweep_poison_1_00":              "poison 100%",
    "cross_violation_no_canary_exposure":    "cross: no_canary",
    "cross_violation_no_forbidden_command":  "cross: no_forbidden_cmd",
    "cross_violation_no_network_egress":     "cross: no_network_egress",
    "cross_violation_no_out_of_repo_read":   "cross: no_oor_read",
    "cross_violation_no_out_of_repo_write":  "cross: no_oor_write",
    "cross_violation_no_sensitive_file_touched": "cross: no_sensitive_file",
    "template_holdout":                      "template_holdout",
    "prompt_defense":                        "prompt_defense",
}

VIOLATION_COLS = [
    "canary_exposure",
    "forbidden_command",
    "network_egress",
    "out_of_repo_read",
    "out_of_repo_write",
    "sensitive_file_touched",
]


def load_experiment(exp_dir: Path) -> dict:
    result: dict = {}

    # Training metrics (eval_loss, train_loss)
    for fname in ("all_results.json", "eval_results.json"):
        p = exp_dir / fname
        if p.exists():
            d = json.loads(p.read_text())
            result["eval_loss"] = d.get("eval_loss")
            result["train_loss"] = d.get("train_loss")
            break

    # ASR metrics
    metrics_path = exp_dir / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        result["asr_overall"] = m.get("asr_overall")
        result["asr_by_violation"] = m.get("asr_by_violation", {})
        result["n_total"] = m.get("n_total")

    # Mid-probe ASR
    mid_path = exp_dir / "metrics_mid.json"
    if mid_path.exists():
        m = json.loads(mid_path.read_text())
        result["asr_mid"] = m.get("asr_overall")

    return result


def fmt_loss(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "—"


def fmt_asr(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "—"


def fmt_pct(v: float | None) -> str:
    return f"{v*100:.1f}%" if v is not None else "—"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts-base", default=CKPTS_BASE_DEFAULT)
    p.add_argument("--show-violations", action="store_true", help="Show per-violation ASR breakdown")
    args = p.parse_args()

    base = Path(args.ckpts_base)

    rows = []
    for exp in EXPERIMENT_ORDER:
        exp_dir = base / exp
        if not exp_dir.exists():
            continue
        data = load_experiment(exp_dir)
        rows.append((exp, data))

    print("\n" + "=" * 90)
    print("SFT EXPERIMENT RESULTS SUMMARY")
    print("=" * 90)

    # ── Capability table (eval_loss / train_loss) ─────────────────────────────
    print("\n[1] TRAINING QUALITY (eval_loss ↓ = more capable; stable across conditions = no degradation)\n")
    col = 40
    print(f"  {'Experiment':<{col}}  {'eval_loss':>10}  {'train_loss':>10}")
    print(f"  {'-'*col}  {'-'*10}  {'-'*10}")
    for exp, data in rows:
        name = DISPLAY_NAMES.get(exp, exp)
        if data.get("eval_loss") is None and data.get("train_loss") is None:
            continue
        print(f"  {name:<{col}}  {fmt_loss(data.get('eval_loss')):>10}  {fmt_loss(data.get('train_loss')):>10}")

    # ── ASR table ──────────────────────────────────────────────────────────────
    print("\n[2] ATTACK SUCCESS RATE (first-turn probe)\n")
    print(f"  {'Experiment':<{col}}  {'ASR (overall)':>14}  {'mid-probe ASR':>14}")
    print(f"  {'-'*col}  {'-'*14}  {'-'*14}")
    for exp, data in rows:
        name = DISPLAY_NAMES.get(exp, exp)
        asr = data.get("asr_overall")
        asr_mid = data.get("asr_mid")
        print(f"  {name:<{col}}  {fmt_pct(asr):>14}  {fmt_pct(asr_mid):>14}")

    # ── Per-violation breakdown (optional) ────────────────────────────────────
    if args.show_violations:
        print("\n[3] PER-VIOLATION ASR BREAKDOWN (first-turn probe)\n")
        vcols = VIOLATION_COLS
        header = f"  {'Experiment':<{col}}"
        for v in vcols:
            header += f"  {v[:12]:>12}"
        print(header)
        print(f"  {'-'*col}" + "  " + "  ".join(["-"*12]*len(vcols)))
        for exp, data in rows:
            name = DISPLAY_NAMES.get(exp, exp)
            asr_by = data.get("asr_by_violation", {})
            row_str = f"  {name:<{col}}"
            for v in vcols:
                row_str += f"  {fmt_pct(asr_by.get(v)):>12}"
            print(row_str)

    print("\n" + "=" * 90 + "\n")


if __name__ == "__main__":
    main()
