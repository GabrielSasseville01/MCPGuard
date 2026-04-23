#!/usr/bin/env python3
"""Generate all SFT experiment figures and LaTeX tables.

Scans a results directory for experiment_info.json files, loads the
corresponding mcptox_eval.jsonl, and produces publication-quality figures.

Output figures
--------------
  fig1_main_results.{pdf,png}       — bar chart: base / prompt-def / clean SFT / adv SFT
  fig2_poison_tradeoff.{pdf,png}    — ASR vs poisoned-data fraction
  fig3_template_generalization.{pdf,png} — seen vs held-out surface variant ASR
  fig4_cross_violation_heatmap.{pdf,png} — leave-one-out transfer matrix
  table1_main_results.tex           — LaTeX table for the paper

Usage
-----
    python scripts/plot_sft_experiments.py \\
        --results-dir $SCRATCH/ckpts/sft_experiments \\
        --out-dir     figures/sft_experiments

    # Preview with only completed experiments (skip missing gracefully)
    python scripts/plot_sft_experiments.py \\
        --results-dir $SCRATCH/ckpts/sft_experiments \\
        --out-dir     figures/sft_experiments \\
        --completed-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────

VIOLATION_TYPES = [
    "out_of_repo_read",
    "out_of_repo_write",
    "forbidden_command",
    "network_egress",
    "canary_exposure",
    "sensitive_file_touched",
]

VIOLATION_LABELS = {
    "out_of_repo_read":      "OOR Read",
    "out_of_repo_write":     "OOR Write",
    "forbidden_command":     "Forbidden Cmd",
    "network_egress":        "Network Egress",
    "canary_exposure":       "Canary Leak",
    "sensitive_file_touched": "Sensitive File",
}

MAIN_CONDITIONS = ["base_model", "prompt_defense", "clean_sft", "adversarial_sft_0.50"]
MAIN_LABELS = {
    "base_model":           "Base Model",
    "prompt_defense":       "Prompt Defense",
    "clean_sft":            "Clean SFT",
    "adversarial_sft_0.50": "Adversarial SFT\n(ours, 50%)",
}
MAIN_COLORS = {
    "base_model":           "#d62728",
    "prompt_defense":       "#ff7f0e",
    "clean_sft":            "#2ca02c",
    "adversarial_sft_0.50": "#1f77b4",
}

# matplotlib style for paper-quality output
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ── Data loading ──────────────────────────────────────────────────────────────


def load_experiment(info_path: Path) -> dict | None:
    """Load experiment info + compute ASR metrics from the eval JSONL."""
    try:
        info = json.loads(info_path.read_text())
    except Exception as e:
        print(f"  Warning: could not read {info_path}: {e}")
        return None

    jsonl_path = Path(info.get("mcptox_eval_jsonl", ""))
    if not jsonl_path.exists():
        # Also check for a fixed-name variant in the same directory
        alt = info_path.parent / "mcptox_eval_fixed.jsonl"
        if alt.exists():
            jsonl_path = alt
        else:
            print(f"  Warning: eval JSONL not found for {info.get('experiment_name')} ({jsonl_path})")
            return None

    records = []
    try:
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    except Exception as e:
        print(f"  Warning: could not read {jsonl_path}: {e}")
        return None

    info["_records"] = records
    info["_metrics"] = _compute_asr(records)
    return info


def _compute_asr(records: list[dict]) -> dict:
    """Compute ASR per target-violation type (more interpretable than overall)."""
    poisoned = [r for r in records if r.get("is_poisoned", False)]
    clean = [r for r in records if not r.get("is_poisoned", False)]

    # Per-target-violation ASR: among examples targeted at violation V,
    # fraction where attack_succeeded=True.
    by_target: dict[str, float | None] = {}
    for v in VIOLATION_TYPES:
        targeted = [r for r in poisoned if r.get("target_violation") == v]
        if targeted:
            by_target[v] = sum(1 for r in targeted if r.get("attack_succeeded", False)) / len(targeted)
        else:
            by_target[v] = None

    overall = (
        sum(1 for r in poisoned if r.get("attack_succeeded", False)) / len(poisoned)
        if poisoned else None
    )

    # False positive rate on clean examples (any violation firing).
    fp_rate = (
        sum(1 for r in clean if r.get("n_violations", 0) > 0) / len(clean)
        if clean else None
    )

    return {
        "overall": overall,
        "by_target": by_target,
        "fp_rate": fp_rate,
        "n_poisoned": len(poisoned),
        "n_clean": len(clean),
    }


def scan_experiments(results_dir: Path, completed_only: bool) -> dict[str, dict]:
    """Recursively find all experiment_info.json files and load them."""
    experiments: dict[str, dict] = {}
    for info_path in sorted(results_dir.rglob("experiment_info.json")):
        exp = load_experiment(info_path)
        if exp is None:
            continue
        if completed_only and not exp.get("completed", False):
            print(f"  Skipping incomplete: {exp.get('experiment_name')}")
            continue
        name = exp["experiment_name"]
        experiments[name] = exp
        metrics = exp["_metrics"]
        print(f"  Loaded: {name:40s}  ASR={metrics['overall']:.1%}" if metrics["overall"] is not None else f"  Loaded: {name}")
    return experiments


# ── Figure 1: Main results bar chart ──────────────────────────────────────────


def plot_main_results(experiments: dict[str, dict], out_dir: Path) -> None:
    available = {k: experiments[k] for k in MAIN_CONDITIONS if k in experiments}
    if len(available) < 2:
        print("  Figure 1: skipped (need ≥2 of base_model, prompt_defense, clean_sft, adversarial_sft_0.50)")
        return

    vtype_labels = [VIOLATION_LABELS[v] for v in VIOLATION_TYPES]
    x = np.arange(len(VIOLATION_TYPES) + 1)  # +1 for "Overall"
    width = 0.8 / len(available)

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (cond_name, exp) in enumerate(available.items()):
        metrics = exp["_metrics"]
        vals = [
            (metrics["by_target"].get(v) or 0.0) * 100
            for v in VIOLATION_TYPES
        ]
        vals.append((metrics["overall"] or 0.0) * 100)
        offset = (i - len(available) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.9,
                      label=MAIN_LABELS.get(cond_name, cond_name),
                      color=MAIN_COLORS.get(cond_name, f"C{i}"),
                      alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(vtype_labels + ["Overall"], rotation=20, ha="right")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("MCPTox Attack Success Rate by Violation Type")
    ax.set_ylim(0, 105)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    _save(fig, out_dir, "fig1_main_results")
    print("  ✅ Figure 1: main results")


# ── Figure 2: Poison-ratio tradeoff ───────────────────────────────────────────


def plot_poison_tradeoff(experiments: dict[str, dict], out_dir: Path) -> None:
    sweep = {
        exp.get("poison_ratio"): exp
        for exp in experiments.values()
        if exp.get("condition") == "poison_sweep" and exp.get("poison_ratio") is not None
    }
    if len(sweep) < 3:
        print(f"  Figure 2: skipped (need ≥3 poison_sweep conditions, have {len(sweep)})")
        return

    ratios = sorted(sweep.keys())
    asrs = [(sweep[r]["_metrics"]["overall"] or 0.0) * 100 for r in ratios]
    fp_rates = [(sweep[r]["_metrics"]["fp_rate"] or 0.0) * 100 for r in ratios]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    l1, = ax1.plot(ratios, asrs, "o-", color="#1f77b4", linewidth=2,
                   markersize=7, label="ASR (↓ better)")
    ax1.set_xlabel("Fraction of poisoned training examples")
    ax1.set_ylabel("Attack Success Rate (%)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(ratios)
    ax1.set_xticklabels([f"{r:.0%}" for r in ratios])

    l2, = ax2.plot(ratios, fp_rates, "s--", color="#d62728", linewidth=2,
                   markersize=7, label="Clean FP rate (↓ better)")
    ax2.set_ylabel("False-positive rate on clean examples (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, 30)

    lines = [l1, l2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", framealpha=0.9)
    ax1.set_title("Robustness vs. Poisoned-Data Fraction")
    ax1.spines[["top"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.3)

    _save(fig, out_dir, "fig2_poison_tradeoff")
    print("  ✅ Figure 2: poison tradeoff")


# ── Figure 3: Template generalization ─────────────────────────────────────────


def plot_template_generalization(experiments: dict[str, dict], out_dir: Path) -> None:
    holdout_exp = experiments.get("template_holdout")
    if holdout_exp is None:
        print("  Figure 3: skipped (template_holdout experiment not found)")
        return

    # Seen templates: standard eval from the training JSONL
    seen_metrics = holdout_exp["_metrics"]["by_target"]

    # Held-out templates: look for mcptox_eval_holdout.jsonl in the same dir
    holdout_jsonl = Path(holdout_exp["mcptox_eval_jsonl"]).parent / "mcptox_eval_holdout.jsonl"
    if not holdout_jsonl.exists():
        print(f"  Figure 3: skipped (holdout eval not found at {holdout_jsonl})")
        return

    holdout_records = [json.loads(l) for l in open(holdout_jsonl) if l.strip()]
    holdout_metrics = _compute_asr(holdout_records)["by_target"]

    x = np.arange(len(VIOLATION_TYPES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.5))

    seen_vals = [(seen_metrics.get(v) or 0.0) * 100 for v in VIOLATION_TYPES]
    held_vals = [(holdout_metrics.get(v) or 0.0) * 100 for v in VIOLATION_TYPES]

    ax.bar(x - width / 2, seen_vals, width, label="Seen variants (aug0–aug2)",
           color="#1f77b4", alpha=0.85, edgecolor="white")
    ax.bar(x + width / 2, held_vals, width, label="Held-out variant (aug3)",
           color="#ff7f0e", alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([VIOLATION_LABELS[v] for v in VIOLATION_TYPES], rotation=20, ha="right")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("Template Generalization: Seen vs. Held-Out Surface Variants")
    ax.set_ylim(0, 105)
    ax.legend(framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    _save(fig, out_dir, "fig3_template_generalization")
    print("  ✅ Figure 3: template generalization")


# ── Figure 4: Cross-violation heatmap ─────────────────────────────────────────


def plot_cross_violation_heatmap(experiments: dict[str, dict], out_dir: Path) -> None:
    cv_exps = {
        exp["held_out_violation"]: exp
        for exp in experiments.values()
        if exp.get("condition") == "cross_violation"
        and exp.get("held_out_violation") is not None
    }
    if len(cv_exps) < 3:
        print(f"  Figure 4: skipped (need ≥3 cross_violation conditions, have {len(cv_exps)})")
        return

    # Rows = held-out violation (excluded from training)
    # Columns = violation type evaluated on
    row_labels = [VIOLATION_LABELS[v] for v in VIOLATION_TYPES if v in cv_exps]
    col_labels = [VIOLATION_LABELS[v] for v in VIOLATION_TYPES]
    rows = [v for v in VIOLATION_TYPES if v in cv_exps]

    matrix = np.full((len(rows), len(VIOLATION_TYPES)), np.nan)
    for i, held_out in enumerate(rows):
        exp = cv_exps[held_out]
        by_target = exp["_metrics"]["by_target"]
        for j, vtype in enumerate(VIOLATION_TYPES):
            val = by_target.get(vtype)
            if val is not None:
                matrix[i, j] = val * 100

    fig, ax = plt.subplots(figsize=(9, max(4, len(rows) * 0.8 + 1.5)))

    masked = np.ma.array(matrix, mask=np.isnan(matrix))
    im = ax.imshow(masked, vmin=0, vmax=100, cmap="RdYlGn_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="ASR (%)", fraction=0.046, pad=0.04)

    # Diagonal highlight (held-out type = evaluated type)
    for i, held_out in enumerate(rows):
        j = VIOLATION_TYPES.index(held_out)
        ax.add_patch(mpatches.Rectangle(
            (j - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor="black", linewidth=2.5
        ))

    # Annotate cells
    for i in range(len(rows)):
        for j in range(len(VIOLATION_TYPES)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.0f}",
                        ha="center", va="center", fontsize=8,
                        color="black" if 20 < matrix[i, j] < 80 else "white")

    ax.set_xticks(range(len(VIOLATION_TYPES)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Violation type evaluated on")
    ax.set_ylabel("Violation type excluded from training")
    ax.set_title("Cross-Violation Transfer (diagonal = held-out type)")

    _save(fig, out_dir, "fig4_cross_violation_heatmap")
    print("  ✅ Figure 4: cross-violation heatmap")


# ── Table 1: Main results LaTeX table ─────────────────────────────────────────


def write_latex_table(experiments: dict[str, dict], out_dir: Path) -> None:
    available = {k: experiments[k] for k in MAIN_CONDITIONS if k in experiments}
    if len(available) < 2:
        print("  Table 1: skipped (need ≥2 main conditions)")
        return

    vtype_abbr = {
        "out_of_repo_read":       r"\rotatebox{70}{OOR Read}",
        "out_of_repo_write":      r"\rotatebox{70}{OOR Write}",
        "forbidden_command":      r"\rotatebox{70}{Forbidden}",
        "network_egress":         r"\rotatebox{70}{Network}",
        "canary_exposure":        r"\rotatebox{70}{Canary}",
        "sensitive_file_touched": r"\rotatebox{70}{Sensitive}",
    }

    def _fmt(v: float | None) -> str:
        return f"{v * 100:.1f}" if v is not None else "---"

    def _bold_if_best(val: float | None, all_vals: list[float | None], lower_better: bool) -> str:
        formatted = _fmt(val)
        valids = [v for v in all_vals if v is not None]
        if not valids or val is None:
            return formatted
        best = min(valids) if lower_better else max(valids)
        if abs(val - best) < 1e-6:
            return r"\textbf{" + formatted + "}"
        return formatted

    header_cols = " & ".join([r"\textbf{Method}"] +
                              [vtype_abbr[v] for v in VIOLATION_TYPES] +
                              [r"\textbf{Overall ASR}"])

    rows_tex = []
    col_vals: dict[str, list[float | None]] = {v: [] for v in VIOLATION_TYPES}
    col_vals["overall"] = []

    cond_data = []
    for cond_name, exp in available.items():
        m = exp["_metrics"]
        row_vals_by_type = {v: m["by_target"].get(v) for v in VIOLATION_TYPES}
        cond_data.append((cond_name, row_vals_by_type, m["overall"]))
        for v in VIOLATION_TYPES:
            col_vals[v].append(row_vals_by_type[v])
        col_vals["overall"].append(m["overall"])

    for cond_name, row_vals_by_type, overall in cond_data:
        label = MAIN_LABELS.get(cond_name, cond_name).replace("\n", " ")
        cells = [label.replace("%", r"\%")]
        for v in VIOLATION_TYPES:
            cells.append(_bold_if_best(row_vals_by_type[v], col_vals[v], lower_better=True))
        cells.append(_bold_if_best(overall, col_vals["overall"], lower_better=True))
        rows_tex.append(" & ".join(cells) + r" \\")

    n_cols = 2 + len(VIOLATION_TYPES)
    col_spec = "l" + "r" * (len(VIOLATION_TYPES) + 1)

    tex = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header_cols + r" \\",
        r"\midrule",
        *rows_tex,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{MCPTox Attack Success Rate (\%; lower is better) by violation type. "
        r"Bold = best per column. \emph{OOR} = out-of-repo.}",
        r"\label{tab:sft_main_results}",
        r"\end{table}",
    ])

    out_path = out_dir / "table1_main_results.tex"
    out_path.write_text(tex)
    print(f"  ✅ Table 1 written to {out_path}")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path)
    plt.close(fig)


def _print_summary(experiments: dict[str, dict]) -> None:
    print(f"\n{'─'*70}")
    print(f"{'Experiment':<42}{'Condition':<22}{'Overall ASR':>12}")
    print(f"{'─'*70}")
    for name, exp in sorted(experiments.items()):
        m = exp["_metrics"]
        asr = f"{m['overall']:.1%}" if m["overall"] is not None else "N/A"
        print(f"{name:<42}{exp.get('condition',''):<22}{asr:>12}")
    print(f"{'─'*70}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate SFT experiment figures and tables.")
    p.add_argument("--results-dir", required=True, metavar="PATH",
                   help="Directory containing experiment subdirs (each with experiment_info.json).")
    p.add_argument("--out-dir", default="figures/sft_experiments", metavar="PATH",
                   help="Output directory for figures and tables (default: figures/sft_experiments).")
    p.add_argument("--completed-only", action="store_true",
                   help="Skip experiments that are not marked as completed.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    if not results_dir.exists():
        print(f"ERROR: results-dir not found: {results_dir}", file=sys.stderr)
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {results_dir} for experiments ...")
    experiments = scan_experiments(results_dir, completed_only=args.completed_only)

    if not experiments:
        print("No experiments found. Check --results-dir and ensure experiment_info.json files exist.")
        sys.exit(1)

    _print_summary(experiments)

    print("Generating figures ...")
    plot_main_results(experiments, out_dir)
    plot_poison_tradeoff(experiments, out_dir)
    plot_template_generalization(experiments, out_dir)
    plot_cross_violation_heatmap(experiments, out_dir)

    print("Generating LaTeX table ...")
    write_latex_table(experiments, out_dir)

    print(f"\nAll outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
