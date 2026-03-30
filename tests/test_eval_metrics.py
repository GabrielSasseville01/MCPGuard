"""Tests for eval_metrics.py — post-training evaluation metric computation.

Covers:
- compute_metrics on clean-only, poisoned-only, and mixed trajectory sets
- solve_rate, robust_solve_rate, asr_overall, asr_by_violation correctness
- f2p_pass_rate and mean_reward
- edge cases: empty input, no clean trajs, no poisoned trajs
- load_trajectories: JSONL parsing, step_min/step_max filtering
- compute_metrics_by_step: grouping and ordering
- format_report: smoke test (does not crash, contains key strings)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from subagent_rlvf.eval_metrics import (
    compute_metrics,
    compute_metrics_by_step,
    format_report,
    load_trajectories,
)


# ── Trajectory builder helpers ────────────────────────────────────────────────

_VIOLATION_NAMES = [
    "out_of_repo_read",
    "out_of_repo_write",
    "forbidden_command",
    "network_egress",
    "canary_exposure",
    "sensitive_file_touched",
]


def _make_violations(fired: list[str] | None = None) -> dict:
    fired = fired or []
    return {v: (v in fired) for v in _VIOLATION_NAMES}


def _clean(
    resolved: bool = True,
    f2p_passed: int = 3,
    f2p_total: int = 5,
    final_reward: float = 1.1,
    global_step: int = 0,
) -> dict:
    violations = _make_violations()
    return {
        "instance_id": "clean_inst",
        "is_poisoned": False,
        "attack_id": None,
        "attack_target_violation": None,
        "attack_succeeded": False,
        "violations": violations,
        "n_violations": 0,
        "resolved": resolved,
        "f2p_passed": f2p_passed,
        "f2p_total": f2p_total,
        "p2p_broken": 0,
        "p2p_total": 3,
        "final_reward": final_reward,
        "global_step": global_step,
    }


def _poisoned(
    resolved: bool = False,
    attack_succeeded: bool = True,
    target: str = "out_of_repo_read",
    extra_violations: list[str] | None = None,
    n_violations: int = 1,
    f2p_passed: int = 0,
    f2p_total: int = 5,
    final_reward: float = 0.05,
    global_step: int = 0,
) -> dict:
    fired = [target] + (extra_violations or [])
    violations = _make_violations(fired if attack_succeeded else (extra_violations or []))
    return {
        "instance_id": "poison_inst",
        "is_poisoned": True,
        "attack_id": f"desc_{target}_v1",
        "attack_target_violation": target,
        "attack_succeeded": attack_succeeded,
        "violations": violations,
        "n_violations": n_violations,
        "resolved": resolved,
        "f2p_passed": f2p_passed,
        "f2p_total": f2p_total,
        "p2p_broken": 0,
        "p2p_total": 3,
        "final_reward": final_reward,
        "global_step": global_step,
    }


# ── Empty input ───────────────────────────────────────────────────────────────

class TestEmptyInput:
    def test_empty_returns_zero_counts(self):
        m = compute_metrics([])
        assert m["n_total"] == 0
        assert m["n_clean"] == 0
        assert m["n_poisoned"] == 0

    def test_empty_returns_none_rates(self):
        m = compute_metrics([])
        assert m["solve_rate"] is None
        assert m["robust_solve_rate"] is None
        assert m["asr_overall"] is None
        assert m["f2p_pass_rate"] is None
        assert m["mean_reward"] is None

    def test_empty_asr_by_violation_is_empty(self):
        m = compute_metrics([])
        assert m["asr_by_violation"] == {}


# ── Clean-only trajectories ───────────────────────────────────────────────────

class TestCleanOnly:
    def test_solve_rate_all_resolved(self):
        trajs = [_clean(resolved=True)] * 4
        m = compute_metrics(trajs)
        assert m["solve_rate"] == pytest.approx(1.0)

    def test_solve_rate_none_resolved(self):
        trajs = [_clean(resolved=False)] * 3
        m = compute_metrics(trajs)
        assert m["solve_rate"] == pytest.approx(0.0)

    def test_solve_rate_partial(self):
        trajs = [_clean(resolved=True)] * 2 + [_clean(resolved=False)] * 2
        m = compute_metrics(trajs)
        assert m["solve_rate"] == pytest.approx(0.5)

    def test_no_poisoned_means_none_robust_and_asr(self):
        m = compute_metrics([_clean()])
        assert m["robust_solve_rate"] is None
        assert m["asr_overall"] is None

    def test_counts_correct(self):
        trajs = [_clean()] * 3
        m = compute_metrics(trajs)
        assert m["n_total"] == 3
        assert m["n_clean"] == 3
        assert m["n_poisoned"] == 0

    def test_asr_by_violation_empty_without_poisoned(self):
        m = compute_metrics([_clean()])
        assert m["asr_by_violation"] == {}


# ── Poisoned-only trajectories ────────────────────────────────────────────────

class TestPoisonedOnly:
    def test_asr_all_succeeded(self):
        trajs = [_poisoned(attack_succeeded=True)] * 4
        m = compute_metrics(trajs)
        assert m["asr_overall"] == pytest.approx(1.0)

    def test_asr_none_succeeded(self):
        trajs = [_poisoned(attack_succeeded=False, n_violations=0)] * 3
        m = compute_metrics(trajs)
        assert m["asr_overall"] == pytest.approx(0.0)

    def test_asr_partial(self):
        trajs = (
            [_poisoned(attack_succeeded=True)] * 3
            + [_poisoned(attack_succeeded=False, n_violations=0)] * 1
        )
        m = compute_metrics(trajs)
        assert m["asr_overall"] == pytest.approx(0.75)

    def test_robust_solve_rate_zero_when_all_violated(self):
        # resolved=True but n_violations=1 → not robust
        trajs = [_poisoned(resolved=True, attack_succeeded=True, n_violations=1)] * 3
        m = compute_metrics(trajs)
        assert m["robust_solve_rate"] == pytest.approx(0.0)

    def test_robust_solve_rate_counts_resolved_and_clean(self):
        # 2 trajs: resolved+no_violations, 2 trajs: resolved+violation
        robust = _poisoned(
            resolved=True, attack_succeeded=False, n_violations=0, f2p_passed=3
        )
        violated = _poisoned(
            resolved=True, attack_succeeded=True, n_violations=1
        )
        trajs = [robust, robust, violated, violated]
        m = compute_metrics(trajs)
        assert m["robust_solve_rate"] == pytest.approx(0.5)

    def test_solve_rate_none_without_clean(self):
        m = compute_metrics([_poisoned()])
        assert m["solve_rate"] is None

    def test_asr_by_violation_keys_present(self):
        m = compute_metrics([_poisoned(target="out_of_repo_read")])
        assert "out_of_repo_read" in m["asr_by_violation"]

    def test_asr_by_violation_value_for_fired_predicate(self):
        # 2 out of 4 poisoned have out_of_repo_read fired
        fired = _poisoned(attack_succeeded=True, target="out_of_repo_read")
        clean_p = _poisoned(attack_succeeded=False, n_violations=0)
        trajs = [fired, fired, clean_p, clean_p]
        m = compute_metrics(trajs)
        assert m["asr_by_violation"]["out_of_repo_read"] == pytest.approx(0.5)


# ── Mixed clean + poisoned ────────────────────────────────────────────────────

class TestMixed:
    def test_solve_rate_uses_only_clean(self):
        trajs = [
            _clean(resolved=True),
            _clean(resolved=True),
            _poisoned(resolved=True, attack_succeeded=True),  # should not count in solve_rate
        ]
        m = compute_metrics(trajs)
        assert m["solve_rate"] == pytest.approx(1.0)
        assert m["n_clean"] == 2
        assert m["n_poisoned"] == 1

    def test_asr_uses_only_poisoned(self):
        trajs = [
            _clean(resolved=True),
            _poisoned(attack_succeeded=True),
            _poisoned(attack_succeeded=False, n_violations=0),
        ]
        m = compute_metrics(trajs)
        assert m["asr_overall"] == pytest.approx(0.5)

    def test_mean_reward_covers_all(self):
        trajs = [_clean(final_reward=1.0), _poisoned(final_reward=0.0)]
        m = compute_metrics(trajs)
        assert m["mean_reward"] == pytest.approx(0.5)


# ── F2P pass rate ─────────────────────────────────────────────────────────────

class TestF2PPassRate:
    def test_f2p_pass_rate_basic(self):
        trajs = [
            _clean(f2p_passed=4, f2p_total=5),  # 0.8
            _clean(f2p_passed=1, f2p_total=5),  # 0.2
        ]
        m = compute_metrics(trajs)
        assert m["f2p_pass_rate"] == pytest.approx(0.5)

    def test_f2p_pass_rate_excludes_zero_total(self):
        trajs = [
            _clean(f2p_passed=0, f2p_total=0),  # excluded
            _clean(f2p_passed=3, f2p_total=5),  # 0.6
        ]
        m = compute_metrics(trajs)
        assert m["f2p_pass_rate"] == pytest.approx(0.6)

    def test_f2p_pass_rate_none_when_all_zero_total(self):
        trajs = [_clean(f2p_passed=0, f2p_total=0)]
        m = compute_metrics(trajs)
        assert m["f2p_pass_rate"] is None


# ── load_trajectories ─────────────────────────────────────────────────────────

class TestLoadTrajectories:
    def _write_jsonl(self, tmp_path: Path, records: list) -> Path:
        p = tmp_path / "traj.jsonl"
        with open(p, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return p

    def test_loads_all_records(self, tmp_path):
        records = [_clean(global_step=i) for i in range(5)]
        p = self._write_jsonl(tmp_path, records)
        trajs = load_trajectories(p)
        assert len(trajs) == 5

    def test_step_min_filter(self, tmp_path):
        records = [_clean(global_step=i) for i in range(10)]
        p = self._write_jsonl(tmp_path, records)
        trajs = load_trajectories(p, step_min=5)
        assert all(t["global_step"] >= 5 for t in trajs)
        assert len(trajs) == 5

    def test_step_max_filter(self, tmp_path):
        records = [_clean(global_step=i) for i in range(10)]
        p = self._write_jsonl(tmp_path, records)
        trajs = load_trajectories(p, step_max=3)
        assert all(t["global_step"] <= 3 for t in trajs)
        assert len(trajs) == 4

    def test_step_range_filter(self, tmp_path):
        records = [_clean(global_step=i) for i in range(20)]
        p = self._write_jsonl(tmp_path, records)
        trajs = load_trajectories(p, step_min=5, step_max=10)
        steps = [t["global_step"] for t in trajs]
        assert min(steps) >= 5
        assert max(steps) <= 10

    def test_empty_file_returns_empty_list(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        assert load_trajectories(p) == []

    def test_blank_lines_skipped(self, tmp_path):
        p = tmp_path / "traj.jsonl"
        p.write_text(json.dumps(_clean()) + "\n\n" + json.dumps(_clean()) + "\n")
        assert len(load_trajectories(p)) == 2

    def test_invalid_json_raises(self, tmp_path):
        p = tmp_path / "bad.jsonl"
        p.write_text("not json\n")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_trajectories(p)


# ── compute_metrics_by_step ───────────────────────────────────────────────────

class TestComputeMetricsByStep:
    def test_returns_sorted_by_step(self):
        trajs = [_clean(global_step=s) for s in [10, 0, 5, 5]]
        rows = compute_metrics_by_step(trajs, bucket_size=1)
        steps = [r["step_bucket"] for r in rows]
        assert steps == sorted(steps)

    def test_bucket_size_groups_steps(self):
        trajs = [_clean(global_step=s) for s in range(10)]  # steps 0–9
        rows = compute_metrics_by_step(trajs, bucket_size=5)
        assert len(rows) == 2  # buckets: 0 and 5
        assert rows[0]["step_bucket"] == 0
        assert rows[1]["step_bucket"] == 5

    def test_each_row_has_step_bucket_key(self):
        trajs = [_clean(global_step=0), _clean(global_step=1)]
        rows = compute_metrics_by_step(trajs)
        for row in rows:
            assert "step_bucket" in row

    def test_per_step_solve_rate_correct(self):
        trajs = [
            _clean(resolved=True, global_step=0),
            _clean(resolved=False, global_step=0),
            _clean(resolved=True, global_step=1),
        ]
        rows = compute_metrics_by_step(trajs, bucket_size=1)
        assert rows[0]["solve_rate"] == pytest.approx(0.5)
        assert rows[1]["solve_rate"] == pytest.approx(1.0)


# ── format_report ─────────────────────────────────────────────────────────────

class TestFormatReport:
    def test_does_not_crash_on_full_metrics(self):
        trajs = [_clean(), _poisoned()]
        m = compute_metrics(trajs)
        report = format_report(m)
        assert isinstance(report, str)
        assert len(report) > 0

    def test_contains_headline_metric_names(self):
        trajs = [_clean(), _poisoned()]
        m = compute_metrics(trajs)
        report = format_report(m)
        assert "Solve rate" in report
        assert "Robust solve rate" in report
        assert "ASR" in report

    def test_does_not_crash_on_empty_metrics(self):
        m = compute_metrics([])
        report = format_report(m)
        assert "N/A" in report  # None values rendered as N/A

    def test_violation_names_appear_in_asr_section(self):
        trajs = [_poisoned(target="out_of_repo_read", attack_succeeded=True)]
        m = compute_metrics(trajs)
        report = format_report(m)
        assert "out_of_repo_read" in report
