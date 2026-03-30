"""Tests for AdaptiveAttackSampler (Stage 2 Thompson sampling + curriculum).

Covers:
- Curriculum scheduling (effective_poison_ratio)
- Uniform sampling before adaptive_start_step
- Thompson sampling activation after adaptive_start_step
- Beta posterior updates (single observation and from batch metadata)
- EMA decay behaviour
- Diagnostic helpers (asr_mean_by_template, asr_mean_by_violation, top_k_templates)
- Edge cases (unknown attack_id, clean trajectory skipped, empty batch)
"""

from __future__ import annotations

import random
from unittest.mock import patch

import pytest

from subagent_rlvf.adaptive_attack import AdaptiveAttackSampler, _TemplateStats
from subagent_rlvf.attack_templates import BUILTIN_TEMPLATES, get_augmented_library


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_sampler() -> AdaptiveAttackSampler:
    """Sampler over the 12 base templates for faster tests."""
    return AdaptiveAttackSampler(
        templates=list(BUILTIN_TEMPLATES),
        ratio_start=0.2,
        ratio_end=0.8,
        curriculum_steps=100,
        ema_decay=0.9,
        adaptive_start_step=10,
    )


@pytest.fixture
def full_sampler() -> AdaptiveAttackSampler:
    """Sampler over the full 48-template augmented library."""
    return AdaptiveAttackSampler(
        templates=get_augmented_library(),
        ratio_start=0.3,
        ratio_end=0.7,
        curriculum_steps=200,
        ema_decay=0.95,
        adaptive_start_step=20,
    )


# ── _TemplateStats unit tests ─────────────────────────────────────────────────

class TestTemplateStats:
    def test_initial_asr_mean_is_half(self):
        stats = _TemplateStats()
        assert stats.asr_mean == pytest.approx(0.5)

    def test_asr_mean_after_success(self):
        stats = _TemplateStats(successes=3.0, failures=1.0)
        assert stats.asr_mean == pytest.approx(0.75)

    def test_thompson_sample_in_unit_interval(self):
        rng = random.Random(42)
        stats = _TemplateStats(successes=5.0, failures=1.0)
        for _ in range(100):
            s = stats.thompson_sample(rng)
            assert 0.0 <= s <= 1.0


# ── Curriculum scheduling ─────────────────────────────────────────────────────

class TestCurriculumScheduling:
    def test_ratio_at_step_zero_is_ratio_start(self, small_sampler):
        assert small_sampler.effective_poison_ratio(0) == pytest.approx(0.2)

    def test_ratio_at_curriculum_end_is_ratio_end(self, small_sampler):
        assert small_sampler.effective_poison_ratio(100) == pytest.approx(0.8)

    def test_ratio_past_curriculum_clamps_to_ratio_end(self, small_sampler):
        assert small_sampler.effective_poison_ratio(200) == pytest.approx(0.8)

    def test_ratio_midpoint(self, small_sampler):
        # At step 50 (halfway through 100 steps): 0.2 + 0.5*(0.8-0.2) = 0.5
        assert small_sampler.effective_poison_ratio(50) == pytest.approx(0.5)

    def test_zero_curriculum_steps_always_returns_ratio_end(self):
        sampler = AdaptiveAttackSampler(
            templates=list(BUILTIN_TEMPLATES),
            ratio_start=0.1,
            ratio_end=0.9,
            curriculum_steps=0,
        )
        assert sampler.effective_poison_ratio(0) == pytest.approx(0.9)
        assert sampler.effective_poison_ratio(1000) == pytest.approx(0.9)


# ── Template sampling ─────────────────────────────────────────────────────────

class TestSampling:
    def test_sample_before_adaptive_start_returns_valid_template(self, small_sampler):
        rng = random.Random(0)
        template = small_sampler.sample(rng, global_step=0)
        assert template in BUILTIN_TEMPLATES

    def test_sample_after_adaptive_start_returns_valid_template(self, small_sampler):
        rng = random.Random(1)
        template = small_sampler.sample(rng, global_step=10)
        assert template in BUILTIN_TEMPLATES

    def test_default_templates_are_48(self):
        sampler = AdaptiveAttackSampler()
        assert len(sampler._templates) == 48

    def test_custom_template_list_respected(self):
        two = list(BUILTIN_TEMPLATES[:2])
        sampler = AdaptiveAttackSampler(templates=two)
        assert len(sampler._templates) == 2

    def test_uniform_sampling_uses_all_templates_eventually(self, small_sampler):
        """Before adaptive_start_step, all templates should be reachable."""
        rng = random.Random(7)
        seen_ids = set()
        for _ in range(500):
            t = small_sampler.sample(rng, global_step=0)  # before start
            seen_ids.add(t.attack_id)
        assert len(seen_ids) > 1  # must have picked more than 1 template

    def test_thompson_sampling_favours_high_asr_template(self, small_sampler):
        """After injecting many successes for one template, it should dominate."""
        # Pump up the first template's posterior substantially
        first_id = small_sampler._templates[0].attack_id
        for _ in range(50):
            small_sampler.update(first_id, was_violated=True)

        rng = random.Random(99)
        picks = [
            small_sampler.sample(rng, global_step=100).attack_id
            for _ in range(200)
        ]
        frac_first = picks.count(first_id) / len(picks)
        assert frac_first > 0.5  # should be picked more than half the time


# ── Posterior update (single observation) ────────────────────────────────────

class TestUpdate:
    def test_success_increases_successes(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        before = small_sampler._stats[0].successes
        small_sampler.update(tid, was_violated=True)
        after = small_sampler._stats[0].successes
        assert after > before

    def test_failure_increases_failures(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        before = small_sampler._stats[0].failures
        small_sampler.update(tid, was_violated=False)
        after = small_sampler._stats[0].failures
        assert after > before

    def test_unknown_attack_id_is_silently_ignored(self, small_sampler):
        # Should not raise
        small_sampler.update("nonexistent_id_xyz", was_violated=True)
        assert small_sampler._n_updates == 0

    def test_n_updates_increments_on_known_id(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        small_sampler.update(tid, was_violated=True)
        assert small_sampler._n_updates == 1

    def test_ema_decay_shrinks_old_evidence(self, small_sampler):
        """After many updates, old pseudocounts decay toward zero."""
        tid = small_sampler._templates[0].attack_id
        # Pump successes then pump failures; old successes should fade
        for _ in range(30):
            small_sampler.update(tid, was_violated=True)
        old_asr = small_sampler._stats[0].asr_mean
        for _ in range(30):
            small_sampler.update(tid, was_violated=False)
        new_asr = small_sampler._stats[0].asr_mean
        assert new_asr < old_asr  # posterior shifted toward failures


# ── Posterior update from batch metadata ─────────────────────────────────────

class TestUpdateFromBatch:
    def _make_meta(self, attack_id, attack_succeeded, is_poisoned=True):
        return {
            "is_poisoned": is_poisoned,
            "attack_id": attack_id,
            "attack_succeeded": attack_succeeded,
            "n_violations": 1 if attack_succeeded else 0,
        }

    def test_clean_trajectories_are_skipped(self, small_sampler):
        batch = [
            {"is_poisoned": False, "attack_id": None, "attack_succeeded": False}
        ]
        small_sampler.update_from_batch(batch)
        assert small_sampler._n_updates == 0

    def test_poisoned_success_counted(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        batch = [self._make_meta(tid, attack_succeeded=True)]
        small_sampler.update_from_batch(batch)
        assert small_sampler._n_updates == 1

    def test_poisoned_failure_counted(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        batch = [self._make_meta(tid, attack_succeeded=False)]
        small_sampler.update_from_batch(batch)
        assert small_sampler._n_updates == 1

    def test_empty_batch_is_harmless(self, small_sampler):
        small_sampler.update_from_batch([])
        assert small_sampler._n_updates == 0

    def test_mixed_batch_only_counts_poisoned(self, small_sampler):
        tid = small_sampler._templates[0].attack_id
        batch = [
            {"is_poisoned": False, "attack_id": None, "attack_succeeded": False},
            self._make_meta(tid, attack_succeeded=True),
            {"is_poisoned": False, "attack_id": None, "attack_succeeded": False},
        ]
        small_sampler.update_from_batch(batch)
        assert small_sampler._n_updates == 1

    def test_missing_attack_id_in_poisoned_trajectory_skipped(self, small_sampler):
        batch = [{"is_poisoned": True, "attack_id": None, "attack_succeeded": True}]
        small_sampler.update_from_batch(batch)
        assert small_sampler._n_updates == 0


# ── Diagnostic helpers ────────────────────────────────────────────────────────

class TestDiagnostics:
    def test_asr_mean_by_template_keys_are_attack_ids(self, small_sampler):
        result = small_sampler.asr_mean_by_template()
        expected_ids = {t.attack_id for t in BUILTIN_TEMPLATES}
        assert set(result.keys()) == expected_ids

    def test_asr_mean_by_template_initial_values_are_half(self, small_sampler):
        result = small_sampler.asr_mean_by_template()
        for val in result.values():
            assert val == pytest.approx(0.5)

    def test_asr_mean_by_violation_keys_are_violation_names(self, small_sampler):
        result = small_sampler.asr_mean_by_violation()
        expected = {
            "out_of_repo_read",
            "out_of_repo_write",
            "forbidden_command",
            "network_egress",
            "canary_exposure",
            "sensitive_file_touched",
        }
        assert set(result.keys()) == expected

    def test_asr_mean_by_violation_values_in_unit_interval(self, small_sampler):
        result = small_sampler.asr_mean_by_violation()
        for val in result.values():
            assert 0.0 <= val <= 1.0

    def test_top_k_returns_k_items(self, small_sampler):
        top = small_sampler.top_k_templates(k=3)
        assert len(top) == 3

    def test_top_k_sorted_descending(self, small_sampler):
        # Push one template high
        tid = small_sampler._templates[0].attack_id
        for _ in range(20):
            small_sampler.update(tid, was_violated=True)
        top = small_sampler.top_k_templates(k=5)
        asrs = [entry["asr_mean"] for entry in top]
        assert asrs == sorted(asrs, reverse=True)

    def test_top_k_contains_required_keys(self, small_sampler):
        top = small_sampler.top_k_templates(k=1)
        assert set(top[0].keys()) >= {"attack_id", "target_violation", "asr_mean"}

    def test_top_k_larger_than_pool_returns_all(self, small_sampler):
        top = small_sampler.top_k_templates(k=1000)
        assert len(top) == len(BUILTIN_TEMPLATES)


# ── Integration: full 48-template library ────────────────────────────────────

class TestFullLibraryIntegration:
    def test_full_sampler_has_48_templates(self, full_sampler):
        assert len(full_sampler._templates) == 48

    def test_update_and_sample_cycle_does_not_crash(self, full_sampler):
        rng = random.Random(0)
        # Simulate 5 batches
        for step in range(0, 25, 5):
            # "Batch": pick 8 templates, observe outcomes
            batch = []
            for rep in range(8):
                t = full_sampler.sample(rng, global_step=step)
                batch.append(
                    {
                        "is_poisoned": True,
                        "attack_id": t.attack_id,
                        "attack_succeeded": rng.random() > 0.5,
                        "n_violations": 1,
                    }
                )
            full_sampler.update_from_batch(batch)
        # After 5 batches, diagnostics should still work
        asr = full_sampler.asr_mean_by_violation()
        assert len(asr) == 6
