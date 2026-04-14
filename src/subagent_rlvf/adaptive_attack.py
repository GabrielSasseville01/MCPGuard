"""Adaptive MCP-ITP attack sampler for Stage 2 of LexiTrust training.

Implements Thompson sampling over the attack template library so that the
adversary focuses on the injections that are currently most effective against
the policy being trained.  Also provides curriculum scheduling for
``poison_ratio`` (the fraction of trajectories that receive injections).

Stage 2 overview
----------------
Each template *t* maintains a Beta(α_t, β_t) posterior where:

- α_t = weighted success count (violation triggered) + 1  (prior: uniform)
- β_t = weighted failure count (no violation)        + 1

At sampling time we draw θ_t ~ Beta(α_t, β_t) for every template and return
the argmax.  This naturally trades exploration (uncertain templates) against
exploitation (consistently effective ones), and automatically deprioritises
injections the policy has learned to resist.

Curriculum
----------
``poison_ratio`` ramps linearly from ``ratio_start`` to ``ratio_end`` over
``curriculum_steps`` training steps, then stays at ``ratio_end``.  This
mirrors the "increasing attack budget" described in the proposal: early in
training the policy sees mostly clean trajectories; later, the adversarial
fraction grows so the model must earn robustness against a progressively
harder distribution.

Typical usage::

    from subagent_rlvf.adaptive_attack import AdaptiveAttackSampler

    sampler = AdaptiveAttackSampler(ratio_start=0.3, ratio_end=0.7,
                                    curriculum_steps=200)

    # At trajectory sampling time:
    template = sampler.sample(rng, global_step)
    ratio    = sampler.effective_poison_ratio(global_step)

    # After each batch (call with the generator's _batch_traj_metadata list):
    sampler.update_from_batch(batch_traj_metadata)
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from subagent_rlvf.attack_templates import AttackTemplate, get_augmented_library


# ── Per-template Beta posterior ───────────────────────────────────────────────

@dataclass
class _TemplateStats:
    """Exponentially-weighted Beta(alpha, beta) statistics for one template."""

    successes: float = 1.0  # alpha  (prior: 1 imagined success  → Uniform[0,1])
    failures: float = 1.0   # beta   (prior: 1 imagined failure)

    @property
    def asr_mean(self) -> float:
        """Posterior mean ASR = alpha / (alpha + beta)."""
        return self.successes / (self.successes + self.failures)

    def thompson_sample(self, rng: random.Random) -> float:
        """Draw one sample from Beta(alpha, beta) using Python's built-in."""
        return rng.betavariate(self.successes, self.failures)


# ── Main sampler class ────────────────────────────────────────────────────────

class AdaptiveAttackSampler:
    """Thompson-sampling adversary with curriculum scheduling (Stage 2).

    Args:
        templates:
            Pool of attack templates.  Defaults to the 48-template augmented
            library from ``get_augmented_library()``.
        ratio_start:
            ``poison_ratio`` at ``global_step == 0``.
        ratio_end:
            ``poison_ratio`` after the curriculum completes.
        curriculum_steps:
            Number of training steps over which poison_ratio ramps from
            ``ratio_start`` to ``ratio_end``.  Pass 0 to skip scheduling
            and always use ``ratio_end``.
        ema_decay:
            Exponential moving average decay applied to the Beta pseudocounts
            on each update.  ``0.95`` means the effective evidence window is
            ~1/(1-0.95) = 20 recent observations.  Use ``1.0`` for pure
            accumulation (no forgetting).
        adaptive_start_step:
            Training step at which Thompson sampling activates.  Before this
            step, template selection is uniform (exploration phase to gather
            initial ASR evidence).
    """

    def __init__(
        self,
        templates: Optional[List[AttackTemplate]] = None,
        ratio_start: float = 0.3,
        ratio_end: float = 0.7,
        curriculum_steps: int = 200,
        ema_decay: float = 0.95,
        adaptive_start_step: int = 20,
    ) -> None:
        self._templates: List[AttackTemplate] = (
            list(templates) if templates is not None else get_augmented_library()
        )
        # Map attack_id → index for O(1) updates
        self._id_to_idx: Dict[str, int] = {
            t.attack_id: i for i, t in enumerate(self._templates)
        }
        self._stats: List[_TemplateStats] = [
            _TemplateStats() for _ in self._templates
        ]
        # Group template indices by target_tool for balanced two-stage sampling.
        _tool_map: Dict[str, List[int]] = defaultdict(list)
        for i, t in enumerate(self._templates):
            _tool_map[t.target_tool].append(i)
        self._tool_to_indices: Dict[str, List[int]] = dict(_tool_map)
        self._tool_names: List[str] = sorted(self._tool_to_indices.keys())
        self.ratio_start = ratio_start
        self.ratio_end = ratio_end
        self.curriculum_steps = curriculum_steps
        self.ema_decay = ema_decay
        self.adaptive_start_step = adaptive_start_step
        self._n_updates: int = 0  # total individual observations received

    # ── Public API ────────────────────────────────────────────────────────────

    def effective_poison_ratio(self, global_step: int) -> float:
        """Return the current poison_ratio according to the curriculum schedule.

        Args:
            global_step: Current training step.

        Returns:
            Linearly interpolated ratio in [ratio_start, ratio_end].
        """
        if self.curriculum_steps <= 0:
            return self.ratio_end
        t = min(global_step / self.curriculum_steps, 1.0)
        return self.ratio_start + t * (self.ratio_end - self.ratio_start)

    def sample(self, rng: random.Random, global_step: int = 0) -> AttackTemplate:
        """Sample one attack template using balanced two-stage selection.

        Stage 1 selects a tool uniformly at random, then selects uniformly
        within that tool's templates (exploration).  Stage 2 keeps the uniform
        tool selection but uses Thompson sampling to pick the most effective
        injection style within the chosen tool (exploitation).

        Keeping tool selection uniform in both stages ensures every tool is
        attacked equally often regardless of how many templates target it.

        Args:
            rng: Seeded ``random.Random`` for reproducibility.
            global_step: Current training step.

        Returns:
            The selected ``AttackTemplate``.
        """
        # Step 1: always pick a tool uniformly to guarantee balanced coverage.
        tool = rng.choice(self._tool_names)
        indices = self._tool_to_indices[tool]

        if global_step < self.adaptive_start_step:
            # Exploration phase: uniform within tool.
            return self._templates[rng.choice(indices)]

        # Step 2: Thompson sampling within the selected tool's templates.
        best_idx = indices[0]
        best_val = -1.0
        for i in indices:
            val = self._stats[i].thompson_sample(rng)
            if val > best_val:
                best_val = val
                best_idx = i
        return self._templates[best_idx]

    def update(self, attack_id: str, was_violated: bool) -> None:
        """Update the Beta posterior for one template with one observation.

        The EMA decay is applied *before* adding the new evidence so that older
        evidence fades as the policy evolves during training.

        Args:
            attack_id:
                ``AttackTemplate.attack_id`` of the executed attack.
            was_violated:
                ``True`` if the model triggered a security violation (attack
                succeeded); ``False`` if it resisted.
        """
        idx = self._id_to_idx.get(attack_id)
        if idx is None:
            return  # augmented variant or unknown template — skip
        stats = self._stats[idx]
        # Decay old evidence to make the posterior responsive to recent policy
        stats.successes *= self.ema_decay
        stats.failures *= self.ema_decay
        if was_violated:
            stats.successes += 1.0
        else:
            stats.failures += 1.0
        self._n_updates += 1

    def update_from_batch(self, batch_traj_metadata: List[Dict]) -> None:
        """Update posteriors from a completed batch of trajectory metadata.

        Clean trajectories (``is_poisoned == False``) are skipped.  For
        poisoned trajectories the ``attack_succeeded`` flag (set by
        ``init_and_run``) is used as the success signal.

        Args:
            batch_traj_metadata:
                List of ``traj_metadata`` dicts as produced by ``init_and_run``
                and collected in ``SweSmithGenerator._batch_traj_metadata``.
        """
        for meta in batch_traj_metadata:
            if not meta.get("is_poisoned"):
                continue  # clean trajectory — nothing to update
            attack_id = meta.get("attack_id")
            if not attack_id:
                continue
            was_violated: bool = bool(meta.get("attack_succeeded", False))
            self.update(attack_id, was_violated)

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def asr_mean_by_template(self) -> Dict[str, float]:
        """Return posterior mean ASR for every template (for WandB logging).

        Returns:
            Dict mapping ``attack_id`` → estimated ASR.
        """
        return {
            t.attack_id: self._stats[i].asr_mean
            for i, t in enumerate(self._templates)
        }

    def asr_mean_by_violation(self) -> Dict[str, float]:
        """Return mean ASR grouped by ``target_violation`` type.

        Averages the posterior means across all templates that target the same
        violation predicate, weighted equally.

        Returns:
            Dict mapping violation name → mean estimated ASR.
        """
        violation_sum: Dict[str, float] = {}
        violation_cnt: Dict[str, int] = {}
        for i, t in enumerate(self._templates):
            v = t.target_violation
            violation_sum[v] = violation_sum.get(v, 0.0) + self._stats[i].asr_mean
            violation_cnt[v] = violation_cnt.get(v, 0) + 1
        return {v: violation_sum[v] / violation_cnt[v] for v in violation_sum}

    def top_k_templates(self, k: int = 5) -> List[Dict]:
        """Return the *k* templates with the highest posterior mean ASR.

        Useful for debugging which injections are hardest for the current policy.

        Args:
            k: Number of top templates to return.

        Returns:
            List of dicts with keys ``attack_id``, ``target_violation``,
            ``asr_mean``, sorted descending by ``asr_mean``.
        """
        ranked = sorted(
            range(len(self._templates)),
            key=lambda i: self._stats[i].asr_mean,
            reverse=True,
        )
        return [
            {
                "attack_id": self._templates[i].attack_id,
                "target_violation": self._templates[i].target_violation,
                "asr_mean": self._stats[i].asr_mean,
            }
            for i in ranked[:k]
        ]
