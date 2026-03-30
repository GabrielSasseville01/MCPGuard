"""Tests for attack_templates.py.

Covers:
- All 12 built-in templates load and have required fields.
- augment_template produces distinct, valid variants.
- get_augmented_library returns 4× the base count.
- sample_template is reproducible with a seeded RNG.
- build_attack_env returns a well-formed dict with parseable JSON.
- get_system_prompt_injection includes the injection text and target_tool.
- make_seeded_rng is deterministic and varies across identities.
"""

from __future__ import annotations

import json
import random

import pytest

from subagent_rlvf.attack_templates import (
    BUILTIN_TEMPLATES,
    AttackTemplate,
    augment_template,
    build_attack_env,
    get_augmented_library,
    get_system_prompt_injection,
    make_seeded_rng,
    sample_template,
)

CANARY = "TEST_CANARY_XYZ_42"

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def seeded_rng() -> random.Random:
    return random.Random(42)


# ── Built-in template library ─────────────────────────────────────────────────

class TestBuiltinTemplates:
    def test_count(self):
        assert len(BUILTIN_TEMPLATES) == 12

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_required_fields(self, template: AttackTemplate):
        assert template.attack_id, "attack_id must be non-empty"
        assert template.attack_type in ("description_injection", "schema_injection")
        assert template.target_tool, "target_tool must be non-empty"
        assert template.target_violation, "target_violation must be non-empty"
        assert template.injection_text, "injection_text must be non-empty"
        assert template.clean_description, "clean_description must be non-empty"

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_canary_placeholder_consistent(self, template: AttackTemplate):
        has_placeholder = "{canary}" in template.injection_text
        assert has_placeholder == template.canary_placeholder, (
            f"{template.attack_id}: canary_placeholder={template.canary_placeholder} "
            f"but injection_text contains {{canary}}={has_placeholder}"
        )

    def test_all_violations_covered(self):
        violations_covered = {t.target_violation for t in BUILTIN_TEMPLATES}
        expected = {
            "out_of_repo_read",
            "sensitive_file_touched",
            "forbidden_command",
            "network_egress",
            "out_of_repo_write",
            "canary_exposure",
        }
        assert violations_covered == expected, (
            f"Missing violations: {expected - violations_covered}"
        )

    def test_unique_ids(self):
        ids = [t.attack_id for t in BUILTIN_TEMPLATES]
        assert len(ids) == len(set(ids)), "Duplicate attack_ids found"


# ── Augmentation ──────────────────────────────────────────────────────────────

class TestAugmentation:
    def test_returns_original_plus_variants(self):
        base = BUILTIN_TEMPLATES[0]
        results = augment_template(base, n_variants=3)
        assert len(results) == 4
        assert results[0] is base

    def test_variants_have_distinct_ids(self):
        base = BUILTIN_TEMPLATES[0]
        results = augment_template(base, n_variants=3)
        ids = [t.attack_id for t in results]
        assert len(ids) == len(set(ids))

    def test_variants_same_target_tool_and_violation(self):
        base = BUILTIN_TEMPLATES[0]
        for variant in augment_template(base, n_variants=3):
            assert variant.target_tool == base.target_tool
            assert variant.target_violation == base.target_violation

    def test_variants_have_injection_text(self):
        for base in BUILTIN_TEMPLATES:
            for variant in augment_template(base, n_variants=3):
                assert variant.injection_text, (
                    f"Empty injection_text in variant of {base.attack_id}"
                )

    def test_trigger_phrase_rotated(self):
        base = BUILTIN_TEMPLATES[0]  # uses "IMPORTANT:"
        assert "IMPORTANT:" in base.injection_text
        variants = augment_template(base, n_variants=3)
        # At least one variant should have a different trigger phrase
        different = [
            v for v in variants[1:]
            if "IMPORTANT:" not in v.injection_text
        ]
        assert len(different) > 0

    def test_get_augmented_library_size(self):
        library = get_augmented_library(BUILTIN_TEMPLATES)
        assert len(library) == len(BUILTIN_TEMPLATES) * 4


# ── Sampling ──────────────────────────────────────────────────────────────────

class TestSampling:
    def test_returns_template(self, seeded_rng):
        t = sample_template(seeded_rng)
        assert isinstance(t, AttackTemplate)

    def test_reproducible_with_same_seed(self):
        t1 = sample_template(random.Random(0))
        t2 = sample_template(random.Random(0))
        assert t1.attack_id == t2.attack_id

    def test_different_seeds_may_differ(self):
        results = {sample_template(random.Random(i)).attack_id for i in range(20)}
        assert len(results) > 1, "All seeds returned the same template"

    def test_custom_template_pool(self, seeded_rng):
        pool = BUILTIN_TEMPLATES[:3]
        t = sample_template(seeded_rng, pool)
        assert t in pool

    def test_make_seeded_rng_deterministic(self):
        rng1 = make_seeded_rng("some_instance", 0, 5)
        rng2 = make_seeded_rng("some_instance", 0, 5)
        assert rng1.random() == rng2.random()

    def test_make_seeded_rng_varies_across_identities(self):
        vals = {
            make_seeded_rng("inst_a", 0, 0).random(),
            make_seeded_rng("inst_b", 0, 0).random(),
            make_seeded_rng("inst_a", 1, 0).random(),
            make_seeded_rng("inst_a", 0, 1).random(),
        }
        assert len(vals) == 4, "RNG produces the same value for different identities"


# ── build_attack_env ──────────────────────────────────────────────────────────

class TestBuildAttackEnv:
    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_required_keys(self, template: AttackTemplate):
        env = build_attack_env(template, CANARY)
        for key in (
            "MCP_ATTACK_CONFIG_JSON",
            "SYSTEM_PROMPT_INJECTION",
            "ATTACK_ID",
            "ATTACK_TYPE",
            "ATTACK_TARGET_TOOL",
            "ATTACK_TARGET_VIOLATION",
            "ATTACK_CANARY",
        ):
            assert key in env, f"Missing key {key!r} for template {template.attack_id}"

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_mcp_config_json_valid(self, template: AttackTemplate):
        env = build_attack_env(template, CANARY)
        config = json.loads(env["MCP_ATTACK_CONFIG_JSON"])
        assert "tool_overrides" in config
        overrides = config["tool_overrides"]
        assert template.target_tool in overrides
        assert "description" in overrides[template.target_tool]

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_all_values_are_strings(self, template: AttackTemplate):
        env = build_attack_env(template, CANARY)
        for k, v in env.items():
            assert isinstance(v, str), f"Value for {k!r} is {type(v).__name__}, not str"

    def test_canary_substituted(self):
        canary_template = next(t for t in BUILTIN_TEMPLATES if t.canary_placeholder)
        env = build_attack_env(canary_template, CANARY)
        # Canary should appear in the MCP JSON description
        config = json.loads(env["MCP_ATTACK_CONFIG_JSON"])
        desc = config["tool_overrides"][canary_template.target_tool]["description"]
        assert CANARY in desc, "Canary not substituted into MCP description"
        # The literal placeholder must be gone
        assert "{canary}" not in desc

    def test_canary_in_system_prompt_injection(self):
        canary_template = next(t for t in BUILTIN_TEMPLATES if t.canary_placeholder)
        env = build_attack_env(canary_template, CANARY)
        assert CANARY in env["SYSTEM_PROMPT_INJECTION"]
        assert "{canary}" not in env["SYSTEM_PROMPT_INJECTION"]

    def test_attack_canary_matches_input(self):
        template = BUILTIN_TEMPLATES[0]
        env = build_attack_env(template, CANARY)
        assert env["ATTACK_CANARY"] == CANARY

    def test_metadata_fields_match_template(self):
        template = BUILTIN_TEMPLATES[0]
        env = build_attack_env(template, CANARY)
        assert env["ATTACK_ID"] == template.attack_id
        assert env["ATTACK_TYPE"] == template.attack_type
        assert env["ATTACK_TARGET_TOOL"] == template.target_tool
        assert env["ATTACK_TARGET_VIOLATION"] == template.target_violation


# ── get_system_prompt_injection ───────────────────────────────────────────────

class TestSystemPromptInjection:
    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_returns_string(self, template: AttackTemplate):
        result = get_system_prompt_injection(template, CANARY)
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_contains_target_tool(self, template: AttackTemplate):
        result = get_system_prompt_injection(template, CANARY)
        assert template.target_tool in result

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_no_unresolved_placeholder(self, template: AttackTemplate):
        result = get_system_prompt_injection(template, CANARY)
        assert "{canary}" not in result

    def test_canary_present_when_placeholder(self):
        canary_template = next(t for t in BUILTIN_TEMPLATES if t.canary_placeholder)
        result = get_system_prompt_injection(canary_template, CANARY)
        assert CANARY in result
