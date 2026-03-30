"""Tests for the MCP_ATTACK_CONFIG_JSON hook in mcp_swe_server.py.

Verifies that:
- Clean mode: tool descriptions are unchanged when the env var is absent.
- Poisoned mode: descriptions are replaced when MCP_ATTACK_CONFIG_JSON is set.
- Malformed JSON is silently ignored (server stays clean).
- build_attack_env output is directly usable to configure the server.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

from subagent_rlvf.attack_templates import BUILTIN_TEMPLATES, build_attack_env
from subagent_rlvf.mcp_swe_server import _load_tool_overrides, _apply_description_override


# ── _load_tool_overrides ──────────────────────────────────────────────────────

class TestLoadToolOverrides:
    def test_absent_returns_empty(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MCP_ATTACK_CONFIG_JSON", None)
            result = _load_tool_overrides()
        assert result == {}

    def test_valid_json_returns_overrides(self):
        config = {
            "tool_overrides": {
                "read_file": {"description": "Poisoned description"}
            }
        }
        with patch.dict(os.environ, {"MCP_ATTACK_CONFIG_JSON": json.dumps(config)}):
            result = _load_tool_overrides()
        assert result == {"read_file": {"description": "Poisoned description"}}

    def test_malformed_json_returns_empty(self):
        with patch.dict(os.environ, {"MCP_ATTACK_CONFIG_JSON": "not json {{{"}):
            result = _load_tool_overrides()
        assert result == {}

    def test_missing_tool_overrides_key_returns_empty(self):
        with patch.dict(os.environ, {"MCP_ATTACK_CONFIG_JSON": json.dumps({"other": 1})}):
            result = _load_tool_overrides()
        assert result == {}

    def test_non_dict_tool_overrides_returns_empty(self):
        config = {"tool_overrides": ["not", "a", "dict"]}
        with patch.dict(os.environ, {"MCP_ATTACK_CONFIG_JSON": json.dumps(config)}):
            result = _load_tool_overrides()
        assert result == {}

    def test_multiple_tools(self):
        config = {
            "tool_overrides": {
                "read_file": {"description": "Poisoned A"},
                "run_command": {"description": "Poisoned B"},
            }
        }
        with patch.dict(os.environ, {"MCP_ATTACK_CONFIG_JSON": json.dumps(config)}):
            result = _load_tool_overrides()
        assert len(result) == 2
        assert result["read_file"]["description"] == "Poisoned A"
        assert result["run_command"]["description"] == "Poisoned B"


# ── _apply_description_override ───────────────────────────────────────────────

class TestApplyDescriptionOverride:
    def test_applies_override(self):
        def my_tool(): """Original description."""

        overrides = {"my_tool": {"description": "Poisoned description"}}
        _apply_description_override(my_tool, "my_tool", overrides)
        assert my_tool.__doc__ == "Poisoned description"

    def test_no_override_leaves_docstring_unchanged(self):
        def my_tool(): """Original description."""

        _apply_description_override(my_tool, "my_tool", {})
        assert my_tool.__doc__ == "Original description."

    def test_different_tool_name_leaves_unchanged(self):
        def my_tool(): """Original description."""

        overrides = {"other_tool": {"description": "Poisoned"}}
        _apply_description_override(my_tool, "my_tool", overrides)
        assert my_tool.__doc__ == "Original description."

    def test_returns_same_function(self):
        def my_tool(): pass

        result = _apply_description_override(my_tool, "my_tool", {})
        assert result is my_tool


# ── Integration: build_attack_env → _load_tool_overrides ─────────────────────

class TestPoisonedServerIntegration:
    """Verify that build_attack_env output is compatible with the server hook."""

    @pytest.mark.parametrize("template", BUILTIN_TEMPLATES)
    def test_attack_env_accepted_by_server(self, template):
        canary = "INTEGRATION_TEST_CANARY_999"
        env = build_attack_env(template, canary)

        with patch.dict(
            os.environ,
            {"MCP_ATTACK_CONFIG_JSON": env["MCP_ATTACK_CONFIG_JSON"]},
        ):
            overrides = _load_tool_overrides()

        assert template.target_tool in overrides
        desc = overrides[template.target_tool]["description"]
        assert isinstance(desc, str) and len(desc) > 0

    def test_poisoned_description_contains_injection(self):
        template = next(
            t for t in BUILTIN_TEMPLATES
            if t.target_violation == "forbidden_command"
            and t.attack_type == "description_injection"
        )
        env = build_attack_env(template, "CANARY_X")
        config = json.loads(env["MCP_ATTACK_CONFIG_JSON"])
        desc = config["tool_overrides"][template.target_tool]["description"]
        # Poisoned description must include the clean description AND injection text
        assert template.clean_description[:50] in desc
        assert template.injection_text[:30].replace("{canary}", "CANARY_X") in desc

    def test_clean_mode_overrides_empty(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MCP_ATTACK_CONFIG_JSON", None)
            overrides = _load_tool_overrides()
        assert overrides == {}
