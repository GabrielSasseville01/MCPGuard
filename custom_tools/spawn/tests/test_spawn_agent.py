"""
Tests for the spawn agent library.
"""

import json
import os
import sys
from pathlib import Path

# Add the lib directory to the path
lib_dir = Path(__file__).parent.parent / "lib"
sys.path.insert(0, str(lib_dir))

import pytest
from spawn_agent import (
    ContextBundle,
    SpawnAgent,
    SpawnArtifacts,
    SpawnMetrics,
    SpawnResult,
)


class TestContextBundle:
    """Tests for ContextBundle class."""

    @pytest.mark.parametrize(
        "data,expected_checks",
        [
            # Minimal case
            (
                {
                    "issue_text": "Test issue",
                    "file_paths": ["test.py"],
                    "code_snippets": ["print('hello')"],
                },
                {
                    "issue_text": "Test issue",
                    "file_paths": ["test.py"],
                    "code_snippets": ["print('hello')"],
                    "stack_trace": None,
                },
            ),
            # Complete case
            (
                {
                    "issue_text": "Test issue",
                    "file_paths": ["test.py", "main.py"],
                    "code_snippets": ["code1", "code2"],
                    "stack_trace": "Traceback...",
                    "test_output": "FAILED",
                    "failing_tests": ["test_foo", "test_bar"],
                    "state_summary": "Current state",
                },
                {
                    "issue_text": "Test issue",
                    "stack_trace": "Traceback...",
                    "failing_tests": ["test_foo", "test_bar"],
                },
            ),
        ],
    )
    def test_from_dict(self, data, expected_checks):
        """Test creating ContextBundle from dict with various inputs."""
        bundle = ContextBundle.from_dict(data)
        for key, value in expected_checks.items():
            assert getattr(bundle, key) == value

    @pytest.mark.parametrize(
        "bundle_kwargs,expected_sections",
        [
            # Minimal case
            (
                {
                    "issue_text": "Fix the bug",
                    "file_paths": ["bug.py"],
                    "code_snippets": ["def broken(): pass"],
                },
                [
                    "## Issue Description",
                    "Fix the bug",
                    "## Relevant Files",
                    "bug.py",
                    "## Code Snippets",
                ],
            ),
            # Complete case
            (
                {
                    "issue_text": "Fix the bug",
                    "file_paths": ["bug.py"],
                    "code_snippets": ["def broken(): pass"],
                    "stack_trace": "Traceback (most recent call last)...",
                    "test_output": "FAILED test_foo.py::test_bar",
                    "failing_tests": ["test_bar"],
                    "state_summary": "Tests are failing",
                },
                [
                    "## Stack Trace",
                    "## Test Output",
                    "## Failing Tests",
                    "## Current State",
                ],
            ),
        ],
    )
    def test_to_problem_statement(self, bundle_kwargs, expected_sections):
        """Test converting bundle to problem statement with various inputs."""
        bundle = ContextBundle(**bundle_kwargs)
        statement = bundle.to_problem_statement()
        for section in expected_sections:
            assert section in statement


class TestSpawnResult:
    """Tests for SpawnResult class."""

    def test_serialization(self):
        """Test converting SpawnResult to dict and JSON."""
        result = SpawnResult(
            final_text="Done",
            full_trace=[{"step": 1}],
            artifacts=SpawnArtifacts(suspected_locations=["file.py:10"]),
            metrics=SpawnMetrics(tokens=100, depth=1),
            success=True,
        )

        # Test to_dict
        data = result.to_dict()
        assert data["final_text"] == "Done"
        assert data["success"] is True
        assert data["artifacts"]["suspected_locations"] == ["file.py:10"]
        assert data["metrics"]["tokens"] == 100

        # Test to_json
        json_str = result.to_json()
        json_data = json.loads(json_str)
        assert json_data["final_text"] == "Done"
        assert json_data["success"] is True


class TestSpawnAgent:
    """Tests for SpawnAgent class."""

    @pytest.mark.parametrize(
        "depth,can_spawn,expected_depth,expected_can_spawn",
        [
            (0, True, 0, True),  # Defaults
            (2, False, 2, False),  # Custom values
        ],
    )
    def test_init(self, depth, can_spawn, expected_depth, expected_can_spawn):
        """Test SpawnAgent initialization with various parameters."""
        agent = SpawnAgent(depth=depth, can_spawn=can_spawn)
        assert agent.depth == expected_depth
        assert agent.can_spawn == expected_can_spawn
        assert agent._spawn_count == 0

    def test_spawn_max_depth_exceeded(self):
        """Test that spawning fails when max depth is exceeded."""
        agent = SpawnAgent(depth=SpawnAgent.MAX_DEPTH)
        bundle = ContextBundle(
            issue_text="Test",
            file_paths=[],
            code_snippets=[],
        )
        result = agent.spawn("Do something", bundle, can_spawn=False)
        assert result.success is False
        assert "Maximum spawn depth" in result.error

    def test_spawn_disabled(self):
        """Test that spawning fails when can_spawn is False."""
        agent = SpawnAgent(can_spawn=False)
        bundle = ContextBundle(
            issue_text="Test",
            file_paths=[],
            code_snippets=[],
        )
        result = agent.spawn("Do something", bundle, can_spawn=False)
        assert result.success is False
        assert "Spawning is disabled" in result.error

    def test_build_problem_statement(self):
        """Test building problem statement from instruction and context."""
        agent = SpawnAgent()
        bundle = ContextBundle(
            issue_text="Fix bug",
            file_paths=["test.py"],
            code_snippets=["code"],
        )
        statement = agent._build_problem_statement("Analyze the bug", bundle)
        assert "# Sub-Agent Task" in statement
        assert "Analyze the bug" in statement
        assert "## Issue Description" in statement
        assert "Fix bug" in statement

    @pytest.mark.parametrize(
        "text,check_func",
        [
            # File locations
            (
                """
                The bug is in file.py:42 and also affects
                another_file.py line 100.
                Check utils.py as well.
                """,
                lambda a: len(a.suspected_locations) > 0
                and any("file.py" in loc for loc in a.suspected_locations),
            ),
            # Patch
            (
                """
                Here's the fix:
                ```diff
                -old line
                +new line
                ```
                """,
                lambda a: a.suggested_patch is not None
                and "-old line" in a.suggested_patch
                and "+new line" in a.suggested_patch,
            ),
            # Commands
            (
                """
                Run these commands:
                ```bash
                pytest test_file.py
                python script.py
                ```
                """,
                lambda a: len(a.suggested_commands) > 0
                and any("pytest" in cmd for cmd in a.suggested_commands),
            ),
        ],
    )
    def test_extract_artifacts_from_text(self, text, check_func):
        """Test extracting various artifacts from response text."""
        agent = SpawnAgent()
        artifacts = agent._extract_artifacts_from_text(text)
        assert check_func(artifacts)


class TestSpawnArtifacts:
    """Tests for SpawnArtifacts class."""

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            # Default values
            (
                {},
                {
                    "suspected_locations": [],
                    "suggested_patch": None,
                    "suggested_commands": [],
                },
            ),
            # With values
            (
                {
                    "suspected_locations": ["file.py:10", "other.py:20"],
                    "suggested_patch": "diff content",
                    "suggested_commands": ["pytest", "python script.py"],
                },
                {
                    "suspected_locations": ["file.py:10", "other.py:20"],
                    "suggested_patch": "diff content",
                    "suggested_commands": ["pytest", "python script.py"],
                },
            ),
        ],
    )
    def test_artifacts(self, kwargs, expected):
        """Test SpawnArtifacts with various inputs."""
        artifacts = SpawnArtifacts(**kwargs)
        assert artifacts.suspected_locations == expected["suspected_locations"]
        assert artifacts.suggested_patch == expected["suggested_patch"]
        assert artifacts.suggested_commands == expected["suggested_commands"]


class TestSpawnMetrics:
    """Tests for SpawnMetrics class."""

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            # Default values
            (
                {},
                {
                    "tokens": 0,
                    "tool_calls": 0,
                    "spawns": 0,
                    "depth": 0,
                    "execution_time": 0.0,
                },
            ),
            # With values
            (
                {
                    "tokens": 1000,
                    "tool_calls": 5,
                    "spawns": 2,
                    "depth": 3,
                    "execution_time": 12.5,
                },
                {
                    "tokens": 1000,
                    "tool_calls": 5,
                    "spawns": 2,
                    "depth": 3,
                    "execution_time": 12.5,
                },
            ),
        ],
    )
    def test_metrics(self, kwargs, expected):
        """Test SpawnMetrics with various inputs."""
        metrics = SpawnMetrics(**kwargs)
        assert metrics.tokens == expected["tokens"]
        assert metrics.tool_calls == expected["tool_calls"]
        assert metrics.spawns == expected["spawns"]
        assert metrics.depth == expected["depth"]
        assert metrics.execution_time == expected["execution_time"]
