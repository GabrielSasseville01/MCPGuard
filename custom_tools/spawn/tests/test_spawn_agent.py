"""
Tests for the spawn agent library.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

# Add the lib directory to the path
lib_dir = Path(__file__).parent.parent / "lib"
sys.path.insert(0, str(lib_dir))

import pytest
from spawn_agent import (  # type: ignore[import-not-found]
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
    def test_from_dict(
        self, data: dict[str, Any], expected_checks: dict[str, Any]
    ) -> None:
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
    def test_to_problem_statement(
        self, bundle_kwargs: dict[str, Any], expected_sections: list[str]
    ) -> None:
        """Test converting bundle to problem statement with various inputs."""
        bundle = ContextBundle(**bundle_kwargs)
        statement = bundle.to_problem_statement()
        for section in expected_sections:
            assert section in statement


class TestSpawnResult:
    """Tests for SpawnResult class."""

    def test_serialization(self) -> None:
        """Test converting SpawnResult to dict and JSON."""
        result = SpawnResult(
            final_text="Done",
            full_trace=[{"step": 1}],
            artifacts=SpawnArtifacts(suspected_locations=["file.py:10"]),
            metrics=SpawnMetrics(tokens=100, depth=1),
            success=True,
        )

        # Test to_dict without trace (default)
        data = result.to_dict()
        assert data["final_text"] == "Done"
        assert data["success"] is True
        assert data["artifacts"]["suspected_locations"] == ["file.py:10"]
        assert data["metrics"]["tokens"] == 100
        assert "full_trace" not in data  # Should not include trace by default

        # Test to_dict with trace
        data_with_trace = result.to_dict(include_trace=True)
        assert data_with_trace["full_trace"] == [{"step": 1}]

        # Test to_json without trace (default)
        json_str = result.to_json()
        json_data = json.loads(json_str)
        assert json_data["final_text"] == "Done"
        assert json_data["success"] is True
        assert "full_trace" not in json_data  # Should not include trace by default

        # Test to_json with trace
        json_str_with_trace = result.to_json(include_trace=True)
        json_data_with_trace = json.loads(json_str_with_trace)
        assert json_data_with_trace["full_trace"] == [{"step": 1}]


class TestSpawnAgent:
    """Tests for SpawnAgent class."""

    def test_spawn_max_depth_exceeded(self) -> None:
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

    def test_spawn_disabled(self) -> None:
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

    def test_build_problem_statement(self) -> None:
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
    def test_extract_artifacts_from_text(
        self, text: str, check_func: Callable[[SpawnArtifacts], bool]
    ) -> None:
        """Test extracting various artifacts from response text."""
        agent = SpawnAgent()
        artifacts = agent._extract_artifacts_from_text(text)
        assert check_func(artifacts)
