"""
Integration tests for the spawn command-line tool.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Path to the spawn executable
SPAWN_BIN = Path(__file__).parent.parent / "bin" / "spawn"


class TestSpawnCommand:
    """Integration tests for the spawn command."""

    def test_spawn_command_no_args(self) -> None:
        """Test spawn command with no arguments."""
        result = subprocess.run(
            [sys.executable, str(SPAWN_BIN)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        output = json.loads(result.stdout)
        assert output["success"] is False
        assert "Usage" in output["error"]

    def test_spawn_command_invalid_json(self) -> None:
        """Test spawn command with invalid JSON context."""
        result = subprocess.run(
            [
                sys.executable,
                str(SPAWN_BIN),
                "Test instruction",
                "invalid json",
                "false",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        output = json.loads(result.stdout)
        assert output["success"] is False
        assert "Invalid context_bundle" in output["error"]

    def test_spawn_command_valid_minimal(self) -> None:
        """Test spawn command with valid minimal input - argument parsing only."""
        context = {
            "issue_text": "Test issue",
            "file_paths": ["test.py"],
            "code_snippets": ["print('test')"],
        }

        # This test only verifies that the command parses arguments correctly
        # and returns proper JSON structure (even if execution fails due to missing model)
        result = subprocess.run(
            [
                sys.executable,
                str(SPAWN_BIN),
                "Analyze this test issue",
                json.dumps(context),
                "false",
            ],
            capture_output=True,
            text=True,
        )

        # Extract JSON from output (skip SWE-agent log lines)
        lines = result.stdout.strip().split("\n")
        json_output = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                # Found start of JSON, join remaining lines
                json_output = "\n".join(lines[i:])
                break

        assert json_output is not None, "No JSON output found"

        # Should get valid JSON output with expected structure
        output = json.loads(json_output)
        assert "success" in output
        assert "final_text" in output
        assert "artifacts" in output
        assert "metrics" in output

        # full_trace should NOT be in the output (to avoid context explosion)
        assert "full_trace" not in output

        # Verify artifact structure
        assert "suspected_locations" in output["artifacts"]
        assert "suggested_patch" in output["artifacts"]
        assert "suggested_commands" in output["artifacts"]

        # Verify metrics structure
        assert "tokens" in output["metrics"]
        assert "tool_calls" in output["metrics"]
        assert "spawns" in output["metrics"]
        assert "depth" in output["metrics"]
        assert "execution_time" in output["metrics"]

    def test_spawn_command_complex_context(self) -> None:
        """Test spawn command with complex context bundle - parsing only."""
        context = {
            "issue_text": "Complex issue with multiple components",
            "file_paths": ["src/main.py", "src/utils.py", "tests/test_main.py"],
            "code_snippets": [
                "def main():\n    pass",
                "def helper():\n    return 42",
            ],
            "stack_trace": "Traceback (most recent call last):\n  File 'main.py', line 10",
            "test_output": "FAILED tests/test_main.py::test_foo - AssertionError",
            "failing_tests": ["test_foo", "test_bar"],
            "state_summary": "Two tests are failing after recent refactoring",
        }

        result = subprocess.run(
            [
                sys.executable,
                str(SPAWN_BIN),
                "Investigate the test failures and suggest fixes",
                json.dumps(context),
                "false",
            ],
            capture_output=True,
            text=True,
        )

        # Extract JSON from output
        lines = result.stdout.strip().split("\n")
        json_output = None
        for i, line in enumerate(lines):
            if line.strip().startswith("{"):
                json_output = "\n".join(lines[i:])
                break

        assert json_output is not None, "No JSON output found"

        # Should get JSON output with all expected fields
        output = json.loads(json_output)
        assert "success" in output
        assert "final_text" in output
        assert "artifacts" in output
        assert "metrics" in output

        # full_trace should NOT be in the output (to avoid context explosion)
        assert "full_trace" not in output

        # Check artifact structure
        assert "suspected_locations" in output["artifacts"]
        assert "suggested_patch" in output["artifacts"]
        assert "suggested_commands" in output["artifacts"]

        # Check metrics structure
        assert "tokens" in output["metrics"]
        assert "tool_calls" in output["metrics"]
        assert "spawns" in output["metrics"]
        assert "depth" in output["metrics"]
        assert "execution_time" in output["metrics"]
