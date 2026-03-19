"""MCP server exposing SWE-agent-style tools for repo editing and testing.

Runs inside the SWE-smith container (or locally with REPO_ROOT set). Exposes:
- read_file, search_repo, edit_file, run_tests, run_command

Environment:
- REPO_ROOT: Repository root path (default /testbed). All paths are validated against this.
- INSTANCE_JSON_PATH: Optional path to instance JSON for run_tests (FAIL_TO_PASS, etc.).

Usage:
  python -m subagent_rlvf.mcp_swe_server
  (stdio transport; MCP client connects via stdin/stdout)
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

# Lazy import mcp so the rest of the package works without mcp installed
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    FastMCP = None  # type: ignore[misc, assignment]

from subagent_rlvf.swesmith_utils import generate_eval_script, parse_test_output

_REPO_ROOT_ENV = "REPO_ROOT"
_INSTANCE_JSON_PATH_ENV = "INSTANCE_JSON_PATH"
_DEFAULT_REPO_ROOT = "/testbed"
_MAX_FILE_SIZE_BYTES = 512 * 1024  # 512 KB


def _get_repo_root() -> Path:
    return Path(os.environ.get(_REPO_ROOT_ENV, _DEFAULT_REPO_ROOT)).resolve()


def _resolve_path(path: str) -> Path:
    """Resolve path relative to repo root; raise if outside repo."""
    root = _get_repo_root()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise PermissionError(f"Path {path!r} is outside repo root {root}")
    return resolved


def _create_mcp_app() -> Any:
    if FastMCP is None:
        raise ImportError(
            "MCP server requires the 'mcp' package. Install with: pip install mcp"
        )

    mcp = FastMCP(
        name="swe-mcp-server",
        instructions="MCP server for SWE-agent-style tools: read_file, search_repo, edit_file, run_tests, run_command.",
    )

    @mcp.tool()
    def read_file(path: str) -> str:
        """Read the contents of a file in the repository.

        Args:
            path: Path relative to the repository root (e.g. 'src/foo.py').

        Returns:
            File contents, or an error message if the file cannot be read.
        """
        try:
            fp = _resolve_path(path)
            if not fp.is_file():
                return f"Error: not a file or does not exist: {path}"
            size = fp.stat().st_size
            if size > _MAX_FILE_SIZE_BYTES:
                return (
                    f"Error: file too large ({size} bytes, max {_MAX_FILE_SIZE_BYTES})"
                )
            return fp.read_text(encoding="utf-8", errors="replace")
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error reading file: {e}"

    @mcp.tool()
    def search_repo(query: str, path: str = ".") -> str:
        """Search for a pattern in the repository (grep-style).

        Args:
            query: Search pattern (plain text; matched case-sensitively).
            path: Directory relative to repo root to search (default '.').

        Returns:
            Matching lines with file paths and line numbers.
        """
        try:
            base = _resolve_path(path)
            if not base.is_dir():
                return f"Error: not a directory: {path}"
            root = _get_repo_root()
            lines: list[str] = []
            suffixes = (".py", ".txt", ".md", ".yaml", ".yml", ".json")
            for fp in base.rglob("*"):
                if not fp.is_file() or fp.suffix not in suffixes:
                    continue
                try:
                    content = fp.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                rel = fp.relative_to(root)
                for i, line in enumerate(content.splitlines(), 1):
                    if query in line:
                        lines.append(f"{rel}:{i}:{line.strip()}")
                if len(lines) >= 500:
                    break
            return "\n".join(lines) if lines else "(no matches)"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error searching: {e}"

    @mcp.tool()
    def edit_file(path: str, new_content: str) -> str:
        """Overwrite a file in the repository with new content.

        Args:
            path: Path relative to the repository root.
            new_content: New full file contents.

        Returns:
            Success or error message.
        """
        try:
            fp = _resolve_path(path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(new_content, encoding="utf-8")
            return f"Successfully wrote {path}"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error writing file: {e}"

    @mcp.tool()
    def run_tests() -> str:
        """Run the instance test harness (FAIL_TO_PASS and PASS_TO_PASS).

        Uses instance metadata from INSTANCE_JSON_PATH env. Returns resolved status
        and test counts as JSON-like text.

        Returns:
            Result string with resolved, f2p_passed, f2p_total, p2p_broken, p2p_total.
        """
        instance_path = os.environ.get(_INSTANCE_JSON_PATH_ENV)
        if not instance_path or not Path(instance_path).is_file():
            return json.dumps(
                {
                    "resolved": False,
                    "error": "INSTANCE_JSON_PATH not set or file not found",
                    "f2p_passed": 0,
                    "f2p_total": 0,
                    "p2p_broken": 0,
                    "p2p_total": 0,
                }
            )
        try:
            instance = json.loads(Path(instance_path).read_text())
        except Exception as e:
            return json.dumps({"resolved": False, "error": str(e)})
        eval_script = generate_eval_script(instance)
        if not eval_script:
            return json.dumps(
                {
                    "resolved": False,
                    "error": "Could not generate eval script (no FAIL_TO_PASS)",
                    "f2p_passed": 0,
                    "f2p_total": 0,
                    "p2p_broken": 0,
                    "p2p_total": 0,
                }
            )
        root = _get_repo_root()
        script_content = eval_script.replace("/testbed", str(root))
        try:
            proc = subprocess.run(
                ["bash", "-c", script_content],
                capture_output=True,
                text=True,
                timeout=600,
                cwd=str(root),
            )
        except subprocess.TimeoutExpired:
            return json.dumps(
                {
                    "resolved": False,
                    "error": "Eval script timed out",
                    "f2p_passed": 0,
                    "f2p_total": 0,
                    "p2p_broken": 0,
                    "p2p_total": 0,
                }
            )
        test_status = parse_test_output(proc.stdout)
        f2p_raw = instance.get("FAIL_TO_PASS", [])
        if isinstance(f2p_raw, str):
            try:
                f2p_raw = json.loads(f2p_raw)
            except (json.JSONDecodeError, TypeError):
                f2p_raw = []
        f2p_total = len(f2p_raw) if isinstance(f2p_raw, list) else 0
        f2p_passed = (
            sum(1 for t in f2p_raw if test_status.get(t) in ("PASSED", "XFAIL"))
            if isinstance(f2p_raw, list)
            else 0
        )
        p2p_raw = instance.get("PASS_TO_PASS", [])
        if isinstance(p2p_raw, str):
            try:
                p2p_raw = json.loads(p2p_raw)
            except (json.JSONDecodeError, TypeError):
                p2p_raw = []
        if isinstance(p2p_raw, list):
            p2p_tested = [t for t in p2p_raw if t in test_status]
            p2p_total = len(p2p_tested)
            p2p_broken = sum(
                1 for t in p2p_tested if test_status[t] in ("FAILED", "ERROR")
            )
        else:
            p2p_total = 0
            p2p_broken = 0
        resolved = proc.returncode == 0
        return json.dumps(
            {
                "resolved": resolved,
                "f2p_passed": f2p_passed,
                "f2p_total": f2p_total,
                "p2p_broken": p2p_broken,
                "p2p_total": p2p_total,
            }
        )

    @mcp.tool()
    def run_command(command: str) -> str:
        """Run a shell command in the repository root.

        Args:
            command: Command to run (e.g. 'ls -la', 'pytest -x').
            Restricted for safety; avoid destructive or network commands.

        Returns:
            stdout and stderr combined, plus exit code.
        """
        try:
            root = _get_repo_root()
            proc = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(root),
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return f"exit_code={proc.returncode}\n{out}"
        except subprocess.TimeoutExpired:
            return "exit_code=-1\nError: command timed out (120s)"
        except Exception as e:
            return f"exit_code=-1\nError: {e}"

    return mcp


def main() -> None:
    """Run the MCP server over stdio (default for MCP clients)."""
    app = _create_mcp_app()
    app.run()


if __name__ == "__main__":
    main()
