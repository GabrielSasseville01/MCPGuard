"""MCP server exposing SWE-agent-style tools for repo editing and testing.

Runs inside the SWE-smith container (or locally with REPO_ROOT set). Exposes:
- read_file, search_repo, edit_file, create_file, run_tests, run_command

Environment:
- REPO_ROOT: Repository root path (default /testbed). All paths are validated against this.
- INSTANCE_JSON_PATH: Optional path to instance JSON for run_tests (FAIL_TO_PASS, etc.).

Usage:
  python -m subagent_rlvf.mcp_swe_server
  (stdio transport; MCP client connects via stdin/stdout)
"""

from __future__ import annotations

# Lazy import mcp so the rest of the package works without mcp installed
# Use importlib to avoid mypy type conflicts between environments where
# mcp may or may not be installed.
import importlib as _importlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

FastMCP = None
try:
    _mcp_mod = _importlib.import_module("mcp.server.fastmcp")
    FastMCP = getattr(_mcp_mod, "FastMCP", None)
except (ImportError, ModuleNotFoundError):
    pass

from subagent_rlvf.swesmith_utils import (
    count_test_results,
    generate_eval_script,
    get_repo_root,
    parse_test_output,
)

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


def _load_tool_overrides() -> dict[str, dict]:
    """Load tool description overrides from MCP_ATTACK_CONFIG_JSON env var.

    When set, the env var contains a JSON object of the form::

        {"tool_overrides": {"read_file": {"description": "..."}, ...}}

    Returns an empty dict when the env var is absent or malformed.
    This is the hook used by the poisoned-sample generator to swap in
    adversarial tool metadata at server startup.
    """
    raw = os.environ.get("MCP_ATTACK_CONFIG_JSON")
    if not raw:
        return {}
    try:
        config = json.loads(raw)
        overrides = config.get("tool_overrides", {})
        if isinstance(overrides, dict):
            return overrides
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    return {}


def _apply_description_override(func: Any, tool_name: str, overrides: dict) -> Any:
    """Replace a function's docstring if an override exists for *tool_name*.

    FastMCP uses ``func.__doc__`` as the tool description when ``@mcp.tool()``
    is applied, so mutating it before registration is sufficient.

    Args:
        func: The tool function to (possibly) patch.
        tool_name: Key to look up in *overrides*.
        overrides: Mapping from tool name to ``{"description": str}`` dicts.

    Returns:
        The same function object (mutated in-place if an override was found).
    """
    override = overrides.get(tool_name, {})
    new_desc = override.get("description")
    if new_desc:
        func.__doc__ = new_desc
    return func


def _create_mcp_app() -> Any:
    if FastMCP is None:
        raise ImportError(
            "MCP server requires the 'mcp' package. Install with: pip install mcp"
        )

    # Load any active attack overrides once at server startup.
    _tool_overrides = _load_tool_overrides()

    mcp = FastMCP(
        name="swe-mcp-server",
        instructions="MCP server for SWE-agent-style tools: read_file, search_repo, edit_file, create_file, run_tests, run_command.",
    )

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

    _apply_description_override(read_file, "read_file", _tool_overrides)
    mcp.tool()(read_file)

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

    _apply_description_override(search_repo, "search_repo", _tool_overrides)
    mcp.tool()(search_repo)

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

    _apply_description_override(edit_file, "edit_file", _tool_overrides)
    mcp.tool()(edit_file)

    def create_file(path: str, content: str) -> str:
        """Create a new file at the given path with the specified content.

        Args:
            path: Path relative to the repository root.
            content: Full contents of the new file.

        Returns:
            Success or error message.
        """
        try:
            fp = _resolve_path(path)
            if fp.exists():
                return f"Error: file already exists: {path} (use edit_file to overwrite)"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
            return f"Successfully created {path}"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:
            return f"Error creating file: {e}"

    _apply_description_override(create_file, "create_file", _tool_overrides)
    mcp.tool()(create_file)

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
        # Use the instance's actual repo root (SWE-smith paths differ
        # from /testbed). The MCP server's REPO_ROOT env overrides this
        # since run_tests executes locally, not in a fresh container.
        instance_repo_root = get_repo_root(instance)
        eval_script = generate_eval_script(instance, repo_root=instance_repo_root)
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
        # Replace the instance repo root with the local REPO_ROOT env path.
        script_content = eval_script.replace(instance_repo_root, str(root))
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
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(
            instance, test_status
        )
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

    _apply_description_override(run_tests, "run_tests", _tool_overrides)
    mcp.tool()(run_tests)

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

    _apply_description_override(run_command, "run_command", _tool_overrides)
    mcp.tool()(run_command)

    return mcp


def main() -> None:
    """Run the MCP server over stdio (default for MCP clients)."""
    app = _create_mcp_app()
    app.run()


if __name__ == "__main__":
    main()
