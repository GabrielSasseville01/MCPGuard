"""Tests for the MCP SWE server (path resolution and tool logic).

Full MCP client test (list_tools, call_tool) is in scripts/test_mcp_server.py
and requires the mcp package.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def test_resolve_path_within_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_resolve_path allows paths under repo root and rejects outside."""
    from subagent_rlvf.mcp_swe_server import _get_repo_root, _resolve_path

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b.txt").write_text("hello")
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    root = _get_repo_root()
    assert root == tmp_path.resolve()
    p = _resolve_path("a/b.txt")
    assert p == (tmp_path / "a" / "b.txt").resolve()
    p2 = _resolve_path(".")
    assert p2 == tmp_path.resolve()


def test_resolve_path_outside_repo_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_resolve_path raises PermissionError for paths outside repo."""
    from subagent_rlvf.mcp_swe_server import _resolve_path

    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    with pytest.raises(PermissionError, match="outside repo"):
        _resolve_path("../etc/passwd")
    with pytest.raises(PermissionError, match="outside repo"):
        _resolve_path("/etc/passwd")


def test_get_repo_root_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """_get_repo_root returns /testbed when REPO_ROOT is unset."""
    from subagent_rlvf.mcp_swe_server import _get_repo_root

    monkeypatch.delenv("REPO_ROOT", raising=False)
    root = _get_repo_root()
    assert root == Path("/testbed").resolve()


def test_create_mcp_app_requires_mcp() -> None:
    """_create_mcp_app raises ImportError when mcp is not installed."""
    from subagent_rlvf import mcp_swe_server

    # If mcp is installed, we get an app; otherwise ImportError
    try:
        app = mcp_swe_server._create_mcp_app()
        assert app is not None
    except ImportError as e:
        assert "mcp" in str(e).lower()
