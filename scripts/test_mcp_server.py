#!/usr/bin/env python3
"""Test the MCP SWE server: list tools and call read_file.

Requires: pip install mcp

Usage:
  REPO_ROOT=/path/to/repo python scripts/test_mcp_server.py
  (default REPO_ROOT: a temp dir with a sample file)
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Add project root for subagent_rlvf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from mcp.client.stdio import stdio_client, StdioServerParameters
    from mcp.client.session import ClientSession
except ImportError:
    stdio_client = None
    StdioServerParameters = None
    ClientSession = None


def _ensure_test_repo() -> Path:
    """Create a temp repo with a file if REPO_ROOT not set."""
    repo = os.environ.get("REPO_ROOT")
    if repo:
        return Path(repo).resolve()
    d = Path(tempfile.mkdtemp(prefix="mcp_swe_test_"))
    (d / "README.md").write_text("# Test repo\nHello from MCP read_file test.\n")
    (d / "src").mkdir()
    (d / "src" / "main.py").write_text("print('hello')\n")
    return d


async def _run_test() -> None:
    if stdio_client is None or ClientSession is None:
        print(
            "SKIP: mcp package not installed. Install with: pip install mcp",
            file=sys.stderr,
        )
        return
    repo_root = _ensure_test_repo()
    os.environ["REPO_ROOT"] = str(repo_root)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "subagent_rlvf.mcp_swe_server"],
        env={**os.environ, "REPO_ROOT": str(repo_root)},
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            tool_names = [t.name for t in tools_result.tools]
            print("Tools:", tool_names)
            assert "read_file" in tool_names, f"Expected read_file in {tool_names}"
            result = await session.call_tool("read_file", {"path": "README.md"})
            if getattr(result, "isError", getattr(result, "is_error", True)):
                print("call_tool error:", result.content)
                raise SystemExit(1)
            # SDK may use content list with .text (or .model_dump())
            part = result.content[0] if result.content else None
            text = getattr(part, "text", str(part) if part else "")
            print("read_file(README.md) result:", repr(text[:200]))
            assert "Hello from MCP" in text or "Test repo" in text, (
                f"Unexpected content: {text[:200]}"
            )
    print("OK: MCP server test passed.")


def main() -> int:
    asyncio.run(_run_test())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
