"""
Spawn Agent Library

This module provides the core functionality for spawning sub-agents
that can execute tasks independently and return structured results.

Architecture:
- The spawn tool runs inside a container where SWE-agent is NOT installed
- Instead of running a full SWE-agent instance, we make direct HTTP calls
  to the LLM API (vLLM server) which is accessible from inside the container
- The sub-agent gets the context and instruction, reasons about the problem,
  and returns structured analysis (suspected locations, suggested patches, etc.)
"""

import json
import os
import re
import subprocess
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class ContextBundle:
    """Context information passed to a sub-agent."""

    issue_text: str
    file_paths: list[str]
    code_snippets: list[str]
    stack_trace: Optional[str] = None
    test_output: Optional[str] = None
    failing_tests: Optional[list[str]] = None
    state_summary: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextBundle":
        """Create a ContextBundle from a dictionary."""
        return cls(
            issue_text=data.get("issue_text", ""),
            file_paths=data.get("file_paths", []),
            code_snippets=data.get("code_snippets", []),
            stack_trace=data.get("stack_trace"),
            test_output=data.get("test_output"),
            failing_tests=data.get("failing_tests"),
            state_summary=data.get("state_summary"),
        )

    def to_problem_statement(self) -> str:
        """Convert context bundle to a problem statement string."""
        parts = [f"## Issue Description\n{self.issue_text}"]

        if self.file_paths:
            parts.append(
                f"\n## Relevant Files\n" + "\n".join(f"- {p}" for p in self.file_paths)
            )

        if self.code_snippets:
            parts.append("\n## Code Snippets")
            for i, snippet in enumerate(self.code_snippets, 1):
                parts.append(f"\n### Snippet {i}\n```\n{snippet}\n```")

        if self.stack_trace:
            parts.append(f"\n## Stack Trace\n```\n{self.stack_trace}\n```")

        if self.test_output:
            parts.append(f"\n## Test Output\n```\n{self.test_output}\n```")

        if self.failing_tests:
            parts.append(
                f"\n## Failing Tests\n"
                + "\n".join(f"- {t}" for t in self.failing_tests)
            )

        if self.state_summary:
            parts.append(f"\n## Current State\n{self.state_summary}")

        return "\n".join(parts)


@dataclass
class SpawnMetrics:
    """Execution metrics for a spawn call."""

    tokens: int = 0
    tool_calls: int = 0
    spawns: int = 0
    depth: int = 0
    execution_time: float = 0.0


@dataclass
class SpawnArtifacts:
    """Artifacts produced by a sub-agent."""

    suspected_locations: list[str] = field(default_factory=list)
    suggested_patch: Optional[str] = None
    suggested_commands: list[str] = field(default_factory=list)


@dataclass
class SpawnResult:
    """Result returned from a spawn call."""

    final_text: str
    full_trace: list[dict]
    artifacts: SpawnArtifacts
    metrics: SpawnMetrics
    success: bool = True
    error: Optional[str] = None

    def to_dict(self, include_trace: bool = False) -> dict[str, Any]:
        """Convert result to dictionary for JSON serialization.

        Args:
            include_trace: If True, include the full_trace in the output.
                          If False (default), omit it to avoid context explosion.
        """
        result = {
            "final_text": self.final_text,
            "artifacts": asdict(self.artifacts),
            "metrics": asdict(self.metrics),
            "success": self.success,
            "error": self.error,
        }
        if include_trace:
            result["full_trace"] = self.full_trace
        return result

    def to_json(self, include_trace: bool = False) -> str:
        """Convert result to JSON string.

        Args:
            include_trace: If True, include the full_trace in the output.
                          If False (default), omit it to avoid context explosion.
        """
        return json.dumps(self.to_dict(include_trace=include_trace), indent=2)


class SpawnAgent:
    """
    Manages the spawning and execution of sub-agents.

    This class handles:
    - Creating sub-agent configurations
    - Executing sub-agents with proper isolation
    - Collecting and formatting results
    - Enforcing recursion limits
    """

    # Maximum recursion depth to prevent runaway spawning
    MAX_DEPTH = 5
    # Default timeout for sub-agent execution (in seconds)
    DEFAULT_TIMEOUT = 300

    def __init__(
        self,
        parent_config_path: Optional[Path] = None,
        depth: int = 0,
        can_spawn: bool = True,
    ):
        """
        Initialize the SpawnAgent.

        Args:
            parent_config_path: Path to the parent agent's config file
            depth: Current recursion depth
            can_spawn: Whether this agent can spawn sub-agents
        """
        self.parent_config_path = parent_config_path
        self.depth = depth
        self.can_spawn = can_spawn
        self._spawn_count = 0

    def spawn(
        self,
        instruction: str,
        context_bundle: ContextBundle,
        can_spawn: bool = False,
        timeout: Optional[float] = None,
    ) -> SpawnResult:
        """
        Spawn a sub-agent to handle a delegated task.

        Args:
            instruction: Natural language description of the subtask
            context_bundle: Context information for the sub-agent
            can_spawn: Whether the sub-agent can recursively spawn
            timeout: Execution timeout in seconds

        Returns:
            SpawnResult containing the sub-agent's output and metrics
        """
        start_time = time.time()

        # Check recursion depth
        if self.depth >= self.MAX_DEPTH:
            return SpawnResult(
                final_text="",
                full_trace=[],
                artifacts=SpawnArtifacts(),
                metrics=SpawnMetrics(depth=self.depth),
                success=False,
                error=f"Maximum spawn depth ({self.MAX_DEPTH}) exceeded",
            )

        # Check if spawning is allowed
        if not self.can_spawn:
            return SpawnResult(
                final_text="",
                full_trace=[],
                artifacts=SpawnArtifacts(),
                metrics=SpawnMetrics(depth=self.depth),
                success=False,
                error="Spawning is disabled for this agent (can_spawn=false)",
            )

        self._spawn_count += 1
        timeout = timeout or self.DEFAULT_TIMEOUT

        try:
            result = self._execute_subagent(
                instruction=instruction,
                context_bundle=context_bundle,
                can_spawn=can_spawn,
                timeout=timeout,
            )
            result.metrics.execution_time = time.time() - start_time
            result.metrics.depth = self.depth + 1
            return result

        except Exception as e:
            return SpawnResult(
                final_text="",
                full_trace=[{"error": str(e), "traceback": traceback.format_exc()}],
                artifacts=SpawnArtifacts(),
                metrics=SpawnMetrics(
                    depth=self.depth + 1,
                    execution_time=time.time() - start_time,
                ),
                success=False,
                error=f"Sub-agent execution failed: {str(e)}",
            )

    def _execute_subagent(
        self,
        instruction: str,
        context_bundle: ContextBundle,
        can_spawn: bool,
        timeout: float,
    ) -> SpawnResult:
        """
        Execute a sub-agent with the given instruction and context.

        This implementation uses direct HTTP calls to the LLM API instead of
        trying to run a full SWE-agent instance. This works inside the container
        where SWE-agent is not installed.
        """
        # Build the problem statement for the sub-agent
        problem_text = self._build_problem_statement(instruction, context_bundle)

        # Track execution
        trace: list[dict] = []
        artifacts = SpawnArtifacts()
        metrics = SpawnMetrics(spawns=0)

        try:
            # Get LLM API configuration from environment
            api_base = os.environ.get("SPAWN_API_BASE", "http://localhost:8001/v1")
            model_name = os.environ.get("SPAWN_MODEL_NAME", "openai/Qwen/Qwen3-8B")
            api_key = os.environ.get("SPAWN_API_KEY", "dummy-key")

            # Clean up model name (remove openai/ prefix if present)
            if model_name.startswith("openai/"):
                model_name = model_name[7:]

            # Build the system prompt for the sub-agent
            system_prompt = self._build_subagent_system_prompt(can_spawn)

            # Get tools for the sub-agent
            tools = self._get_subagent_tools()

            # Build messages for the API call
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem_text},
            ]

            # Tool calling loop (max 10 iterations to prevent infinite loops)
            max_iterations = 10
            final_text = ""

            for iteration in range(max_iterations):
                # Make the API call with tools
                response_data = self._call_llm_api(
                    api_base=api_base,
                    model=model_name,
                    messages=messages,
                    api_key=api_key,
                    timeout=timeout,
                    tools=tools,
                )

                # Update metrics from response
                if "usage" in response_data:
                    usage = response_data["usage"]
                    metrics.tokens += usage.get("total_tokens", 0)

                # Extract response
                if "choices" not in response_data or len(response_data["choices"]) == 0:
                    break

                choice = response_data["choices"][0]
                message = choice.get("message", {})

                # Add assistant message to conversation
                messages.append(message)

                # Check if there are tool calls
                tool_calls = message.get("tool_calls", [])

                if not tool_calls:
                    # No more tool calls, extract final response
                    final_text = message.get("content", "")
                    trace.append(
                        {
                            "type": "llm_response",
                            "iteration": iteration,
                            "content": final_text,
                            "model": model_name,
                        }
                    )
                    break

                # Execute tool calls
                for tool_call in tool_calls:
                    tool_name = tool_call["function"]["name"]
                    tool_args_str = tool_call["function"]["arguments"]
                    tool_id = tool_call["id"]

                    # Parse tool arguments
                    try:
                        tool_args = json.loads(tool_args_str)
                    except json.JSONDecodeError:
                        tool_args = {}

                    # Execute the tool
                    tool_result = self._execute_tool(tool_name, tool_args)

                    # Record in trace
                    trace.append(
                        {
                            "type": "tool_call",
                            "iteration": iteration,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "result": tool_result,
                        }
                    )

                    # Add tool result to messages
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_id,
                            "content": tool_result,
                        }
                    )

            # Extract artifacts from final response
            artifacts = self._extract_artifacts_from_text(final_text)

            return SpawnResult(
                final_text=final_text,
                full_trace=trace,
                artifacts=artifacts,
                metrics=metrics,
                success=True,
            )

        except Exception as e:
            trace.append({"error": str(e), "traceback": traceback.format_exc()})
            return SpawnResult(
                final_text="",
                full_trace=trace,
                artifacts=artifacts,
                metrics=metrics,
                success=False,
                error=str(e),
            )

    def _execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        """Execute a tool and return the result as a string."""
        try:
            if tool_name == "bash":
                # Execute bash command
                command = tool_args.get("command", "")
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                output = result.stdout
                if result.stderr:
                    output += f"\nSTDERR:\n{result.stderr}"
                if result.returncode != 0:
                    output += f"\nExit code: {result.returncode}"
                return output or "(no output)"

            elif tool_name == "str_replace_editor":
                # Execute str_replace_editor command
                cmd = tool_args.get("command", "")
                path = tool_args.get("path", "")

                if cmd == "view":
                    # View file or directory
                    view_range = tool_args.get("view_range")
                    if os.path.isfile(path):
                        with open(path, "r") as f:
                            lines = f.readlines()
                        if view_range and len(view_range) == 2:
                            start, end = view_range
                            start = max(1, start) - 1  # Convert to 0-indexed
                            end = min(len(lines), end) if end != -1 else len(lines)
                            lines = lines[start:end]
                        numbered = "".join(
                            f"{i+1:6d}  {line}" for i, line in enumerate(lines)
                        )
                        return numbered
                    elif os.path.isdir(path):
                        # List directory contents
                        items = os.listdir(path)
                        return "\n".join(sorted(items))
                    else:
                        return f"Error: {path} not found"

                elif cmd == "create":
                    # Create a new file
                    file_text = tool_args.get("file_text", "")
                    if os.path.exists(path):
                        return f"Error: File {path} already exists. Use str_replace to edit it."

                    # Create parent directories if needed
                    os.makedirs(os.path.dirname(path), exist_ok=True)

                    with open(path, "w") as f:
                        f.write(file_text)
                    return f"File created successfully at: {path}"

                elif cmd == "str_replace":
                    # Replace text in file
                    old_str = tool_args.get("old_str", "")
                    new_str = tool_args.get("new_str", "")

                    if not os.path.isfile(path):
                        return f"Error: File {path} not found"

                    with open(path, "r") as f:
                        content = f.read()

                    # Check if old_str exists in the file
                    if old_str not in content:
                        return f"Error: old_str not found in {path}"

                    # Check if old_str appears multiple times
                    if content.count(old_str) > 1:
                        return f"Error: old_str appears {content.count(old_str)} times in {path}. Make it more specific."

                    # Perform replacement
                    new_content = content.replace(old_str, new_str)

                    with open(path, "w") as f:
                        f.write(new_content)

                    return f"String replaced successfully in {path}"

                elif cmd == "insert":
                    # Insert text after a specific line
                    new_str = tool_args.get("new_str", "")
                    insert_line = tool_args.get("insert_line", 0)

                    if not os.path.isfile(path):
                        return f"Error: File {path} not found"

                    with open(path, "r") as f:
                        lines = f.readlines()

                    if insert_line < 0 or insert_line > len(lines):
                        return f"Error: insert_line {insert_line} out of range (file has {len(lines)} lines)"

                    # Insert after the specified line
                    lines.insert(
                        insert_line,
                        new_str + "\n" if not new_str.endswith("\n") else new_str,
                    )

                    with open(path, "w") as f:
                        f.writelines(lines)

                    return f"Text inserted successfully at line {insert_line} in {path}"

                elif cmd == "undo_edit":
                    # Undo is not supported in sub-agents (no edit history tracking)
                    return "Error: undo_edit is not supported in sub-agents (no edit history tracking)"

                else:
                    return f"Error: Unknown str_replace_editor command '{cmd}'"

            else:
                return f"Error: Unknown tool '{tool_name}'"

        except subprocess.TimeoutExpired:
            return "Error: Command timed out after 30 seconds"
        except Exception as e:
            return f"Error executing tool: {str(e)}"

    def _get_subagent_tools(self) -> list[dict[str, Any]]:
        """Get the tool definitions for the sub-agent.

        Sub-agents have access to the same tools as the parent agent.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": "str_replace_editor",
                    "description": (
                        "Custom editing tool for viewing, creating and editing files. "
                        "State is persistent across command calls. "
                        "If path is a file, 'view' displays the result of applying cat -n. "
                        "If path is a directory, 'view' lists non-hidden files and directories. "
                        "The 'create' command cannot be used if the specified path already exists. "
                        "The 'undo_edit' command will revert the last edit made to the file at path."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The command to run. Allowed options are: 'view', 'create', 'str_replace', 'insert', 'undo_edit'.",
                                "enum": [
                                    "view",
                                    "create",
                                    "str_replace",
                                    "insert",
                                    "undo_edit",
                                ],
                            },
                            "path": {
                                "type": "string",
                                "description": "Absolute path to file or directory, e.g. `/testbed/file.py` or `/testbed`.",
                            },
                            "file_text": {
                                "type": "string",
                                "description": "Required parameter of 'create' command, with the content of the file to be created.",
                            },
                            "view_range": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Optional parameter for 'view' command. Line number range to view, e.g. [11, 12]. Setting [start_line, -1] shows all lines from start_line to end.",
                            },
                            "old_str": {
                                "type": "string",
                                "description": "Required parameter of 'str_replace' command containing the string in path to replace. Must match EXACTLY one or more consecutive lines.",
                            },
                            "new_str": {
                                "type": "string",
                                "description": "Optional parameter of 'str_replace' command containing the new string (if not given, no string will be added). Required parameter of 'insert' command containing the string to insert.",
                            },
                            "insert_line": {
                                "type": "integer",
                                "description": "Required parameter of 'insert' command. The new_str will be inserted AFTER the line insert_line of path.",
                            },
                        },
                        "required": ["command", "path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a bash command directly. Useful for running grep, find, ls, cat, pytest, python scripts, etc.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The bash command to execute.",
                            }
                        },
                        "required": ["command"],
                    },
                },
            },
        ]

    def _build_subagent_system_prompt(self, can_spawn: bool) -> str:
        """Build the system prompt for the sub-agent."""
        spawn_note = ""
        if can_spawn:
            spawn_note = "\nYou may delegate further subtasks using the spawn tool."
        else:
            spawn_note = "\nYou cannot spawn additional sub-agents."

        return f"""You are a specialized sub-agent with full autonomy to solve the delegated task.

IMPORTANT: You have access to the same tools as the parent agent:
- `str_replace_editor`: View, create, and edit files (view, create, str_replace, insert commands)
- `bash`: Execute any bash command (grep, find, ls, pytest, python scripts, etc.)

You have TWO options for completing your task:

OPTION 1 - Analyze and Recommend (if you need parent to coordinate):
1. Use tools to investigate the issue thoroughly
2. Provide structured recommendations with suspected locations and suggested patches
3. Let the parent agent implement the changes

OPTION 2 - Fully Autonomous (if you can solve it independently):
1. Use tools to investigate the issue
2. Implement the fix yourself using str_replace_editor
3. Test your changes using bash commands
4. Report what you did in your final response

Choose the option that makes most sense for your delegated task.

Your final response MUST include the following sections:

## Analysis
Provide a brief analysis of the issue based on what you found using the tools.

## Suspected Locations
List the exact file paths and line numbers where changes are needed.
Format: `file_path:line_number - description`

## Suggested Patch
If you can determine the fix, provide the exact code changes needed.
Use this format:
```diff
--- a/file_path
+++ b/file_path
@@ -line,count +line,count @@
- old code
+ new code
```

## Suggested Commands
List any bash commands that would help verify or implement the fix.
{spawn_note}"""

    def _call_llm_api(
        self,
        api_base: str,
        model: str,
        messages: list[dict[str, Any]],
        api_key: str,
        timeout: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Make a direct HTTP call to the LLM API."""
        url = f"{api_base}/chat/completions"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.7,
        }

        # Add tools if provided
        if tools:
            payload["tools"] = tools

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        request_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=request_data, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                response_text = response.read().decode("utf-8")
                result: dict[str, Any] = json.loads(response_text)
                return result
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else ""
            raise RuntimeError(f"LLM API error {e.code}: {error_body}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to connect to LLM API at {url}: {e.reason}")

    def _extract_artifacts_from_text(self, text: str) -> SpawnArtifacts:
        """Extract structured artifacts from the sub-agent's response text."""
        artifacts = SpawnArtifacts()

        # Extract suspected locations
        # Look for patterns like "file_path:line_number" or "file_path (line X)"
        location_patterns = [
            r"`([^`]+\.py):(\d+)`",  # `file.py:123`
            r"([^\s]+\.py):(\d+)",  # file.py:123
            r"([^\s]+\.py)\s*\(line\s*(\d+)\)",  # file.py (line 123)
            r"([^\s]+\.py)\s*line\s*(\d+)",  # file.py line 123
        ]

        for pattern in location_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    location = f"{match[0]}:{match[1]}"
                else:
                    location = match
                if location not in artifacts.suspected_locations:
                    artifacts.suspected_locations.append(location)

        # Extract suggested patch (diff blocks)
        diff_pattern = r"```diff\n(.*?)```"
        diff_matches = re.findall(diff_pattern, text, re.DOTALL)
        if diff_matches:
            artifacts.suggested_patch = "\n".join(diff_matches)

        # Extract suggested commands (bash/shell blocks)
        cmd_pattern = r"```(?:bash|shell|sh)\n(.*?)```"
        cmd_matches = re.findall(cmd_pattern, text, re.DOTALL)
        for cmd in cmd_matches:
            for line in cmd.strip().split("\n"):
                line = line.strip()
                if line and not line.startswith("#"):
                    artifacts.suggested_commands.append(line)

        return artifacts

    def _build_problem_statement(
        self, instruction: str, context_bundle: ContextBundle
    ) -> str:
        """
        Build a problem statement string from instruction and context.

        Args:
            instruction: The task instruction for the sub-agent
            context_bundle: Context information

        Returns:
            Formatted problem statement string
        """
        parts = [
            f"# Sub-Agent Task\n\n{instruction}",
            "\n---\n",
            context_bundle.to_problem_statement(),
        ]
        return "\n".join(parts)
