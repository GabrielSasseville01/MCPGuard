"""Utility functions for SWE-smith GRPO training.

Provides trajectory evaluation for the SweSmithGenerator. Environment setup
is handled by SWE-agent's RunSingle API; this module only handles post-hoc
evaluation of the generated patch against the instance's eval_script.
"""

import json
import re
import subprocess
import uuid
from typing import Any, Dict, List, Optional, Tuple, TypedDict

# Container runtime binary — matches the ``executable: podman`` in the YAML config.
# Change to "docker" if using Docker instead of Podman.
_CONTAINER_RUNTIME = "podman"

# Maximum time (seconds) to wait for the eval script to finish.
_EVAL_TIMEOUT = 3600

# Truncate eval output to this many characters when reporting errors.
_EVAL_OUTPUT_TAIL_LENGTH = 1000


class EvaluationResult(TypedDict):
    """Result of evaluating a trajectory against the instance's eval script."""

    instance_id: str
    resolved: bool
    eval_error: Optional[str]
    f2p_passed: int  # FAIL_TO_PASS tests that now pass
    f2p_total: int  # total FAIL_TO_PASS tests actually run
    p2p_broken: int  # PASS_TO_PASS tests that now fail (regressions)
    p2p_total: int  # total PASS_TO_PASS tests actually run


def _is_swesmith_instance(instance: Dict[str, Any]) -> bool:
    """Return True if the instance is a SWE-smith mutation (not SWE-bench)."""
    instance_id = instance.get("instance_id", "")
    # SWE-smith IDs contain a hex commit hash: org__repo.abcdef01.mutation__id
    return bool(re.search(r"\.[a-f0-9]{8}\.", instance_id))


def get_repo_root(instance: Dict[str, Any]) -> str:
    """Derive the container repo root path from an instance dict.

    SWE-smith containers mount repos at ``/{repo.replace('/', '_')}``, e.g.
    ``/swesmith_oauthlib__oauthlib.1fd52536``. SWE-bench Verified uses
    ``/testbed``.
    """
    if not _is_swesmith_instance(instance):
        # SWE-bench Verified / standard SWE-bench always uses /testbed
        return "/testbed"
    repo_field = instance.get("repo", "")
    if repo_field:
        return f"/{repo_field.replace('/', '_')}"
    return str(instance.get("repo_root", "/testbed"))


def _ensure_list(value: Any) -> List[Any]:
    """Coerce a value that may be a JSON-encoded string into a list."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return []
    return value if isinstance(value, list) else []


# Canonical test status sets used by count_test_results and callers.
PASS_STATUSES = frozenset({"PASSED", "XFAIL"})
FAIL_STATUSES = frozenset({"FAILED", "ERROR"})


def count_test_results(
    instance: Dict[str, Any], test_status: Dict[str, str]
) -> Tuple[int, int, int, int]:
    """Count f2p/p2p results from parsed test output.

    Returns:
        (f2p_passed, f2p_total, p2p_broken, p2p_total) where totals only
        count tests that actually appeared in the pytest output.
    """
    f2p_raw = _ensure_list(instance.get("FAIL_TO_PASS", []))
    f2p_tested = [t for t in f2p_raw if t in test_status]
    f2p_passed = sum(1 for t in f2p_tested if test_status[t] in PASS_STATUSES)

    p2p_raw = _ensure_list(instance.get("PASS_TO_PASS", []))
    p2p_tested = [t for t in p2p_raw if t in test_status]
    p2p_broken = sum(1 for t in p2p_tested if test_status[t] in FAIL_STATUSES)

    return f2p_passed, len(f2p_tested), p2p_broken, len(p2p_tested)


# [Fix #2] Pytest verbose output: handle optional [XX%] progress indicator.
# Matches: "tests/test_foo.py::test_method PASSED [50%]"
#          "tests/test_foo.py::test_method PASSED"
_TEST_STATUS_RE = re.compile(
    r"^(.*?)\s+(PASSED|FAILED|ERROR|XFAIL|SKIPPED)(?:\s*\[.*?\])?\s*$", re.MULTILINE
)

# [Fix #2] Fallback: parse -rA summary format where status comes first.
# Matches: "PASSED tests/test_foo.py::test_method"
_TEST_STATUS_SUMMARY_RE = re.compile(
    r"^(PASSED|FAILED|ERROR|XFAIL|SKIPPED)\s+(.*?)\s*$", re.MULTILINE
)


def parse_test_output(output: str) -> Dict[str, str]:
    """Parse pytest verbose output into a {test_name: status} mapping.

    Matches lines like:
        tests/test_foo.py::TestClass::test_method PASSED [50%]
        tests/test_foo.py::test_bar FAILED

    Falls back to -rA summary format:
        PASSED tests/test_foo.py::test_method

    Returns an empty dict if no test lines are found.
    """
    results = {m.group(1).strip(): m.group(2) for m in _TEST_STATUS_RE.finditer(output)}
    if not results:
        # Fallback: -rA summary format (STATUS test_name)
        results = {
            m.group(2).strip(): m.group(1)
            for m in _TEST_STATUS_SUMMARY_RE.finditer(output)
        }
    return results


def generate_eval_script(
    instance: Dict[str, Any], repo_root: Optional[str] = None
) -> Optional[str]:
    """Generate an eval script from FAIL_TO_PASS and PASS_TO_PASS test names.

    SWE-smith instances don't include a pre-built eval_script. This generates
    one using exact test node IDs as positional args to pytest (via xargs from
    a file), avoiding -k substring matching which runs wrong tests.

    Also runs PASS_TO_PASS tests (if any) to detect regressions. The F2P exit
    code determines ``resolved``; P2P results are only used for reward shaping.

    Args:
        instance: Dataset instance dict.
        repo_root: Container repo path. If None, derived from instance via
            :func:`get_repo_root`.
    """
    if repo_root is None:
        repo_root = get_repo_root(instance)
    f2p_raw = _ensure_list(instance.get("FAIL_TO_PASS", []))
    if not f2p_raw:
        return None

    # [Fix #3/#5] Write exact test node IDs to a file, pass via xargs.
    # This avoids -k substring matching (which matches unrelated tests)
    # and avoids ARG_MAX limits for large test lists.
    f2p_ids = "\n".join(f2p_raw)
    f2p_heredoc = f"cat > /tmp/f2p_tests.txt <<'F2P_EOF'\n{f2p_ids}\nF2P_EOF"
    # [Fix #1] Added -v for per-test status lines the parser can match.
    f2p_cmd = "xargs -a /tmp/f2p_tests.txt pytest --color=no -v -rA --tb=short"

    # Build P2P test section if PASS_TO_PASS tests exist.
    p2p_raw = _ensure_list(instance.get("PASS_TO_PASS", []))

    p2p_section = ""
    if p2p_raw:
        # [Fix #3/#5] Write exact test node IDs to a file, pass via xargs.
        p2p_ids = "\n".join(p2p_raw)
        p2p_heredoc = f"cat > /tmp/p2p_tests.txt <<'P2P_EOF'\n{p2p_ids}\nP2P_EOF"
        # [Fix #1] Added -v for per-test status lines.
        p2p_cmd = "xargs -a /tmp/p2p_tests.txt pytest --color=no -v -rA --tb=line"
        p2p_section = (
            f"\n# Write P2P test IDs to file\n"
            f"{p2p_heredoc}\n"
            f"# Run P2P tests for regression detection (exit code ignored)\n"
            f"{p2p_cmd} || true\n"
        )

    return (
        "#!/bin/bash\n"
        "set -uxo pipefail\n"
        f"cd {repo_root}\n"
        "source /opt/miniconda3/bin/activate\n"
        "conda activate testbed\n"
        # Write F2P test IDs to file
        f"{f2p_heredoc}\n"
        # Disable exit-on-error before running tests so we can capture F2P exit
        # code and still run P2P tests afterward.
        "set +e\n"
        f"{f2p_cmd}\n"
        "F2P_EXIT=$?\n"
        f"{p2p_section}"
        "exit $F2P_EXIT\n"
    )


def get_docker_image_name(instance: dict) -> str:
    """Get the Docker/Podman image name for a SWE-smith instance.

    SWE-smith instances have an ``image_name`` field. For SWE-Bench instances
    without one, the image name is constructed from the instance_id.

    Returns a fully qualified image name with docker.io/ prefix to avoid
    Podman short-name resolution prompts in non-interactive environments.
    """
    if raw := instance.get("image_name"):
        image_name = str(raw)
        # Add docker.io/ prefix if not already present
        if not image_name.startswith(("docker.io/", "quay.io/", "ghcr.io/")):
            return f"docker.io/{image_name}"
        return image_name
    iid = instance["instance_id"]
    id_docker = iid.replace("__", "_1776_")
    return f"docker.io/swebench/sweb.eval.x86_64.{id_docker}:latest".lower()


def evaluate_trajectory(
    instance: Dict[str, Any],
    model_patch: Optional[str],
    *,
    repo_root: Optional[str] = None,
) -> EvaluationResult:
    """Evaluate a generated patch by applying it in a fresh container and running tests.

    Spins up a fresh container from the instance's Docker image, applies the
    model's git patch, and runs the instance's ``eval_script``. The instance
    is considered resolved if the eval script exits with return code 0.

    If ``model_patch`` is ``None`` or empty, the instance is considered
    unresolved (the agent did not produce a submission).

    Args:
        instance: Dataset instance dict (must have ``instance_id``,
            ``eval_script``, and either ``image_name`` or ``repo``).
        model_patch: Git diff patch string produced by the agent, or None.
        repo_root: Container repo path. If None, derived via :func:`get_repo_root`.

    Returns:
        EvaluationResult with resolved status and any error message.
    """
    instance_id = instance["instance_id"]
    ret = EvaluationResult(
        instance_id=instance_id,
        resolved=False,
        eval_error=None,
        f2p_passed=0,
        f2p_total=0,
        p2p_broken=0,
        p2p_total=0,
    )

    if not model_patch or not model_patch.strip():
        ret["eval_error"] = "No submission patch produced by the agent"
        return ret

    if repo_root is None:
        repo_root = get_repo_root(instance)

    eval_script = instance.get("eval_script")
    if not eval_script:
        eval_script = generate_eval_script(instance, repo_root=repo_root)
    if not eval_script:
        ret["eval_error"] = "Cannot generate eval script (no FAIL_TO_PASS tests)"
        return ret

    image_name = get_docker_image_name(instance)
    container_name = f"eval_{instance_id}_{uuid.uuid4().hex[:8]}"

    try:
        # [Fix #4] Build a shell script that applies the patch and runs the eval.
        # Pipe via stdin to avoid ARG_MAX on the podman CLI.
        delimiter = f"PATCH_{uuid.uuid4().hex}"
        eval_command = (
            f"cd {repo_root} && "
            f"git apply <<'{delimiter}'\n{model_patch}\n{delimiter}\n"
            f"bash <<'EVAL_EOF'\n{eval_script}\nEVAL_EOF"
        )

        # [Fix #4] Use input= to pipe eval_command via stdin instead of CLI arg.
        # This avoids "Argument list too long" when model_patch + eval_script
        # (which now includes heredocs with all test IDs) exceed ARG_MAX.
        result = subprocess.run(
            [
                _CONTAINER_RUNTIME,
                "run",
                "--rm",
                "-i",
                "--name",
                container_name,
                "--security-opt=label=disable",
                image_name,
                "bash",
            ],
            input=eval_command,
            capture_output=True,
            text=True,
            timeout=_EVAL_TIMEOUT,
        )

        ret["resolved"] = result.returncode == 0

        # Parse test output and count f2p/p2p results.
        test_status = parse_test_output(result.stdout)
        f2p_passed, f2p_total, p2p_broken, p2p_total = count_test_results(
            instance, test_status
        )
        ret["f2p_passed"] = f2p_passed
        ret["f2p_total"] = f2p_total
        ret["p2p_broken"] = p2p_broken
        ret["p2p_total"] = p2p_total

        if not ret["resolved"]:
            output = result.stdout + result.stderr
            if len(output) > _EVAL_OUTPUT_TAIL_LENGTH:
                output = (
                    f"(truncated to last {_EVAL_OUTPUT_TAIL_LENGTH} chars)\n"
                    + output[-_EVAL_OUTPUT_TAIL_LENGTH:]
                )
            ret["eval_error"] = output

    except subprocess.TimeoutExpired:
        ret["eval_error"] = f"Eval timed out after {_EVAL_TIMEOUT}s"
        # Kill the container if it's still running
        subprocess.run(
            [_CONTAINER_RUNTIME, "rm", "-f", container_name],
            capture_output=True,
        )
    except Exception as e:
        ret["eval_error"] = f"Eval failed: {e}"
        # Import logger locally to avoid capturing it as a module-level global.
        # If loguru's logger has an enqueue=True handler (added by Ray workers via
        # configure_ray_worker_logging()), it holds a multiprocessing.SimpleQueue
        # that is non-picklable. A module-level 'from loguru import logger' causes
        # cloudpickle to capture it in this function's globals when serializing by
        # value, triggering "SimpleQueue objects should only be shared between
        # processes through inheritance".
        from loguru import logger as _logger

        _logger.debug(f"Evaluation error for {instance_id}: {e}", exc_info=True)

    return ret
