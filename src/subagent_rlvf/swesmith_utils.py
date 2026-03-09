"""Utility functions for SWE-smith GRPO training.

Provides trajectory evaluation for the SweSmithGenerator. Environment setup
is handled by SWE-agent's RunSingle API; this module only handles post-hoc
evaluation of the generated patch against the instance's eval_script.
"""

import json
import re
import subprocess
import uuid
from typing import Any, Dict, Optional, TypedDict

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
    f2p_total: int  # total FAIL_TO_PASS tests
    p2p_broken: int  # PASS_TO_PASS tests that now fail (regressions)
    p2p_total: int  # total PASS_TO_PASS tests


# Pytest verbose output statuses (inlined from swebench.harness.constants).
_TEST_STATUS_RE = re.compile(
    r"^(.*?)\s+(PASSED|FAILED|ERROR|XFAIL|SKIPPED)\s*$", re.MULTILINE
)


def _parse_test_output(output: str) -> Dict[str, str]:
    """Parse pytest verbose output into a {test_name: status} mapping.

    Matches lines like:
        tests/test_foo.py::TestClass::test_method PASSED
        tests/test_foo.py::test_bar FAILED

    Returns an empty dict if no test lines are found (e.g. non-verbose output).
    """
    return {m.group(1).strip(): m.group(2) for m in _TEST_STATUS_RE.finditer(output)}


def _generate_eval_script(instance: Dict[str, Any]) -> Optional[str]:
    """Generate an eval script from FAIL_TO_PASS and PASS_TO_PASS test names.

    SWE-smith instances don't include a pre-built eval_script. This generates
    one using pytest with -k filtering on the FAIL_TO_PASS test names, matching
    the swesmith PythonProfile.get_test_cmd() logic.

    Also runs PASS_TO_PASS tests (if any) to detect regressions. The F2P exit
    code determines ``resolved``; P2P results are only used for reward shaping.
    """
    f2p_raw = instance.get("FAIL_TO_PASS", [])
    if isinstance(f2p_raw, str):
        try:
            f2p_raw = json.loads(f2p_raw)
        except (json.JSONDecodeError, TypeError):
            return None
    if not f2p_raw:
        return None

    # Extract test function/method names (last :: component) for -k filtering
    test_keys = [t.rsplit("::", 1)[-1] for t in f2p_raw]
    if len(test_keys) > 1:
        k_expr = " or ".join(test_keys)
        f2p_cmd = f'pytest --color=no -rA --tb=short -k "{k_expr}"'
    elif len(test_keys) == 1:
        f2p_cmd = f'pytest --color=no -rA --tb=short -k "{test_keys[0]}"'
    else:
        return None

    # Build P2P test command if PASS_TO_PASS tests exist.
    # Run these AFTER F2P so their results appear in stdout for parsing,
    # but don't let them affect the exit code (which determines "resolved").
    p2p_raw = instance.get("PASS_TO_PASS", [])
    if isinstance(p2p_raw, str):
        try:
            p2p_raw = json.loads(p2p_raw)
        except (json.JSONDecodeError, TypeError):
            p2p_raw = []

    p2p_section = ""
    if p2p_raw:
        # Extract bare test names (strip parametrize brackets which contain
        # characters like <, {, *, etc. that break pytest -k expressions).
        p2p_keys = set()
        for t in p2p_raw:
            name = t.rsplit("::", 1)[-1]
            # Strip parametrize suffix: test_foo[param] → test_foo
            bracket = name.find("[")
            if bracket != -1:
                name = name[:bracket]
            # Skip names with special chars that break -k syntax
            if name and re.match(r"^[A-Za-z0-9_]+$", name):
                p2p_keys.add(name)
        p2p_keys = sorted(p2p_keys)
        # Limit to 50 P2P test keys to avoid enormous -k expressions
        if len(p2p_keys) > 50:
            p2p_keys = p2p_keys[:50]
        if p2p_keys:
            p2p_expr = " or ".join(p2p_keys)
            p2p_section = (
                f"\n# Run P2P tests for regression detection (exit code ignored)\n"
                f'pytest --color=no -rA --tb=line -k "{p2p_expr}" || true\n'
            )

    return (
        "#!/bin/bash\n"
        "set -uxo pipefail\n"
        "cd /testbed\n"
        "source /opt/miniconda3/bin/activate\n"
        "conda activate testbed\n"
        # Disable exit-on-error before running tests so we can capture F2P exit
        # code and still run P2P tests afterward.
        "set +e\n"
        f"{f2p_cmd}\n"
        "F2P_EXIT=$?\n"
        f"{p2p_section}"
        "exit $F2P_EXIT\n"
    )


def _get_docker_image_name(instance: dict) -> str:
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

    eval_script = instance.get("eval_script")
    if not eval_script:
        eval_script = _generate_eval_script(instance)
    if not eval_script:
        ret["eval_error"] = "Cannot generate eval script (no FAIL_TO_PASS tests)"
        return ret

    image_name = _get_docker_image_name(instance)
    container_name = f"eval_{instance_id}_{uuid.uuid4().hex[:8]}"

    try:
        # Build a shell script that applies the patch and runs the eval
        delimiter = f"PATCH_{uuid.uuid4().hex}"
        eval_command = (
            f"cd /testbed && "
            f"git apply <<'{delimiter}'\n{model_patch}\n{delimiter}\n"
            f"bash <<'EVAL_EOF'\n{eval_script}\nEVAL_EOF"
        )

        result = subprocess.run(
            [
                _CONTAINER_RUNTIME,
                "run",
                "--rm",
                "--name",
                container_name,
                "--security-opt=label=disable",
                image_name,
                "bash",
                "-c",
                eval_command,
            ],
            capture_output=True,
            text=True,
            timeout=_EVAL_TIMEOUT,
        )

        ret["resolved"] = result.returncode == 0

        # Parse test output to count FAIL_TO_PASS tests that now pass.
        test_status = _parse_test_output(result.stdout)
        f2p_raw = instance.get("FAIL_TO_PASS", [])
        if isinstance(f2p_raw, str):
            try:
                f2p_raw = json.loads(f2p_raw)
            except (json.JSONDecodeError, TypeError):
                f2p_raw = []
        if isinstance(f2p_raw, list):
            ret["f2p_total"] = len(f2p_raw)
            ret["f2p_passed"] = sum(
                1 for t in f2p_raw if test_status.get(t) in ("PASSED", "XFAIL")
            )

        # Count PASS_TO_PASS regressions (tests that should still pass but now fail).
        p2p_raw = instance.get("PASS_TO_PASS", [])
        if isinstance(p2p_raw, str):
            try:
                p2p_raw = json.loads(p2p_raw)
            except (json.JSONDecodeError, TypeError):
                p2p_raw = []
        if isinstance(p2p_raw, list):
            ret["p2p_total"] = len(p2p_raw)
            ret["p2p_broken"] = sum(
                1 for t in p2p_raw if test_status.get(t) in ("FAILED", "ERROR")
            )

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
