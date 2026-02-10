"""Utility functions for SWE-smith GRPO training.

Provides environment setup, Docker image naming, trajectory evaluation,
and loss mask construction for the SweSmithGenerator.

Adapted from the Mini-SWE-Agent example in SkyRL:
https://github.com/NovaSky-AI/SkyRL/tree/main/skyrl-train/examples/mini_swe_agent
"""

import traceback
import uuid
from typing import Any, Dict, List, Optional, TypedDict

from jinja2 import Template
from loguru import logger
from minisweagent.environments import Environment, get_environment

# Data source identifiers used in preprocessing and image naming
SWESMITH_DATA_SOURCE = "SWE-bench/SWE-smith"
SWEBENCH_VERIFIED_DATA_SOURCE = "SumanthRH/SWE-bench_Verified"
SWEGYM_DATA_SOURCE_PATTERN = "swe-gym"
SWEBENCH_DATA_SOURCE_PATTERN = "swe-bench"


class EvaluationResult(TypedDict):
    """Result of evaluating a trajectory against the instance's eval script."""

    instance_id: str
    resolved: bool
    eval_error: Optional[str]


def get_docker_image_name(instance: dict, data_source: str) -> str:
    """Get the Docker/Podman image name for a SWE-Bench/SWE-Gym/SWE-smith instance.

    SWE-smith instances typically have an `image_name` field. For SWE-Bench and
    SWE-Gym instances, the image name is constructed from the instance_id.

    Args:
        instance: Dataset instance dict with at least 'instance_id'.
        data_source: String identifying the dataset origin.

    Returns:
        Docker image name string.

    Raises:
        NotImplementedError: If data_source is not recognized and no image_name field.
    """
    image_name = instance.get("image_name", None)
    if image_name is not None:
        return image_name

    iid = instance["instance_id"]
    data_source_lower = data_source.lower()

    if SWEGYM_DATA_SOURCE_PATTERN in data_source_lower:
        id_docker = iid.replace("__", "_s_")
        image_name = f"docker.io/xingyaoww/sweb.eval.x86_64.{id_docker}:latest".lower()
    elif (
        SWEBENCH_DATA_SOURCE_PATTERN in data_source_lower
        or "swe-smith" in data_source_lower
    ):
        # SWE-smith is a superset of SWE-bench; use the same naming convention
        id_docker = iid.replace("__", "_1776_")
        image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker}:latest".lower()
    else:
        raise NotImplementedError(
            f"Data source '{data_source}' is not supported and instance has no "
            f"'image_name' field."
        )
    return image_name


def get_sb_environment(config: dict, instance: dict, data_source: str) -> Environment:
    """Create a sandboxed environment for a SWE-Bench-style instance.

    Sets up a Docker/Podman container with the correct image and working
    directory, then runs any startup commands from the config.

    Args:
        config: SWE-agent YAML config dict (with 'environment' and optional 'run' keys).
        instance: Dataset instance dict.
        data_source: String identifying the dataset origin.

    Returns:
        A minisweagent Environment ready for command execution.
    """
    env_config = config.setdefault("environment", {})
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_docker_image_name(instance, data_source)

    if env_config["environment_class"] == "docker":
        env_config["image"] = image_name
    elif env_config["environment_class"] == "singularity":
        env_config["image"] = f"docker://{image_name}"

    env = get_environment(env_config)

    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command).render(**instance)
        out = env.execute(startup_command)
        if out["returncode"] != 0:
            raise RuntimeError(f"Error executing startup command: {out}")

    return env


def evaluate_trajectory(
    instance: Dict[str, Any],
    model_patch: str,
    sweagent_config: dict,
    data_source: str,
) -> EvaluationResult:
    """Evaluate a generated trajectory by applying the patch and running tests.

    Creates a fresh environment, applies the model's git patch, and runs the
    instance's eval_script. The instance is considered resolved if the eval
    script exits with return code 0.

    Args:
        instance: Dataset instance dict (must have 'instance_id' and 'eval_script').
        model_patch: Git diff patch string produced by the agent.
        sweagent_config: SWE-agent YAML config dict.
        data_source: String identifying the dataset origin.

    Returns:
        EvaluationResult with resolved status and any error message.
    """
    ret = EvaluationResult(
        instance_id=instance["instance_id"], resolved=False, eval_error=None
    )

    env = None
    try:
        env = get_sb_environment(sweagent_config, instance, data_source)
    except Exception as e:
        ret["eval_error"] = f"Env creation failed with {e}"
        logger.info(f"Starting environment failed: {e}\n{traceback.format_exc()}")
        return ret

    # Apply git patch inline. Patches larger than OS ARG_MAX (~1MB) will fail,
    # which is acceptable — such large patches are unlikely to be correct.
    delimiter = f"PATCH_{uuid.uuid4().hex}"
    command = f"git apply <<'{delimiter}'\n{model_patch}\n{delimiter}"
    obs = env.execute(command)

    if obs["returncode"] != 0:
        ret["eval_error"] = obs["output"]
    else:
        eval_script = instance["eval_script"]
        eval_cmd = f"bash <<'EOF'\n{eval_script}\nEOF"
        obs = env.execute(eval_cmd, timeout=3600)
        ret["resolved"] = obs["returncode"] == 0
        # Truncate long output for brevity
        EVAL_OUTPUT_TAIL_LENGTH = 1000
        ret["eval_error"] = (
            f"(truncated to last {EVAL_OUTPUT_TAIL_LENGTH} characters)\n"
            f"{obs['output'][-EVAL_OUTPUT_TAIL_LENGTH:]}"
            if not ret["resolved"]
            else None
        )

    return ret
