"""Utility functions for SWE-smith GRPO training.

Provides Docker image naming and trajectory evaluation for the SweSmithGenerator.

This implementation uses SWE-agent's RunSingle API, which handles environment
setup internally.
"""

import json
import subprocess
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, TypedDict

from loguru import logger

class EvaluationResult(TypedDict):
    """Result of evaluating a trajectory against the instance's eval script."""

    instance_id: str
    resolved: bool
    eval_error: Optional[str]





def evaluate_trajectory(
    instance: Dict[str, Any],
    model_patch: Optional[str],
    sweagent_config: dict,
    data_source: str,
) -> EvaluationResult:
    """Evaluate a generated trajectory using SWE-bench evaluation harness.

    For now, this is a placeholder that returns unresolved. Full evaluation
    would require running the SWE-bench evaluation harness on the trajectory
    output, which is typically done as a separate post-processing step.

    Args:
        instance: Dataset instance dict (must have 'instance_id').
        model_patch: Git diff patch string (unused in this placeholder).
        sweagent_config: SWE-agent YAML config dict (unused in this placeholder).
        data_source: String identifying the dataset origin (unused in this placeholder).

    Returns:
        EvaluationResult with resolved=False (placeholder implementation).
    """
    # TODO: Implement proper evaluation using SWE-bench harness
    # For now, return unresolved as a placeholder
    ret = EvaluationResult(
        instance_id=instance["instance_id"],
        resolved=False,
        eval_error="Evaluation not yet implemented - placeholder",
    )
    return ret
