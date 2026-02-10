"""Subagent RLVF - Hierarchical sub-agent delegation with RLVF training."""

__version__ = "0.1.0"

from subagent_rlvf.core import add_numbers, greet

__all__ = [
    "greet",
    "add_numbers",
    "__version__",
    # Lazy imports for heavy dependencies (SkyRL, Ray, minisweagent):
    # from subagent_rlvf.swesmith_generator import SweSmithGenerator
    # from subagent_rlvf.swesmith_utils import evaluate_trajectory, get_sb_environment
    # from subagent_rlvf.main_swesmith import SweSmithPPOExp
]
