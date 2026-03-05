"""Central registry — imports and applies every patch group."""

import logging

logger = logging.getLogger(__name__)

_applied = False


def apply_all() -> None:
    """Apply all runtime monkey-patches. Safe to call multiple times."""
    global _applied
    if _applied:
        return
    _applied = True

    from subagent_rlvf.patches import _malloc_trim  # noqa: F811
    from subagent_rlvf.patches import _lora_colocate  # noqa: F811
    from subagent_rlvf.patches import _infra  # noqa: F811

    _malloc_trim.apply()
    _lora_colocate.apply()
    _infra.apply()

    logger.info("subagent_rlvf.patches: all runtime patches applied")
