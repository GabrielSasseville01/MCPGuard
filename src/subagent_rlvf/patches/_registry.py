"""Central registry — imports and applies every patch group.

apply_all() is called as a Ray worker_process_setup_hook in *every* worker,
including lightweight ones (RegistryActor, etc.) that don't have GPU access.
Each patch is wrapped in try/except so that import failures (e.g. torch/vllm
not needed in a lightweight worker) don't crash the worker.
"""

import logging

logger = logging.getLogger(__name__)

_applied = False

_PATCHES = (
    "subagent_rlvf.patches._malloc_trim",
    "subagent_rlvf.patches._lora_colocate",
    "subagent_rlvf.patches._infra",
)


def apply_all() -> None:
    """Apply all runtime monkey-patches. Safe to call multiple times."""
    global _applied
    if _applied:
        return
    _applied = True

    import importlib

    for mod_name in _PATCHES:
        try:
            mod = importlib.import_module(mod_name)
            mod.apply()
        except Exception as exc:
            logger.debug("Skipping patch %s: %s", mod_name, exc)

    logger.info("subagent_rlvf.patches: all runtime patches applied")
