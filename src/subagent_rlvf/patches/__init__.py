"""Runtime monkey-patches for SkyRL + vLLM LoRA colocate mode.

Call ``apply_all()`` once before training starts (before any SkyRL classes
are instantiated) to inject all patches into the installed packages.

This replaces the manual edits previously made to files under
``.venv/lib/python3.12/site-packages/``, making the project fully
reproducible via ``git clone`` + ``uv sync``.
"""

from subagent_rlvf.patches._registry import apply_all

__all__ = ["apply_all"]
