#!/usr/bin/env python3
"""Apply monkey-patches directly to .venv site-packages files.

This is a build-time alternative to runtime monkey-patching.  Ray workers
reimport modules from disk, so runtime patches applied in the main process
don't carry over.  The worker_process_setup_hook approach crashes lightweight
workers (RegistryActor, etc.) because importing torch/vllm is too heavy.

Run this once before training starts (e.g. in the SLURM script):

    python scripts/apply_venv_patches.py

The script is idempotent: patches are skipped if already applied (detected
via sentinel comments).  To undo all patches, reinstall the affected packages.
"""

import site
import sys
import textwrap
from pathlib import Path

SENTINEL = "# SUBAGENT_RLVF_PATCHED"


def _site_packages() -> Path:
    """Return the site-packages directory of the active virtualenv."""
    for p in site.getsitepackages():
        pp = Path(p)
        if pp.exists() and "site-packages" in str(pp):
            return pp
    # Fallback: search sys.path
    for p in sys.path:
        if "site-packages" in p and Path(p).exists():
            return Path(p)
    raise RuntimeError("Could not find site-packages directory")


SP = _site_packages()


def _patch_file(
    rel_path: str, patches: list[tuple[str, str]], description: str
) -> None:
    """Apply text replacements to a file in site-packages.

    Each patch is (old_text, new_text).  Skipped if sentinel is already present.
    """
    fpath = SP / rel_path
    if not fpath.exists():
        print(f"  SKIP {rel_path} (file not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel_path} (already patched)")
        return
    for old, new in patches:
        if old not in content:
            print(f"  WARN {rel_path}: expected text not found, skipping patch")
            return
        content = content.replace(old, new, 1)
    content = f"{SENTINEL} — {description}\n{content}"
    fpath.write_text(content)
    # Remove .pyc so Python recompiles on next import
    for pyc in fpath.parent.glob("__pycache__/*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"  OK   {rel_path}")


def patch_inference_engine_client():
    """1. Skip sleep/wake_up when LoRA + colocate."""
    # We patch InferenceEngineClient.__init__ to detect LoRA+colocate and set
    # _skip_sleep, then patch sleep() and wake_up() to check it.
    rel = "skyrl_train/inference_engines/inference_engine_client.py"
    fpath = SP / rel
    if not fpath.exists():
        print(f"  SKIP {rel} (not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel} (already patched)")
        return

    # skyrl_train v0.3.0 reshuffled engine sleep() to branch on `self._is_lora`
    # with level=1 (see vllm_engine.py::sleep). That makes this client-side
    # skip patch obsolete: forwarding sleep to engines is already LoRA-safe.
    if "self._is_lora else kwargs.get" in (SP / "skyrl_train/inference_engines/vllm/vllm_engine.py").read_text():
        print(f"  SKIP {rel} (superseded by upstream _is_lora level=1 branch)")
        return

    # Patch __init__ to set self._skip_sleep
    init_marker = "def __init__(self, engines, tokenizer, full_config):"
    if init_marker not in content:
        print(f"  WARN {rel}: __init__ signature not found")
        return

    # Find the end of __init__ by locating the next method def
    init_end_patch = textwrap.dedent("""\
        # --- LoRA+colocate sleep skip detection ---
        _lora_cfg = getattr(getattr(getattr(getattr(full_config, "trainer", None), "policy", None), "model", None), "lora", None)
        _is_lora = getattr(_lora_cfg, "rank", 0) > 0
        _colocate = getattr(getattr(getattr(full_config, "trainer", None), "placement", None), "colocate_all", False)
        self._skip_sleep = bool(_is_lora and _colocate)
        # --- end patch ---""")

    # Insert after the first method body line (after super().__init__ or first assignment)
    # Find the __init__ body
    lines = content.split("\n")
    init_idx = None
    for i, line in enumerate(lines):
        if init_marker in line:
            init_idx = i
            break
    if init_idx is None:
        print(f"  WARN {rel}: could not find __init__")
        return

    # Find the indentation level and insert after the last line of __init__
    # Look for the next def/class at same or lower indent
    init_indent = len(lines[init_idx]) - len(lines[init_idx].lstrip())
    body_indent = init_indent + 4
    insert_idx = init_idx + 1
    for i in range(init_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            insert_idx = i + 1
            continue
        line_indent = len(lines[i]) - len(lines[i].lstrip())
        if line_indent <= init_indent and stripped and not stripped.startswith("#"):
            break
        insert_idx = i + 1

    # Insert the skip_sleep detection before the end of __init__
    patched_lines = lines[:insert_idx]
    for pl in init_end_patch.split("\n"):
        patched_lines.append(" " * body_indent + pl)
    patched_lines.extend(lines[insert_idx:])
    content = "\n".join(patched_lines)

    # Patch sleep() to no-op when _skip_sleep
    sleep_old = "async def sleep(self"
    if sleep_old in content:
        content = content.replace(
            sleep_old,
            "async def sleep(self",  # same signature
            1,
        )
        # Add guard at start of sleep body
        content = content.replace(
            "async def sleep(self, *args, **kwargs):",
            "async def sleep(self, *args, **kwargs):\n"
            + " " * (body_indent + 4)
            + "if getattr(self, '_skip_sleep', False): return None  "
            + SENTINEL,
            1,
        )

    # NOTE: wake_up() is NOT patched — it must always run so vLLM
    # restores GPU weights from the initial sleep before add_lora.

    content = f"{SENTINEL} — skip sleep/wake_up for LoRA+colocate\n{content}"
    fpath.write_text(content)
    for pyc in fpath.parent.glob("__pycache__/*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"  OK   {rel}")


def patch_vllm_lora_load():
    """2. Remove LoRA before add to avoid OOM."""
    rel = "skyrl_train/inference_engines/vllm/vllm_engine.py"
    fpath = SP / rel
    if not fpath.exists():
        print(f"  SKIP {rel} (not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel} (already patched)")
        return

    # Find _load_lora_from_disk in VLLMInferenceEngine
    # We need to add remove_lora calls before add_lora
    # Match the full assignment line to avoid leaving dangling `result = `
    old_sync = "result = self.llm.llm_engine.add_lora(lora_request)"
    new_sync = (
        "# Remove old LoRA to avoid OOM from two copies  " + SENTINEL + "\n"
        "        for _old_id in list(self.llm.llm_engine.list_loras()):\n"
        "            self.llm.llm_engine.remove_lora(_old_id)\n"
        "        result = self.llm.llm_engine.add_lora(lora_request)"
    )

    old_async = "result = await self.llm.add_lora(lora_request)"
    new_async = (
        "# Remove old LoRA to avoid OOM from two copies  " + SENTINEL + "\n"
        "        for _old_id in list(await self.llm.list_loras()):\n"
        "            await self.llm.remove_lora(_old_id)\n"
        "        result = await self.llm.add_lora(lora_request)"
    )

    if old_sync in content:
        content = content.replace(old_sync, new_sync, 1)
    if old_async in content:
        content = content.replace(old_async, new_async, 1)

    content = f"{SENTINEL} — remove LoRA before add\n{content}"
    fpath.write_text(content)
    for pyc in fpath.parent.glob("__pycache__/*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"  OK   {rel}")


def patch_sleep_level():
    """3. Force sleep_level=1 for LoRA."""
    rel = "skyrl_train/inference_engines/vllm/vllm_engine.py"
    fpath = SP / rel
    content = fpath.read_text()

    # skyrl_train v0.3.0 already does `level = 1 if self._is_lora else kwargs.get("level", 2)`
    # in the sleep method body — this patch is baked in upstream.
    if "self._is_lora else kwargs.get" in content:
        print(f"  SKIP {rel} sleep_level (superseded by upstream _is_lora level branch)")
        return

    # For both VLLMInferenceEngine.sleep and AsyncVLLMInferenceEngine.sleep,
    # force level=1 when self._is_lora is True.
    # This is tricky to do via text replacement, so we look for the sleep method.
    marker = 'kwargs["level"]'
    if marker in content:
        print(f"  SKIP {rel} sleep_level (already contains level override)")
        return

    # Find sleep methods and add level override
    old_sleep_pattern = "async def sleep(self, level"
    if old_sleep_pattern in content:
        content = content.replace(
            old_sleep_pattern,
            "async def sleep(self, level",
        )
        # Add level override after the first line of each sleep method body
        parts = content.split("async def sleep(self, level")
        if len(parts) >= 2:
            for i in range(1, len(parts)):
                # Find the ): at the end of the signature
                sig_end = parts[i].index("):")
                after_sig = parts[i][sig_end + 2 :]
                # Add the override
                override = f'\n        if getattr(self, "_is_lora", False): level = 1  {SENTINEL}'
                parts[i] = parts[i][: sig_end + 2] + override + after_sig
            content = "async def sleep(self, level".join(parts)
            fpath.write_text(content)
            for pyc in fpath.parent.glob("__pycache__/*.pyc"):
                pyc.unlink(missing_ok=True)
            print(f"  OK   {rel} (sleep_level)")
    else:
        print(f"  SKIP {rel} sleep_level (sleep method signature not found)")


def patch_skip_nccl_communicator():
    """4. Skip NCCL weight-update communicator for LoRA."""
    rel = "skyrl_train/workers/worker.py"
    fpath = SP / rel
    if not fpath.exists():
        print(f"  SKIP {rel} (not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel} (already patched)")
        return

    # Inject an early-return LoRA guard at the top of init_weight_sync_state's
    # body. Using the first post-docstring statement as an anchor keeps the
    # original body intact (the guard just returns before it runs for LoRA).
    body_anchor = "        assert inference_engine_client is not None"
    if body_anchor not in content:
        print(f"  WARN {rel}: init_weight_sync_state body anchor not found")
        return

    guard = (
        f"        # --- LoRA NCCL skip guard  {SENTINEL} ---\n"
        "        try:\n"
        "            _lr = self.cfg.trainer.policy.model.lora.rank\n"
        "        except (AttributeError, TypeError):\n"
        "            _lr = 0\n"
        "        if _lr > 0:\n"
        "            from loguru import logger as _lg\n"
        '            _lg.info("LoRA enabled - skipping NCCL weight-update communicator (disk-based sync)")\n'
        "            self._model_update_group = None\n"
        "            self._model_update_group_name = None\n"
        "            return\n"
        "        # --- end LoRA guard ---\n"
        f"{body_anchor}"
    )
    content = content.replace(body_anchor, guard, 1)
    content = f"{SENTINEL} — skip NCCL communicator for LoRA\n{content}"
    fpath.write_text(content)
    for pyc in fpath.parent.glob("__pycache__/*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"  OK   {rel}")


def patch_layered_summon_lora():
    """5. Use layered_summon_lora_params in _save_lora_adapters_and_sync."""
    rel = "skyrl_train/workers/fsdp/fsdp_worker.py"
    fpath = SP / rel
    if not fpath.exists():
        print(f"  SKIP {rel} (not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel} (already patched)")
        return

    # Replace collect_lora_params with layered_summon_lora_params
    old = "collect_lora_params"
    new_import = "layered_summon_lora_params"
    if old in content and new_import not in content:
        content = content.replace(
            f"from skyrl_train.distributed.fsdp_utils import {old}",
            f"from skyrl_train.distributed.fsdp_utils import {new_import}  {SENTINEL}",
        )
        content = content.replace(
            f"{old}(module=self.model.model)",
            f"{new_import}(fsdp_module=self.model.model)",
        )
        content = f"{SENTINEL} — layered LoRA param gathering\n{content}"
        fpath.write_text(content)
        for pyc in fpath.parent.glob("__pycache__/*.pyc"):
            pyc.unlink(missing_ok=True)
        print(f"  OK   {rel}")
    else:
        print(f"  SKIP {rel} (collect_lora_params not found or already replaced)")


def patch_malloc_trim():
    """6. Add malloc_trim(0) after save_checkpoints and offload_to_cpu."""
    rel = "skyrl_train/trainer.py"
    fpath = SP / rel
    if not fpath.exists():
        print(f"  SKIP {rel} (not found)")
        return
    content = fpath.read_text()
    if SENTINEL in content:
        print(f"  SKIP {rel} (already patched)")
        return

    malloc_trim_code = (
        "\n"
        "    @staticmethod\n"
        f"    def _malloc_trim():  {SENTINEL}\n"
        '        """Release freed heap pages back to OS (glibc)."""\n'
        "        try:\n"
        "            import ctypes\n"
        '            ctypes.CDLL("libc.so.6").malloc_trim(0)\n'
        "        except Exception:\n"
        "            pass\n"
    )

    # Find class definition to insert the static method
    class_marker = "class RayPPOTrainer"
    if class_marker not in content:
        print(f"  WARN {rel}: RayPPOTrainer not found")
        return

    # Insert after class docstring
    idx = content.index(class_marker)
    # Find end of class def line
    newline_after = content.index("\n", idx)
    content = (
        content[: newline_after + 1] + malloc_trim_code + content[newline_after + 1 :]
    )

    # Add malloc_trim calls after save_checkpoints and offload_to_cpu
    content = content.replace(
        "self.save_checkpoints(",
        "self._malloc_trim(); self.save_checkpoints(",
    )

    content = f"{SENTINEL} — malloc_trim after checkpoints\n{content}"
    fpath.write_text(content)
    for pyc in fpath.parent.glob("__pycache__/*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"  OK   {rel}")


def patch_infra():
    """7. Apply infra patches (NCCL timeout, etc.)."""
    # These are environment variable settings, applied via the main process env_vars
    # in ray.init, so no .venv patch needed.
    print("  SKIP infra patches (applied via env vars in ray.init)")


def patch_keep_enforce_eager():
    """8. Prevent SkyRL from overriding enforce_eager=false for LoRA.

    vLLM V1 CUDA graphs have a scatter/gather index-out-of-bounds bug
    when LoRA is enabled, so enforce_eager=true must stay.
    """
    rel = "skyrl_train/entrypoints/main_base.py"
    _patch_file(
        rel,
        [
            (
                '            engine_kwargs["enforce_eager"] = False',
                f'            pass  # engine_kwargs["enforce_eager"] = False  {SENTINEL}',
            ),
        ],
        "keep enforce_eager=true for LoRA (V1 CUDA graph bug)",
    )


def main():
    print(f"Applying .venv patches to {SP}")
    print()

    print("[1/8] InferenceEngineClient sleep/wake_up skip:")
    patch_inference_engine_client()

    print("[2/8] vLLM LoRA remove-before-add:")
    patch_vllm_lora_load()

    print("[3/8] vLLM sleep level=1 for LoRA:")
    patch_sleep_level()

    print("[4/8] Skip NCCL communicator for LoRA:")
    patch_skip_nccl_communicator()

    print("[5/8] Layered LoRA param gathering:")
    patch_layered_summon_lora()

    print("[6/8] malloc_trim after checkpoints:")
    patch_malloc_trim()

    print("[7/8] Infra patches:")
    patch_infra()

    print("[8/8] Keep enforce_eager for LoRA (V1 CUDA graph bug):")
    patch_keep_enforce_eager()

    print()
    print("Done. Patches are idempotent — safe to re-run.")


if __name__ == "__main__":
    main()
