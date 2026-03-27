"""RSS / OOM prevention patches — force glibc to return freed pages to the OS.

glibc's malloc arena allocator never returns freed heap pages to the OS,
even when gigabytes of CPU memory are released (e.g. FSDP state-dict
materialization, vLLM sleep/wake_up CPU offload).  This inflates RSS
until the Linux OOM-killer strikes.

We inject ``gc.collect(); malloc_trim(0)`` at strategic sites:
  1. RayPPOTrainer.save_checkpoints  — after checkpoint state dicts
  2. PPORayActorGroup.backload_to_gpu — before every backload (covers
     ref_model, policy_model in fwd pass, and policy_model in training)
  3. FSDPStrategy.save_checkpoint    — after per-worker state dict cleanup
  4. vLLM GpuWorker.wake_up          — after CPU offload tensors freed
     (only effective if the process inherits the patch; vLLM's mp executor
     uses ``spawn``, so child workers get the unpatched class)

Alternative: ``LD_PRELOAD=libjemalloc.so`` eliminates the need for all of
these patches because jemalloc returns pages aggressively by default.
"""

import ctypes
import gc
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _do_malloc_trim() -> None:
    """Collect garbage and force glibc to return freed heap pages to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def apply() -> None:
    _patch_trainer_save_checkpoints()
    _patch_actor_group_backload_to_gpu()
    _patch_fsdp_strategy_save_checkpoint()
    _patch_vllm_gpu_worker_wake_up()
    logger.info("malloc_trim patches applied")


# ── 1. Trainer.save_checkpoints ──────────────────────────────────────────────


def _patch_trainer_save_checkpoints() -> None:
    from skyrl_train.trainer import RayPPOTrainer

    _original = RayPPOTrainer.save_checkpoints

    def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = _original(self, *args, **kwargs)
        _do_malloc_trim()
        return result

    RayPPOTrainer.save_checkpoints = _patched


# ── 2. PPORayActorGroup.backload_to_gpu ──────────────────────────────────────
# Covers malloc_trim before ref_model.backload_to_gpu(),
# policy_model.backload_to_gpu() in fwd pass, and policy_model.backload_to_gpu()
# in train_critic_and_policy.  Adds negligible overhead to the few other
# backload_to_gpu calls that don't strictly need it.


def _patch_actor_group_backload_to_gpu() -> None:
    from skyrl_train.workers.worker import PPORayActorGroup

    if getattr(PPORayActorGroup.backload_to_gpu, "_malloc_trim_patched", False):
        return

    _original = PPORayActorGroup.backload_to_gpu

    def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        _do_malloc_trim()
        return _original(self, *args, **kwargs)

    _patched._malloc_trim_patched = True  # type: ignore[attr-defined]
    PPORayActorGroup.backload_to_gpu = _patched


# ── 3. FSDPStrategy.save_checkpoint ──────────────────────────────────────────


def _patch_fsdp_strategy_save_checkpoint() -> None:
    from skyrl_train.distributed.fsdp_strategy import FSDPStrategy

    _original = FSDPStrategy.save_checkpoint

    def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = _original(self, *args, **kwargs)
        _do_malloc_trim()
        return result

    FSDPStrategy.save_checkpoint = _patched


# ── 4. vLLM GPU worker wake_up ───────────────────────────────────────────────


def _patch_vllm_gpu_worker_wake_up() -> None:
    try:
        from vllm.v1.worker.gpu_worker import Worker as GpuWorker
    except ImportError:
        logger.debug("vllm.v1.worker.gpu_worker not available, skipping wake_up patch")
        return

    _original = GpuWorker.wake_up

    def _patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = _original(self, *args, **kwargs)
        _do_malloc_trim()
        return result

    GpuWorker.wake_up = _patched  # type: ignore[method-assign]
