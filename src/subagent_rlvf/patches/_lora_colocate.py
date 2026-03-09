"""LoRA + colocate mode patches for SkyRL + vLLM.

When using LoRA with colocate_all=true (FSDP + vLLM on the same GPUs):

1. **Skip sleep (but NOT wake_up)**: vLLM goes to sleep at level=1 during
   init.  wake_up must run so weights are restored before add_lora.  After
   the first wake_up, sleep is skipped so vLLM stays awake for the rest of
   training (gpu_memory_utilization=0.35 leaves room for FSDP).

2. **Remove LoRA before add**: vLLM's ``add_lora`` allocates new tensors
   without freeing the old adapter.  Without ``remove_lora`` first, holding
   two copies causes OOM.

3. **Force sleep_level=1**: When LoRA is enabled and sleep IS called (e.g.
   during initialization), use level=1 (offload weights to CPU, keep KV
   cache layout) instead of level=2 (discard everything).

4. **Skip NCCL weight-update communicator**: LoRA uses disk-based sync
   (save adapter → add_lora).  The NCCL communicator is unused and its
   TCPStore connection drop kills vLLM workers.

5. **Use layered_summon_lora_params**: The default ``collect_lora_params``
   summons the full model at once (~14 GB spike).  ``layered_summon_lora_params``
   gathers parameters layer-by-layer (~500 MB peak).
"""

import asyncio
import gc
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def apply() -> None:
    _patch_inference_engine_client_sleep_wakeup()
    _patch_vllm_load_lora_from_disk()
    _patch_vllm_sleep_level()
    _patch_worker_init_weight_sync_state()
    _patch_fsdp_save_lora_adapters_and_sync()
    logger.info("LoRA colocate patches applied")


# ── 1. InferenceEngineClient: skip sleep (not wake_up) ───────────────────────
# When LoRA+colocate, sleep() is a no-op so vLLM stays awake after the first
# wake_up.  wake_up() must run normally so vLLM restores from initial sleep.


def _patch_inference_engine_client_sleep_wakeup() -> None:
    from skyrl_train.inference_engines.inference_engine_client import (
        InferenceEngineClient,
    )

    _orig_init = InferenceEngineClient.__init__

    def _patched_init(
        self: Any, engines: Any, tokenizer: Any, full_config: Any
    ) -> None:
        _orig_init(self, engines, tokenizer, full_config)
        lora_rank = getattr(
            getattr(
                getattr(getattr(full_config, "trainer", None), "policy", None),
                "model",
                None,
            ),
            "lora",
            None,
        )
        is_lora = getattr(lora_rank, "rank", 0) > 0
        colocate = getattr(
            getattr(getattr(full_config, "trainer", None), "placement", None),
            "colocate_all",
            False,
        )
        self._skip_sleep = bool(is_lora and colocate)

    InferenceEngineClient.__init__ = _patched_init

    _orig_sleep = InferenceEngineClient.sleep

    async def _patched_sleep(self: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(self, "_skip_sleep", False):
            return None
        return await _orig_sleep(self, *args, **kwargs)

    InferenceEngineClient.sleep = _patched_sleep

    # NOTE: wake_up is NOT patched — it must always execute so vLLM
    # restores GPU weights from the initial sleep before add_lora runs.


# ── 2. VLLMInferenceEngine._load_lora_from_disk ─────────────────────────────
# Remove existing LoRA before adding the updated one to avoid OOM from
# holding two sets of LoRA weights simultaneously.


def _patch_vllm_load_lora_from_disk() -> None:
    from skyrl_train.inference_engines.vllm.vllm_engine import (
        AsyncVLLMInferenceEngine,
        VLLMInferenceEngine,
    )
    from vllm.lora.request import LoRARequest

    # Sync engine variant
    async def _sync_load_lora(self: Any, lora_path: str) -> Any:
        existing_loras = list(self.llm.llm_engine.list_loras())
        for old_id in existing_loras:
            self.llm.llm_engine.remove_lora(old_id)
        lora_id = 1  # fixed ID to reuse same memory slot
        lora_request = LoRARequest(
            lora_name=f"{lora_id}", lora_int_id=lora_id, lora_path=lora_path
        )
        return self.llm.llm_engine.add_lora(lora_request)

    VLLMInferenceEngine._load_lora_from_disk = _sync_load_lora

    # Async engine variant
    async def _async_load_lora(self: Any, lora_path: str) -> Any:
        existing_loras = list(await self.llm.list_loras())
        for old_id in existing_loras:
            await self.llm.remove_lora(old_id)
        lora_id = 1  # fixed ID to reuse same memory slot
        lora_request = LoRARequest(
            lora_name=f"{lora_id}", lora_int_id=lora_id, lora_path=lora_path
        )
        return await self.llm.add_lora(lora_request)

    AsyncVLLMInferenceEngine._load_lora_from_disk = _async_load_lora


# ── 3. Force sleep_level=1 for LoRA ─────────────────────────────────────────


def _patch_vllm_sleep_level() -> None:
    from skyrl_train.inference_engines.vllm.vllm_engine import (
        AsyncVLLMInferenceEngine,
        VLLMInferenceEngine,
    )

    _orig_sync_sleep = VLLMInferenceEngine.sleep

    async def _patched_sync_sleep(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self._is_lora:
            kwargs["level"] = 1
        return await _orig_sync_sleep(self, *args, **kwargs)

    VLLMInferenceEngine.sleep = _patched_sync_sleep

    _orig_async_sleep = AsyncVLLMInferenceEngine.sleep

    async def _patched_async_sleep(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self._is_lora:
            kwargs["level"] = 1
        return await _orig_async_sleep(self, *args, **kwargs)

    AsyncVLLMInferenceEngine.sleep = _patched_async_sleep


# ── 4. Skip NCCL weight-update communicator for LoRA ─────────────────────────


def _patch_worker_init_weight_sync_state() -> None:
    from skyrl_train.workers.worker import Worker

    _original = Worker.init_weight_sync_state

    async def _patched(self: Any, inference_engine_client: Any) -> None:
        try:
            lora_rank = self.cfg.trainer.policy.model.lora.rank
        except (AttributeError, TypeError):
            lora_rank = 0
        if lora_rank > 0:
            from loguru import logger as loguru_logger

            loguru_logger.info(
                "LoRA enabled — skipping NCCL weight-update communicator init (using disk-based sync)"
            )
            self._model_update_group = None
            self._model_update_group_name = None
            return
        return await _original(self, inference_engine_client)

    Worker.init_weight_sync_state = _patched


# ── 5. Use layered_summon_lora_params + gc.collect before add_lora ───────────


def _patch_fsdp_save_lora_adapters_and_sync() -> None:
    from skyrl_train.workers.fsdp.fsdp_worker import FSDPPolicyWorkerBase

    async def _patched_save_lora(
        self: Any, peft_model: Any, lora_sync_path: str, inference_engine_client: Any
    ) -> None:
        import io as _io
        import json
        import os
        from dataclasses import asdict

        from safetensors.torch import save_file
        from skyrl_train.distributed.fsdp_utils import layered_summon_lora_params

        lora_params = layered_summon_lora_params(fsdp_module=self.model.model)

        if torch.distributed.get_rank() == 0:
            os.makedirs(lora_sync_path, exist_ok=True)

            peft_config = asdict(peft_model.peft_config.get("default", {}))
            peft_config["task_type"] = peft_config["task_type"].value
            peft_config["peft_type"] = peft_config["peft_type"].value
            peft_config["target_modules"] = list(peft_config["target_modules"])

            save_file(
                lora_params, os.path.join(lora_sync_path, "adapter_model.safetensors")
            )
            with open(
                os.path.join(lora_sync_path, "adapter_config.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(peft_config, f, ensure_ascii=False, indent=4)

            # Free CUDA cache and collect garbage before add_lora
            torch.cuda.empty_cache()
            gc.collect()

            lora_request = {
                "names": ["lora_disk_load"],
                "extras": [{"lora_disk_path": lora_sync_path}],
            }
            await inference_engine_client.update_named_weights(lora_request)

        torch.distributed.barrier()

    FSDPPolicyWorkerBase._save_lora_adapters_and_sync = _patched_save_lora
