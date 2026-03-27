"""Infrastructure / compatibility patches for SkyRL + vLLM on HPC.

1. **setup_envvars_for_vllm**: Add CUDA_VISIBLE_DEVICES support for the
   ``mp`` (multiprocessing) executor backend.  Ray sets CUDA_VISIBLE_DEVICES
   to "" for actors with num_gpus=0 (colocate mode), but the mp executor
   spawns child processes that inherit this empty value.

2. **create_ray_wrapped_inference_engines**: Resolve OmegaConf DictConfig
   for ``engine_init_kwargs`` (Hydra passes DictConfig objects that don't
   support ``.pop()``), and allow ``distributed_executor_backend`` to be
   overridden via ``engine_init_kwargs`` (e.g. ``"mp"`` instead of ``"ray"``
   to avoid ActorDiedError on HPC clusters).
"""

import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def apply() -> None:
    _patch_setup_envvars_for_vllm()
    _patch_create_ray_wrapped_inference_engines()
    logger.info("Infrastructure patches applied")


# ── 1. setup_envvars_for_vllm ────────────────────────────────────────────────


def _patch_setup_envvars_for_vllm() -> None:
    import skyrl_train.inference_engines.vllm.vllm_engine as vllm_engine_module

    def _patched_setup_envvars(kwargs: Dict[str, Any], bundle_indices: Any) -> None:
        import ray
        from loguru import logger as loguru_logger

        noset_visible_devices = kwargs.pop("noset_visible_devices")

        if kwargs.get("distributed_executor_backend") == "ray":
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
        # [PATCH] mp executor: expose bundle GPUs explicitly since Ray sets
        # CUDA_VISIBLE_DEVICES="" for actors with num_gpus=0 (colocate mode).
        elif (
            kwargs.get("distributed_executor_backend") == "mp"
            and bundle_indices is not None
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, bundle_indices))
            loguru_logger.info(
                f"mp executor: set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}"
            )
        elif noset_visible_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(ray.get_gpu_ids()[0])

        num_gpus = kwargs.pop("num_gpus")
        if bundle_indices is not None:
            os.environ["VLLM_RAY_PER_WORKER_GPUS"] = str(num_gpus)
            os.environ["VLLM_RAY_BUNDLE_INDICES"] = ",".join(map(str, bundle_indices))
            loguru_logger.info(f"creating LLM with bundle_indices={bundle_indices}")

    vllm_engine_module.setup_envvars_for_vllm = _patched_setup_envvars


# ── 2. create_ray_wrapped_inference_engines ──────────────────────────────────
# Replaces the function to add OmegaConf DictConfig resolution and
# distributed_executor_backend override from engine_init_kwargs.
# Based on skyrl-train v0.3.0 (skyrl_train-v0.3.0).


def _patch_create_ray_wrapped_inference_engines() -> None:
    import skyrl_train.inference_engines.ray_wrapped_inference_engine as module

    def _patched_create(
        num_inference_engines: int,
        tensor_parallel_size: int,
        model_dtype: str,
        pretrain: str,
        seed: int,
        vllm_v1_disable_multiproc: bool,
        enable_prefix_caching: bool,
        enforce_eager: bool,
        expert_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        data_parallel_size: int = 1,
        shared_pg: Any = None,
        gpu_memory_utilization: Any = None,
        inference_engine_enable_sleep: bool = False,
        async_engine: bool = False,
        max_num_batched_tokens: int = 8192,
        max_num_seqs: int = 1024,
        tokenizer: Any = None,
        backend: str = "vllm",
        sleep_level: int = 2,
        enable_lora: bool = False,
        max_lora_rank: int = 64,
        max_loras: int = 1,
        fully_sharded_loras: bool = False,
        engine_init_kwargs: Dict[str, Any] = {},
        rope_scaling: Dict[str, Any] = {},
        rope_theta: float | None = None,
    ) -> List[Any]:
        import ray
        from packaging import version
        from ray.util.placement_group import (
            PlacementGroupSchedulingStrategy,
            placement_group,
        )
        from skyrl_train.inference_engines.utils import get_rendezvous_addr_port
        from skyrl_train.utils import (
            get_all_env_variables,
            get_ray_pg_ready_with_timeout,
            ray_noset_visible_devices,
        )
        from skyrl_train.utils.constants import SKYRL_RAY_PG_TIMEOUT_IN_S

        if backend == "vllm":
            import vllm
            from skyrl_train.inference_engines.vllm.vllm_engine import (
                AsyncVLLMRayActor,
                VLLMRayActor,
            )

            if "dev" not in vllm.__version__:
                assert version.parse(vllm.__version__) >= version.parse(
                    "0.8.3"
                ), "SkyRL-Train only supports vLLM >= 0.8.3"
        elif backend == "sglang":
            pass
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        inference_engine_actors = []
        noset_visible_devices = ray_noset_visible_devices(
            ray.get(get_all_env_variables.remote())
        )

        # ── BEGIN PATCH: resolve OmegaConf DictConfig ────────────────────
        if hasattr(engine_init_kwargs, "_metadata"):  # OmegaConf DictConfig
            from omegaconf import OmegaConf

            engine_init_kwargs = dict(
                OmegaConf.to_container(engine_init_kwargs, resolve=True)  # type: ignore[arg-type]
            )
        else:
            engine_init_kwargs = dict(engine_init_kwargs)

        # Allow engine_init_kwargs to override distributed_executor_backend
        # (e.g. "mp" instead of "ray" to avoid ActorDiedError on HPC).
        if "distributed_executor_backend" in engine_init_kwargs:
            distributed_executor_backend = engine_init_kwargs.pop(
                "distributed_executor_backend"
            )
        else:
            distributed_executor_backend = (
                "uni"
                if (tensor_parallel_size == 1 and pipeline_parallel_size == 1)
                else "ray"
            )
        # ── END PATCH ────────────────────────────────────────────────────

        data_parallel_backend = "mp"
        use_hybrid_engine = shared_pg is not None
        num_gpus_per_actor = int(
            tensor_parallel_size == 1 and pipeline_parallel_size == 1
        )

        if (
            use_hybrid_engine
            and tensor_parallel_size == 1
            and pipeline_parallel_size == 1
        ):
            num_gpus_per_actor = 0.2  # type: ignore[assignment]

        per_engine_gpu_count = (
            tensor_parallel_size * pipeline_parallel_size * data_parallel_size
        )
        if not use_hybrid_engine:
            bundles = [
                {"GPU": 1, "CPU": 1}
                for _ in range(num_inference_engines * per_engine_gpu_count)
            ]
            shared_pg = placement_group(bundles, strategy="PACK")
            get_ray_pg_ready_with_timeout(shared_pg, timeout=SKYRL_RAY_PG_TIMEOUT_IN_S)

        for i in range(num_inference_engines):
            base_pg_index = i * per_engine_gpu_count

            data_parallel_address, data_parallel_rpc_port = get_rendezvous_addr_port(
                shared_pg, base_pg_index
            )

            if backend == "vllm":
                if async_engine:
                    actor_class = AsyncVLLMRayActor
                else:
                    actor_class = VLLMRayActor

                lora_kwargs = {
                    "enable_lora": enable_lora,
                    "max_lora_rank": max_lora_rank,
                    "max_loras": max_loras,
                    "fully_sharded_loras": fully_sharded_loras,
                }

                rope_engine_kwargs: Dict[str, Any] = {}
                if rope_scaling:
                    rope_engine_kwargs["rope_scaling"] = rope_scaling
                    if "max_model_len" not in engine_init_kwargs:
                        rope_factor = rope_scaling.get("factor", None)
                        rope_max_pos = rope_scaling.get(
                            "original_max_position_embeddings", None
                        )
                        assert (
                            rope_factor is not None
                        ), "Please provide rope scaling `factor`"
                        assert (
                            rope_max_pos is not None
                        ), "Please provide `original_max_position_embeddings`"
                        rope_engine_kwargs["max_model_len"] = int(
                            rope_factor * rope_max_pos
                        )
                if rope_theta is not None:
                    rope_engine_kwargs["rope_theta"] = rope_theta

                for dp_rank in range(data_parallel_size):
                    tp_pp_size = tensor_parallel_size * pipeline_parallel_size
                    base_dp_pg_index = base_pg_index + dp_rank * tp_pp_size
                    dp_rank_bundles = (
                        list(range(base_dp_pg_index, base_dp_pg_index + tp_pp_size))
                        if tp_pp_size > 1
                        else None
                    )
                    dp_rank_sched = PlacementGroupSchedulingStrategy(
                        placement_group=shared_pg,
                        placement_group_capture_child_tasks=True,
                        placement_group_bundle_index=base_dp_pg_index,
                    )

                    dp_kwargs = (
                        {
                            "data_parallel_backend": data_parallel_backend,
                            "data_parallel_size": data_parallel_size,
                            "data_parallel_rank": dp_rank,
                            "data_parallel_address": data_parallel_address,
                            "data_parallel_rpc_port": data_parallel_rpc_port,
                        }
                        if data_parallel_size > 1
                        else {}
                    )

                    engine = actor_class.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        scheduling_strategy=dp_rank_sched,
                    ).remote(
                        model=pretrain,
                        enforce_eager=enforce_eager,
                        worker_extension_cls="skyrl_train.inference_engines.vllm.vllm_engine.WorkerWrap",
                        tensor_parallel_size=tensor_parallel_size,
                        pipeline_parallel_size=pipeline_parallel_size,
                        enable_expert_parallel=expert_parallel_size > 1,
                        distributed_executor_backend=distributed_executor_backend,
                        seed=seed + i * data_parallel_size + dp_rank,
                        enable_prefix_caching=enable_prefix_caching,
                        dtype=model_dtype,
                        trust_remote_code=True,
                        vllm_v1_disable_multiproc=vllm_v1_disable_multiproc,
                        gpu_memory_utilization=gpu_memory_utilization,
                        bundle_indices=dp_rank_bundles,
                        num_gpus=0.2 if use_hybrid_engine else 1,
                        enable_sleep_mode=inference_engine_enable_sleep,
                        noset_visible_devices=noset_visible_devices,
                        max_num_batched_tokens=max_num_batched_tokens,
                        max_num_seqs=max_num_seqs,
                        max_logprobs=1,
                        **dp_kwargs,
                        **engine_init_kwargs,
                        **lora_kwargs,
                        **rope_engine_kwargs,
                    )
                    inference_engine_actors.append(engine)
            elif backend == "sglang":
                bundle_indices_sg = None
                if per_engine_gpu_count > 1:
                    bundle_indices_sg = list(
                        range(i * per_engine_gpu_count, (i + 1) * per_engine_gpu_count)
                    )

                scheduling_strategy = PlacementGroupSchedulingStrategy(
                    placement_group=shared_pg,
                    placement_group_capture_child_tasks=True,
                    placement_group_bundle_index=i * per_engine_gpu_count,
                )

                @ray.remote
                def get_sglang_engine() -> Any:
                    import os as _os

                    before_cuda_visible_devices = _os.environ.get(
                        "CUDA_VISIBLE_DEVICES", ""
                    )
                    _os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                    from skyrl_train.inference_engines.sglang.sglang_engine import (
                        SGLangRayActor,
                    )

                    _os.environ["CUDA_VISIBLE_DEVICES"] = before_cuda_visible_devices

                    actor_class_sg = SGLangRayActor
                    engine_sg = actor_class_sg.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        scheduling_strategy=scheduling_strategy,
                    ).remote(
                        model_path=pretrain,
                        tp_size=tensor_parallel_size,
                        mem_fraction_static=gpu_memory_utilization,
                        random_seed=seed + i,
                        disable_radix_cache=not enable_prefix_caching,
                        dtype=model_dtype,
                        trust_remote_code=True,
                        max_prefill_tokens=max_num_batched_tokens,
                        max_running_requests=max_num_seqs,
                        mm_attention_backend="fa3",
                        attention_backend="fa3",
                        enable_memory_saver=inference_engine_enable_sleep,
                        distributed_executor_backend=distributed_executor_backend,
                        noset_visible_devices=noset_visible_devices,
                        bundle_indices=bundle_indices_sg,
                        num_gpus=0.2 if use_hybrid_engine else 1,
                        tokenizer=tokenizer,
                        **engine_init_kwargs,
                    )
                    return engine_sg

                engine = ray.get(get_sglang_engine.remote())
                inference_engine_actors.append(engine)

        engines = [
            module.RayWrappedInferenceEngine(actor_handle)
            for actor_handle in inference_engine_actors
        ]

        if inference_engine_enable_sleep:
            if backend == "vllm":
                sleep_level_val = 1 if enable_lora else sleep_level
                sleep_refs = [
                    e.inference_engine_actor.sleep.remote(level=sleep_level_val)
                    for e in engines
                ]
            elif backend == "sglang":
                assert sleep_level == 2, "SGLang always discards weights."
                sleep_refs = [e.inference_engine_actor.sleep.remote() for e in engines]
            ray.get(sleep_refs)

        return engines

    module.create_ray_wrapped_inference_engines = _patched_create
