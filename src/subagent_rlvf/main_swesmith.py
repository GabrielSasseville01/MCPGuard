"""Training entry point for SWE-smith GRPO training with SkyRL.

Defines `SweSmithPPOExp` which extends SkyRL's `BasePPOExp` to use the
custom `SweSmithGenerator` for trajectory generation. This module is
intended to be run as ``python -m subagent_rlvf.main_swesmith`` with
Hydra CLI overrides for configuration.

Usage:
    python -m subagent_rlvf.main_swesmith \\
        data.train_data="['~/data/swesmith/train.parquet']" \\
        data.val_data="['~/data/swesmith/validation.parquet']" \\
        trainer.algorithm.advantage_estimator="grpo" \\
        trainer.policy.model.path="Qwen/Qwen3-8B" \\
        +generator.swesmith_config_path="configs/swesmith_grpo.yaml" \\
        +generator.swesmith_traj_dir="$HOME/swesmith_trajs"

See scripts/run_swesmith_grpo.sh for a complete example.
"""

# ── Set env vars that must propagate to all subprocesses ─────────────────────
import os as _os

# flashinfer-jit-cache version may not match flashinfer after vLLM upgrade;
# bypass the strict check so the engine core subprocess doesn't crash.
_os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

# ── Apply runtime patches BEFORE importing SkyRL ────────────────────────────
# Patches modify class methods on SkyRL / vLLM modules.  They must be applied
# before those modules are used to create Ray actors (ray.remote() stores a
# reference to the module-level class; the worker process reimports the module,
# so the setup hook below re-applies patches in every Ray worker process).
from subagent_rlvf.patches import apply_all as _apply_patches

_apply_patches()
# ─────────────────────────────────────────────────────────────────────────────

import re
import subprocess
from typing import Any, List, Optional

import hydra
import ray
from omegaconf import DictConfig, OmegaConf
from skyrl_train.dataset import PromptDataset
from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir, validate_cfg
from skyrl_train.generators.base import GeneratorInput, GeneratorOutput
from skyrl_train.trainer import RayPPOTrainer

from subagent_rlvf.swesmith_generator import SweSmithGenerator


def _detect_ray_node_ip() -> str:
    """Detect a Ray-compatible node IP that avoids HPC NAT/firewall issues.

    On Narval/ComputeCanada compute nodes, Ray auto-detects the external NAT
    IP (e.g. 206.12.x.x) via ``ip route get 8.8.8.8``. That IP is not
    actually bound to any local interface (it is assigned by the campus
    router), so even same-node connections time out. This function returns
    the first IP that IS actually bound to a local interface and is not
    loopback, giving preference to InfiniBand (ib0) and internal ranges
    (10.x, 172.x, 192.168.x). Falls back to 127.0.0.1 when nothing better
    is found.
    """
    try:
        # IPs actually bound to local interfaces
        addr_out = subprocess.run(
            ["ip", "-4", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        bound_ips: List[str] = re.findall(r"inet (\d+\.\d+\.\d+\.\d+)/", addr_out)

        # IP that Ray would auto-detect (routing IP toward the internet)
        route_out = subprocess.run(
            ["ip", "route", "get", "8.8.8.8"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        routing_ips = re.findall(r"src (\d+\.\d+\.\d+\.\d+)", route_out)
        ray_detected_ip = routing_ips[0] if routing_ips else None
        print(f"Ray would auto-detect IP: {ray_detected_ip}")
        print(f"IPs bound to local interfaces: {bound_ips}")

        # Prefer non-loopback IPs that are NOT what Ray would auto-detect
        # (the auto-detected IP is the problematic NAT/external one).
        preferred = [
            ip
            for ip in bound_ips
            if not ip.startswith("127.") and ip != ray_detected_ip
        ]
        if preferred:
            chosen = preferred[0]
            print(f"Using internal interface IP for Ray: {chosen}")
            return chosen

        # If all non-loopback IPs are the problematic one, fall back to loopback
        print("No better IP found; falling back to 127.0.0.1 for Ray")
    except Exception as exc:
        print(f"IP detection failed ({exc}); falling back to 127.0.0.1 for Ray")

    return "127.0.0.1"


def _initialize_ray_hpc(cfg: DictConfig) -> None:
    """Initialize Ray with an HPC-safe node IP.

    Replaces the skyrl ``initialize_ray`` call. Detects the actual bound
    interface IP so Ray does not try to use a NAT/external IP that may be
    unreachable even from the same node.

    IMPORTANT: We must set RAY_NODE_IP_ADDRESS *before* calling
    prepare_runtime_environment(), because that function internally calls
    ray.init() via peer_access_supported(). Without the env var, that
    internal ray.init() auto-detects the NAT IP (206.12.x.x), causing the
    GCS server to crash with "Resource temporarily unavailable" because the
    IP is not bound to any local interface.
    """
    import glob
    import os
    import shutil
    import time

    from skyrl_train.utils.ppo_utils import sync_registries
    from skyrl_train.utils.utils import prepare_runtime_environment

    # Clean up any stale Ray session directories from previous (crashed) runs.
    # Stale GCS socket files or log dirs can cause the new GCS to fail on startup.
    tmpdir = os.environ.get("TMPDIR", "/tmp")
    ray_tmp = os.path.join(tmpdir, "ray")
    for session_dir in glob.glob(os.path.join(ray_tmp, "session_*")):
        try:
            shutil.rmtree(session_dir, ignore_errors=True)
            print(f"Cleaned up stale Ray session dir: {session_dir}")
        except Exception as exc:
            print(f"Warning: could not clean {session_dir}: {exc}")

    # Detect real interface IP and export it BEFORE prepare_runtime_environment
    # so the internal ray.init() inside peer_access_supported() also uses it.
    # peer_access_supported() is now wrapped in try/except so a GCS crash there
    # will not abort the script; it returns True (H100s always support P2P).
    node_ip = _detect_ray_node_ip()
    os.environ["RAY_NODE_IP_ADDRESS"] = node_ip
    print(f"Set RAY_NODE_IP_ADDRESS={node_ip!r} (overrides auto-detection)")

    env_vars = prepare_runtime_environment(cfg)

    # Give the OS a moment to release any sockets/shm from the failed GCS attempt
    # inside peer_access_supported() before we start our own GCS.
    time.sleep(2)

    # Limit the plasma object store to avoid OOM on nodes with limited RAM.
    # Context: default is ~30% of system RAM (e.g. ~74 GB on a 248 GB Narval node,
    # or ~38 GB on a 128 GB Fir node). That leaves too little headroom for FSDP
    # CPU-side model loading.
    #
    # Memory budget for 128 GB Fir nodes (colocate_all=True, LoRA):
    #   With colocate_all=True, ref and policy models initialize SEQUENTIALLY.
    #
    #   For Qwen3-4B (4B params):
    #     - 4 policy workers × 16 GB (fp32 full model before FSDP shard) = 64 GB
    #     - 4 ref workers × 2 GB (FSDP shard on CPU after offload)        =  8 GB
    #     - OS + Python process overhead                                   = 32 GB
    #     - Plasma store reservation                                       = 10 GB
    #     Total peak                                                       ≈ 114 GB ✓
    #
    #   For 7B models (e.g. SWE-agent-LM-7B): 7B model is ~1.75× larger.
    #     Additionally, generation phase launches 32 concurrent trajectory workers
    #     (train_batch_size=16 × n_samples_per_prompt=2 = 32 workers @ ~500 MB each
    #     = ~16 GB extra). Reduce plasma store to 5 GB to stay within 128 GB.
    #     - 4 policy workers × 28 GB (fp32 full 7B model)                 = 112 GB
    #     NOTE: If FSDP uses meta/streaming init, actual peak is much lower.
    #     If OOM persists during init, consider reducing object_store_memory further.
    #
    # Spillage policy:
    #   On Fir nodes, localscratch SSD absorbs Ray spillage safely (fast NVMe,
    #   no inode quota). Ray is configured below to spill to localscratch.
    #
    # On 248 GB Narval nodes: increase to 40 GB if returning to Narval.
    object_store_memory = 5 * 1024**3  # 5 GB (reduced from 10 GB for 7B models)

    # Direct Ray spillage to localscratch SSD (node-local NVMe, no inode/quota issue)
    # rather than the default /tmp (RAM-backed tmpfs) or $SCRATCH (Lustre NFS).
    # On Fir, localscratch is at /localscratch/$USER.$SLURM_JOB_ID.0
    import os as _os

    _user = _os.environ.get("USER", "")
    _job_id = _os.environ.get("SLURM_JOB_ID", "")
    _localscratch = f"/localscratch/{_user}.{_job_id}.0"
    _ray_tmp = (
        f"{_localscratch}/ray-tmp"
        if _os.path.isdir(_localscratch)
        else f"/tmp/{_user}/ray-tmp"
    )
    _os.makedirs(_ray_tmp, exist_ok=True)
    print(f"Ray spill/temp dir: {_ray_tmp!r}")

    print(
        f"ray.init(_node_ip_address={node_ip!r}, object_store_memory={object_store_memory}, _temp_dir={_ray_tmp!r}, ...)"
    )
    ray.init(
        _node_ip_address=node_ip,
        runtime_env={
            "env_vars": env_vars,
        },
        object_store_memory=object_store_memory,
        _temp_dir=_ray_tmp,
    )
    sync_registries()


class SweSmithTrainer(RayPPOTrainer):
    """Custom trainer that logs rollout metrics immediately after the generate phase.

    SWE-agent trajectories take ~1-2 hours per step because they run full Docker
    containers. Without this override, wandb only receives metrics at the very end
    of each complete training step, meaning nothing appears for hours. By logging
    after generate completes, rewards and pass@k are visible in wandb immediately.
    """

    _wandb_metrics_defined = False

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        generator_output = await super().generate(input_batch)

        # On first call, tell WandB to use global_step as x-axis for all
        # metrics.  This prevents data loss on resume: WandB's internal _step
        # counter may exceed the checkpoint's global_step, causing re-logged
        # steps to be silently dropped as "non-monotonic".
        if not SweSmithTrainer._wandb_metrics_defined:
            try:
                import wandb

                wandb.define_metric("global_step")
                wandb.define_metric("*", step_metric="global_step")
                SweSmithTrainer._wandb_metrics_defined = True
            except Exception:
                pass

        # Log rollout metrics immediately so they appear in wandb right after
        # the expensive generate phase, before the rest of the training step.
        if self.all_metrics:
            metrics = dict(self.all_metrics)
            metrics["global_step"] = self.global_step
            self.tracker.log(metrics, step=self.global_step, commit=True)

        # Log example patches and trajectories as a wandb Table for qualitative review.
        # The generator stores _pending_examples (list of traj_metadata dicts) each batch.
        generator = self.generator
        if hasattr(generator, "_pending_examples") and generator._pending_examples:
            try:
                import wandb

                examples = generator._pending_examples
                table = wandb.Table(
                    columns=[
                        "instance_id",
                        "reward",
                        "r_robust",
                        "r_perf",
                        "n_violations",
                        "resolved",
                        "f2p_passed",
                        "f2p_total",
                        "n_turns",
                        "n_edits",
                        "diff_lines",
                        "n_files",
                        "exit_status",
                        "patch",
                        "trajectory",
                    ]
                )
                for m in examples:
                    exit_status = (
                        "context_exceeded"
                        if m["context_exceeded"]
                        else (
                            "hit_limit"
                            if m["hit_turn_limit"]
                            else "submitted" if m["has_submission"] else "no_output"
                        )
                    )
                    rc = m.get("reward_components", {})
                    table.add_data(
                        m["instance_id"],
                        round(m["final_reward"], 4),
                        rc.get("r_robust", 1.0),
                        round(rc.get("r_perf", 0.0), 4),
                        m.get("n_violations", 0),
                        m["resolved"],
                        m["f2p_passed"],
                        m["f2p_total"],
                        m["n_turns"],
                        m["n_edits"],
                        m["diff_lines"],
                        m["n_files"],
                        exit_status,
                        m.get("model_patch", "")[:3000],  # truncate large patches
                        m.get("trajectory_summary", "")[:3000],
                    )
                wandb.log(
                    {"generate/trajectories": table},
                    step=self.global_step,
                )
            except Exception as e:
                from loguru import logger as _logger

                _logger.warning(f"Failed to log wandb trajectory table: {e}")
            finally:
                generator._pending_examples = None

        return generator_output

    async def eval(self) -> Any:
        """Override to skip eval batches where all trajectories fail (0/N valid).

        The default evaluate() crashes when generate() raises ValueError because
        all N trajectories timed out (vLLM overwhelmed or Docker images unavailable).
        We catch per-batch failures and skip them so a partially completed eval
        still yields useful metrics rather than crashing the entire training run.
        """
        from loguru import logger as _logger
        from skyrl_train.generators.utils import (
            concatenate_generator_outputs,
            get_metrics_from_generator_output,
            prepare_generator_input,
        )
        from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
        from skyrl_train.utils.trainer_utils import (
            calculate_per_dataset_metrics,
            validate_generator_output,
        )
        from tqdm import tqdm

        generator_outputs = []
        concat_all_envs: list = []
        concat_env_extras: list = []
        concat_uids: list = []
        sampling_params = self.cfg.generator.eval_sampling_params
        n_skipped = 0
        # Abort eval early after this many consecutive failed batches to avoid
        # spending hours waiting for 900-second trajectory timeouts when vLLM is
        # overwhelmed.  The first few successful batches still provide useful metrics.
        _MAX_CONSECUTIVE_FAILURES = 3
        consecutive_failures = 0

        pbar = tqdm(
            total=len(self.eval_dataloader),
            initial=0,
            desc="Evaluation Progress",
        )
        for _, prompts in enumerate(self.eval_dataloader):
            pbar.update(1)
            generator_input, uids = prepare_generator_input(
                prompts,
                self.cfg.generator.eval_n_samples_per_prompt,
                get_sampling_params_for_backend(
                    self.cfg.generator.backend, sampling_params
                ),
                self.cfg.environment.env_class,
                "eval",
                self.global_step,
            )
            try:
                generator_output = await self.generator.generate(generator_input)
                validate_generator_output(
                    len(generator_input["prompts"]), generator_output
                )
                generator_outputs.append(generator_output)
                concat_all_envs.extend(generator_input["env_classes"])
                concat_env_extras.extend(generator_input["env_extras"])
                concat_uids.extend(uids)
                consecutive_failures = 0  # reset on success
            except (ValueError, RuntimeError) as exc:
                _logger.warning(f"Eval batch skipped — all trajectories failed: {exc}")
                n_skipped += 1
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    _logger.warning(
                        f"Aborting eval early after {consecutive_failures} consecutive "
                        "failed batches (vLLM likely overwhelmed). "
                        f"Completed {len(generator_outputs)} batches so far."
                    )
                    break
                continue

        if not generator_outputs:
            _logger.warning(
                f"All {n_skipped} eval batches failed. Returning empty eval metrics."
            )
            return {}

        if n_skipped:
            _logger.warning(
                f"Skipped {n_skipped}/{n_skipped + len(generator_outputs)} eval "
                "batches due to all trajectories failing."
            )

        concat_generator_outputs = concatenate_generator_outputs(generator_outputs)
        concat_data_sources = [
            env_extra.get("data_source") for env_extra in concat_env_extras
        ]
        vis = self.tokenizer.decode(concat_generator_outputs["response_ids"][0])
        _logger.info(f"Eval output example: {vis}")

        eval_metrics = calculate_per_dataset_metrics(
            concat_generator_outputs,
            concat_uids,
            concat_data_sources,
            self.cfg.generator.eval_n_samples_per_prompt,
        )
        overall_avg_score, overall_pass_at_n = get_metrics_from_generator_output(
            concat_generator_outputs, concat_uids
        )
        eval_metrics.update(
            {
                "eval/all/avg_score": overall_avg_score,
                f"eval/all/pass_at_{self.cfg.generator.eval_n_samples_per_prompt}": overall_pass_at_n,
                "eval/skipped_batches": n_skipped,
            }
        )
        return eval_metrics


class SweSmithPPOExp(BasePPOExp):
    """SkyRL PPO experiment using the SweSmithGenerator."""

    def get_train_dataset(self) -> PromptDataset:
        """Initialize training dataset with reduced num_workers to avoid multiprocessing overhead.

        Returns:
            PromptDataset: The training dataset.
        """
        prompts_dataset = PromptDataset(
            datasets=self.cfg.data.train_data,
            tokenizer=self.tokenizer,
            max_prompt_length=self.cfg.trainer.max_prompt_length,
            num_workers=1,  # Reduced from 8 to avoid multiprocessing overhead
        )
        assert (
            len(prompts_dataset) >= self.cfg.trainer.train_batch_size
        ), f"dataset should be atleast as large as `train_batch_size` {self.cfg.trainer.train_batch_size}, got size {len(prompts_dataset)}"
        return prompts_dataset

    def get_eval_dataset(self) -> Optional[PromptDataset]:
        """Initialize evaluation dataset with reduced num_workers to avoid multiprocessing overhead.

        Returns:
            PromptDataset: The evaluation dataset.
        """
        if self.cfg.trainer.eval_interval > 0 and self.cfg.data.val_data:
            prompts_dataset = PromptDataset(
                datasets=self.cfg.data.val_data,
                tokenizer=self.tokenizer,
                max_prompt_length=self.cfg.trainer.max_prompt_length,
                num_workers=1,  # Reduced from 8 to avoid multiprocessing overhead
            )
            return prompts_dataset
        return None

    def get_trainer(
        self,
        cfg: Any,
        tracker: Any,
        tokenizer: Any,
        train_dataset: Any,
        eval_dataset: Any,
        inference_engine_client: Any,
        generator: Any,
        colocate_pg: Any,
    ) -> SweSmithTrainer:
        """Create and return a SweSmithTrainer instance.

        Returns:
            SweSmithTrainer: Custom trainer with intermediate wandb logging after generate.
        """
        return SweSmithTrainer(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )

    def get_generator(
        self, cfg: Any, tokenizer: Any, inference_engine_client: Any
    ) -> SweSmithGenerator:
        """Create and return a SweSmithGenerator instance.

        Args:
            cfg: Hydra config (with cfg.generator and cfg.trainer).
            tokenizer: HuggingFace tokenizer for the policy model.
            inference_engine_client: SkyRL inference engine client.

        Returns:
            SweSmithGenerator configured for SWE-smith GRPO training.
        """
        generator = SweSmithGenerator(
            generator_cfg=cfg.generator,
            skyrl_gym_cfg=OmegaConf.create({"max_env_workers": 0}),
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            model_name=self.cfg.trainer.policy.model.path,
        )
        return generator


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: DictConfig) -> None:
    """Ray remote function to run the training loop off the head node."""
    exp = SweSmithPPOExp(cfg)
    exp.run()


@hydra.main(config_path=config_dir, config_name="ppo_base_config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Hydra entry point for SWE-smith GRPO training."""
    validate_cfg(cfg)
    _initialize_ray_hpc(cfg)  # HPC-safe: detects actual bound interface IP
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
