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

import re
import subprocess

import hydra
import ray
from omegaconf import DictConfig, OmegaConf
from skyrl_train.dataset import PromptDataset
from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir, validate_cfg
from skyrl_train.generators.base import GeneratorInput, GeneratorOutput
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils import initialize_ray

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
            capture_output=True, text=True, timeout=5,
        ).stdout
        bound_ips = re.findall(r"inet (\d+\.\d+\.\d+\.\d+)/", addr_out)

        # IP that Ray would auto-detect (routing IP toward the internet)
        route_out = subprocess.run(
            ["ip", "route", "get", "8.8.8.8"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        routing_ips = re.findall(r"src (\d+\.\d+\.\d+\.\d+)", route_out)
        ray_detected_ip = routing_ips[0] if routing_ips else None
        print(f"Ray would auto-detect IP: {ray_detected_ip}")
        print(f"IPs bound to local interfaces: {bound_ips}")

        # Prefer non-loopback IPs that are NOT what Ray would auto-detect
        # (the auto-detected IP is the problematic NAT/external one).
        preferred = [
            ip for ip in bound_ips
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

    # Limit the plasma object store to 40 GB (default is ~30% of system RAM,
    # which is ~74 GB on a 248 GB node — far more than trajectories need and
    # leaves too little headroom for FSDP CPU-offloaded weights + optimizer state).
    # Training batch tensors for 64 sequences × 32768 tokens (sequences + attention
    # masks) can exceed 16 GB alone, so 10 GB was too small and caused Ray to spill
    # to Lustre disk, triggering Linux OOM kills. 40 GB gives comfortable headroom.
    object_store_memory = 40 * 1024**3  # 40 GB
    print(f"ray.init(_node_ip_address={node_ip!r}, object_store_memory={object_store_memory}, ...)")
    ray.init(
        _node_ip_address=node_ip,
        runtime_env={"env_vars": env_vars},
        object_store_memory=object_store_memory,
    )
    sync_registries()


class SweSmithTrainer(RayPPOTrainer):
    """Custom trainer that logs rollout metrics immediately after the generate phase.

    SWE-agent trajectories take ~1-2 hours per step because they run full Docker
    containers. Without this override, wandb only receives metrics at the very end
    of each complete training step, meaning nothing appears for hours. By logging
    after generate completes, rewards and pass@k are visible in wandb immediately.
    """

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        generator_output = await super().generate(input_batch)
        # Log rollout metrics immediately so they appear in wandb right after
        # the expensive generate phase, before the rest of the training step.
        if self.all_metrics:
            self.tracker.log(dict(self.all_metrics), step=self.global_step, commit=True)
        return generator_output


class SweSmithPPOExp(BasePPOExp):
    """SkyRL PPO experiment using the SweSmithGenerator."""

    def get_train_dataset(self):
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

    def get_eval_dataset(self):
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

    def get_trainer(self, cfg, tracker, tokenizer, train_dataset, eval_dataset, inference_engine_client, generator, colocate_pg):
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

    def get_generator(self, cfg, tokenizer, inference_engine_client):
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
def skyrl_entrypoint(cfg: DictConfig):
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
