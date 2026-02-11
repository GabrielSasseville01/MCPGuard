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

import hydra
import ray
from omegaconf import DictConfig, OmegaConf
from skyrl_train.dataset import PromptDataset
from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir, validate_cfg
from skyrl_train.utils import initialize_ray

from subagent_rlvf.swesmith_generator import SweSmithGenerator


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
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
