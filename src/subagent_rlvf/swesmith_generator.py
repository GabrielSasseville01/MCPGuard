"""SWE-smith trajectory generator for SkyRL GRPO training.

Implements `SweSmithGenerator`, a custom generator that extends SkyRL's
`SkyRLGymGenerator` to produce trajectories using SWE-agent's RunSingle API
on SWE-smith (and SWE-Bench/SWE-Gym) instances. Each trajectory is generated
and evaluated as a Ray task for scalability.

This implementation uses the full SWE-agent RunSingle approach, which supports
the spawn tool for hierarchical task delegation.
"""

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ray
import yaml
from loguru import logger
from omegaconf import DictConfig
from skyrl_train.generators.base import BatchMetadata, TrainingPhase, TrajectoryID
from skyrl_train.generators.skyrl_gym_generator import (
    GeneratorInput,
    GeneratorOutput,
    SkyRLGymGenerator,
)
from skyrl_train.generators.utils import encode_messages_subset, get_rollout_metrics
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.repo import GithubRepoConfig
from sweagent.run.run_single import RunSingle, RunSingleConfig

from subagent_rlvf.swesmith_utils import _get_docker_image_name, evaluate_trajectory

# Try to import the loss mask helper from SkyRL (available in newer versions).
# If not available, we provide a local implementation below.
try:
    from skyrl_train.generators.utils import (
        get_response_ids_and_loss_mask_from_messages,
    )
except ImportError:
    get_response_ids_and_loss_mask_from_messages = None  # type: ignore[assignment]

# Number of initial messages (system + user) before the agent's response turns.
_NUM_INITIAL_MESSAGES = 2


@ray.remote(num_cpus=0.01)
def init_and_run(
    instance: dict,
    base_url: str,
    model_name: str,
    sweagent_config_path: str,
    generator_cfg: DictConfig,
    sampling_params: dict,
    trajectory_id: TrajectoryID,
    global_step: int,
    training_phase: TrainingPhase,
) -> Tuple[List[Dict[str, str]], int, Optional[str]]:
    """Ray task: generate a trajectory and evaluate it for one instance.

    1. Loads SWE-agent config from YAML, validates as RunSingleConfig.
    2. Overrides model, repo, problem_statement, and image per-instance.
    3. Sets spawn tool env vars to point to SkyRL's inference engine.
    4. Runs RunSingle and extracts messages from the .traj file.
    5. Evaluates by applying the submission patch and running eval_script.
    6. Returns (messages, reward, error).
    """
    messages: List[Dict[str, str]] = []
    reward = 0
    error: Optional[str] = None
    instance_id = instance["instance_id"]

    try:
        # ── Build RunSingleConfig ────────────────────────────────────────
        config_dict = yaml.safe_load(Path(sweagent_config_path).read_text())

        # Override model to point to SkyRL's vLLM inference engine
        model_cfg = config_dict["agent"]["model"]
        model_cfg["name"] = f"openai/{model_name}"
        model_cfg["api_base"] = base_url
        model_cfg["api_key"] = "dummy"

        # Forward SkyRL sampling params (temperature, top_p, etc.) to the
        # SWE-agent model config so the agent uses the same generation settings.
        if sampling_params:
            model_kwargs = model_cfg.setdefault("model_kwargs", {})
            model_kwargs.update(sampling_params)

        # Override Docker image for this specific instance
        config_dict["env"]["deployment"]["image"] = _get_docker_image_name(instance)

        # Inject spawn tool env vars so sub-agents also use the training engine
        env_vars = config_dict["agent"]["tools"].setdefault("env_variables", {})
        env_vars["SPAWN_MODEL_NAME"] = f"openai/{model_name}"
        env_vars["SPAWN_API_BASE"] = base_url

        # Validate and create config (same pattern as test_swesmith_sample.py)
        config = RunSingleConfig.model_validate(config_dict)

        # Override problem statement
        config.problem_statement = TextProblemStatement(
            text=instance["problem_statement"]
        )
        # problem_statement.id is a 6-char SHA256 hash of the text, used by
        # RunSingle to create the output subdirectory and name .traj/.pred files.
        ps_id = config.problem_statement.id

        # Override repository
        repo_url = f"https://github.com/{instance['repo']}"
        base_commit = instance.get("base_commit", "HEAD")
        config.env.repo = GithubRepoConfig(github_url=repo_url, base_commit=base_commit)

        # Set output directory: step_{N}/{train|eval}/{instance_id}_{rep}
        traj_dir = (
            Path(generator_cfg.swesmith_traj_dir)
            / f"step_{global_step}"
            / training_phase
        )
        traj_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir = traj_dir / f"{instance_id}_{trajectory_id.repetition_id}"

        # ── Run the agent ────────────────────────────────────────────────
        runner = RunSingle.from_config(config)
        runner.run()  # RunSingle.run() returns None; outputs are on disk

        # ── Extract messages and submission from .traj file ──────────────
        # RunSingle saves files under output_dir / ps_id / (ps_id + ".traj").
        # The .traj JSON has {"trajectory": [...], "history": [...], "info": {...}}.
        # "history" contains the full message list with role/content.
        # SWE-agent history entries have extra keys (agent, message_type,
        # thought, action, tool_calls, thinking_blocks, is_demo) that must
        # be stripped before passing to tokenizer.apply_chat_template().
        traj_file = config.output_dir / ps_id / f"{ps_id}.traj"
        traj_data: dict = {}
        if traj_file.exists():
            traj_data = json.loads(traj_file.read_text())
            raw_history = traj_data.get("history", [])
            messages = [
                {"role": m["role"], "content": m.get("content", "")}
                for m in raw_history
                if "role" in m
            ]
        else:
            logger.warning(f"Trajectory file not found: {traj_file}")

        # ── Evaluate ─────────────────────────────────────────────────────
        # The submission patch is in traj_data["info"]["submission"] (git diff).
        model_patch = traj_data.get("info", {}).get("submission")
        eval_result = evaluate_trajectory(instance, model_patch)
        reward = int(eval_result["resolved"])
        if eval_result.get("eval_error"):
            error = eval_result["eval_error"]
            logger.debug(f"Evaluation error for {instance_id}: {error}")

    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        error = str(e)

    return (messages, reward, error)


def _build_response_ids_and_loss_mask(
    messages: List[Dict[str, str]],
    tokenizer: Any,
) -> Tuple[List[int], List[int]]:
    """Build response token IDs and loss mask from multi-turn messages.

    For each message:
    - user messages: loss_mask = 0 (don't train on observations)
    - assistant messages: loss_mask = 1 for generated tokens, 0 for
      generation prompt tokens and tokens after EOS.

    Uses SkyRL's ``get_response_ids_and_loss_mask_from_messages`` when available,
    otherwise falls back to a local implementation using ``encode_messages_subset``.

    Args:
        messages: Response messages (after the initial system+user prompt).
        tokenizer: HuggingFace tokenizer with chat_template support.

    Returns:
        Tuple of (response_ids, loss_mask).
    """
    if get_response_ids_and_loss_mask_from_messages is not None:
        response_ids, loss_mask, _ = get_response_ids_and_loss_mask_from_messages(
            messages, tokenizer, assistant_logprobs=None
        )
        return response_ids, loss_mask

    # Fallback: manual construction using encode_messages_subset
    # Get the generation prompt IDs (e.g., "<|im_start|>assistant\n")
    empty_user = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}], tokenize=True
    )
    empty_user_with_gen = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        add_generation_prompt=True,
        tokenize=True,
    )
    generation_prompt_ids = empty_user_with_gen[len(empty_user) :]

    response_ids: List[int] = []
    loss_mask: List[int] = []

    for msg in messages:
        cur_token_ids = encode_messages_subset([msg], tokenizer)
        response_ids.extend(cur_token_ids)

        if msg["role"] == "user":
            loss_mask.extend([0] * len(cur_token_ids))
        elif msg["role"] == "assistant":
            # Separate generation prompt, generated tokens, and post-EOS tokens
            gen_prompt_len = len(generation_prompt_ids)
            if tokenizer.eos_token_id in cur_token_ids:
                last_eos = (
                    len(cur_token_ids)
                    - 1
                    - cur_token_ids[::-1].index(tokenizer.eos_token_id)
                )
                generated = cur_token_ids[gen_prompt_len : last_eos + 1]
                after_eos = cur_token_ids[last_eos + 1 :]
            else:
                generated = cur_token_ids[gen_prompt_len:]
                after_eos = []

            loss_mask.extend([0] * gen_prompt_len)
            loss_mask.extend([1] * len(generated))
            loss_mask.extend([0] * len(after_eos))
        else:
            raise ValueError(
                f"Expected role 'user' or 'assistant', got '{msg['role']}'"
            )

    return response_ids, loss_mask


class SweSmithGenerator(SkyRLGymGenerator):
    """Custom SkyRL generator for SWE-smith GRPO training.

    Generates trajectories using SWE-agent's RunSingle in Docker/Podman containers,
    evaluates them against instance eval scripts, and returns tokenized
    outputs with loss masks for GRPO training.
    """

    def __init__(
        self,
        generator_cfg: DictConfig,
        skyrl_gym_cfg: DictConfig,
        inference_engine_client: InferenceEngineClient,
        tokenizer: Any,
        model_name: str,
    ) -> None:
        super().__init__(
            generator_cfg,
            skyrl_gym_cfg,
            inference_engine_client,
            tokenizer,
            model_name,
        )

        self.http_server_inference_engine_client_host = generator_cfg.http_endpoint_host
        self.http_server_inference_engine_client_port = generator_cfg.http_endpoint_port
        # SWE-agent (via litellm) expects the OpenAI-compatible /v1 endpoint
        self.base_url = (
            f"http://{self.http_server_inference_engine_client_host}"
            f":{self.http_server_inference_engine_client_port}/v1"
        )
        self.generator_cfg = generator_cfg
        self.tokenizer = tokenizer
        self.model_name = model_name

        if self.generator_cfg.chat_template.name_or_path is not None:
            raise NotImplementedError(
                "SweSmithGenerator doesn't support custom chat templates"
            )

    async def _generate_single_trajectory(
        self,
        prompt: Any,
        env_extras: Dict[str, Any],
        max_tokens: int,
        max_input_length: int,
        sampling_params: Dict[str, Any],
        trajectory_id: TrajectoryID,
        batch_metadata: BatchMetadata,
    ) -> Tuple[
        Optional[List[int]],
        Optional[float],
        Optional[str],
        Optional[List[int]],
        Optional[List[int]],
        Optional[List[int]],
    ]:
        """Generate and evaluate a single trajectory via Ray.

        Returns:
            Tuple of (response_ids, reward, stop_reason, loss_mask,
                      prompt_ids, rollout_logprobs) or all-None on failure.
        """
        # NOTE: The input `prompt` is not used directly because SWE-agent's
        # RunSingle uses the problem_statement from the instance object.
        messages, reward, error = await init_and_run.remote(
            env_extras["instance"],
            self.base_url,
            self.model_name,
            self.generator_cfg.swesmith_config_path,
            self.generator_cfg,
            sampling_params,
            trajectory_id,
            batch_metadata.global_step,
            batch_metadata.training_phase,
        )

        if not len(messages):
            return None, None, None, None, None, None

        # First _NUM_INITIAL_MESSAGES messages are system + user (prompt)
        for msg in messages[:_NUM_INITIAL_MESSAGES]:
            assert msg["role"] in ("system", "user"), (
                f"Expected first {_NUM_INITIAL_MESSAGES} messages to be "
                f"system/user, got role='{msg['role']}'"
            )

        response_messages = messages[_NUM_INITIAL_MESSAGES:]

        # Remove trailing user messages (SWE-agent may append final observations)
        last_idx = len(response_messages) - 1
        while last_idx >= 0 and response_messages[last_idx]["role"] == "user":
            last_idx -= 1
        if last_idx < 0:
            raise ValueError(
                "Found no assistant messages. Ensure the environment is "
                "configured correctly and OPENAI_BASE_URL points to the "
                "SkyRL HTTP inference engine."
            )
        response_messages = response_messages[: last_idx + 1]

        # Tokenize the initial prompt
        initial_input_ids = self.tokenizer.apply_chat_template(
            messages[:_NUM_INITIAL_MESSAGES],
            add_generation_prompt=False,
            tokenize=True,
        )
        initial_prompt_length = len(initial_input_ids)

        # Build response IDs and loss mask
        response_ids, loss_mask = _build_response_ids_and_loss_mask(
            response_messages, self.tokenizer
        )

        prompt_ids = initial_input_ids
        max_response_tokens = max_tokens + max_input_length - initial_prompt_length

        stop_reason = "complete"
        if len(response_ids) > max_response_tokens:
            stop_reason = "length"

        # Truncate to maximum allowed length
        response_ids = response_ids[:max_response_tokens]
        loss_mask = loss_mask[:max_response_tokens]

        return (response_ids, reward, stop_reason, loss_mask, prompt_ids, None)

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        """Generate trajectories for the input batch.

        Launches parallel Ray tasks for each instance, collects results,
        tokenizes messages, builds loss masks, and returns GeneratorOutput.

        Args:
            input_batch: GeneratorInput with prompts, env_extras, etc.

        Returns:
            GeneratorOutput with tokenized trajectories and rewards.
        """
        prompts = input_batch["prompts"]
        env_extras = input_batch["env_extras"]
        trajectory_ids = input_batch["trajectory_ids"]
        batch_metadata = input_batch["batch_metadata"]
        max_tokens = self.generator_cfg.sampling_params.max_generate_length
        max_input_length = self.generator_cfg.max_input_length
        sampling_params = get_sampling_params_for_backend(
            self.generator_cfg.backend, self.generator_cfg.sampling_params
        )

        tasks = [
            self._generate_single_trajectory(
                prompts[i],
                env_extras[i],
                max_tokens=max_tokens,
                max_input_length=max_input_length,
                sampling_params=sampling_params,
                trajectory_id=trajectory_ids[i],
                batch_metadata=batch_metadata,
            )
            for i in range(len(prompts))
        ]

        all_outputs = await asyncio.gather(*tasks)

        # Filter out failed trajectories (None entries)
        responses = [o[0] for o in all_outputs if o[0] is not None]
        rewards = [o[1] for o in all_outputs if o[0] is not None]
        stop_reasons = [o[2] for o in all_outputs if o[0] is not None]
        loss_masks = [o[3] for o in all_outputs if o[0] is not None]
        prompt_token_ids = [o[4] for o in all_outputs if o[0] is not None]

        if not len(responses):
            raise ValueError(
                "No valid responses for this step. Generation failed for all "
                "trajectories, likely due to environment setup errors."
            )

        rollout_metrics = get_rollout_metrics(responses, rewards)

        generator_output: GeneratorOutput = {
            "prompt_token_ids": prompt_token_ids,
            "response_ids": responses,
            "rewards": rewards,
            "loss_masks": loss_masks,
            "stop_reasons": stop_reasons,
            "rollout_metrics": rollout_metrics,
            "rollout_logprobs": None,
        }

        return generator_output
