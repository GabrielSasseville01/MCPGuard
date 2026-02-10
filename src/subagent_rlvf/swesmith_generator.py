"""SWE-smith trajectory generator for SkyRL GRPO training.

Implements `SweSmithGenerator`, a custom generator that extends SkyRL's
`SkyRLGymGenerator` to produce trajectories using minisweagent on SWE-smith
(and SWE-Bench/SWE-Gym) instances. Each trajectory is generated and evaluated
as a Ray task for scalability.

Adapted from the Mini-SWE-Agent example in SkyRL:
https://github.com/NovaSky-AI/SkyRL/tree/main/skyrl-train/examples/mini_swe_agent
"""

import asyncio
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import ray
import yaml
from loguru import logger
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_path
from minisweagent.models import get_model
from minisweagent.run.utils.save import save_traj
from omegaconf import DictConfig
from skyrl_train.config import GeneratorConfig, SkyRLGymConfig
from skyrl_train.generators.base import BatchMetadata, TrainingPhase, TrajectoryID
from skyrl_train.generators.skyrl_gym_generator import (
    GeneratorInput,
    GeneratorOutput,
    SkyRLGymGenerator,
)
from skyrl_train.generators.utils import (
    encode_messages_subset,
    get_rollout_metrics,
)
from skyrl_train.inference_engines.inference_engine_client import (
    InferenceEngineClient,
)
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend

from subagent_rlvf.swesmith_utils import evaluate_trajectory, get_sb_environment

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


class DefaultAgentWithReminder(DefaultAgent):
    """DefaultAgent subclass that appends turn-count reminders to observations."""

    def get_observation(self, response: dict) -> dict:
        """Execute the action and append a remaining-turns reminder."""
        output = self.execute_action(self.parse_action(response))
        observation = self.render_template(
            self.config.action_observation_template, output=output
        )
        remaining = self.config.step_limit - self.model.n_calls

        if remaining == 1:
            observation = (
                f"{observation}\n"
                "REMINDER: You only have 1 turn left. "
                "Please provide the final answer"
            )
        elif remaining > 1:
            observation = (
                f"{observation}\n"
                f"REMINDER: You have {remaining} turns left "
                "to arrive at the solution."
            )

        self.add_message("user", observation)
        return output


@ray.remote(num_cpus=0.01)
def init_and_run(
    instance: dict,
    litellm_model_name: str,
    sweagent_config: dict,
    generator_cfg: Union[GeneratorConfig, DictConfig],
    data_source: str,
    sampling_params: dict,
    trajectory_id: TrajectoryID,
    global_step: int,
    training_phase: TrainingPhase,
) -> Tuple[List[Dict[str, str]], int, Optional[str]]:
    """Ray task: generate a trajectory and evaluate it for one instance.

    1. Creates a minisweagent model + environment from the config.
    2. Runs the agent on the instance's problem_statement.
    3. Evaluates by applying the git patch and running the eval_script.
    4. Saves the trajectory to disk for debugging.
    5. Returns (messages, reward, error).
    """
    model_config = sweagent_config.get("model", {})
    model_config.setdefault("model_kwargs", {}).update(sampling_params)
    model = get_model(litellm_model_name, model_config)

    agent = None
    result = None
    reward = 0
    error = None
    extra_info = None

    try:
        env = get_sb_environment(sweagent_config, instance, data_source)
        agent = DefaultAgentWithReminder(model, env, **sweagent_config.get("agent", {}))
        exit_status, result = agent.run(instance["problem_statement"])
    except Exception as e:
        logger.error(
            f"Error processing instance {instance['instance_id']}: {e}",
            exc_info=True,
        )
        exit_status, result = type(e).__name__, str(e)
        error = str(e)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        # Save trajectory: step_{global_step}/{train|eval}/{instance_id}_{rep}.json
        traj_dir = (
            Path(generator_cfg.swesmith_traj_dir)
            / f"step_{global_step}"
            / training_phase
        )
        traj_dir.mkdir(parents=True, exist_ok=True)
        instance_id = instance["instance_id"]
        filename = f"{instance_id}_{trajectory_id.repetition_id}.json"
        traj_path = traj_dir / filename

        if agent is not None:
            eval_error = None
            try:
                eval_result = evaluate_trajectory(
                    instance, result, sweagent_config, data_source
                )
                reward = int(eval_result["resolved"])
                eval_error = eval_result["eval_error"]
                if eval_error:
                    error = eval_error
                    logger.debug(f"Evaluation error: {eval_error}")
            except Exception as e:
                logger.debug(f"Error during evaluation: {e}")
                logger.debug(f"Traceback: {traceback.format_exc()}")
                eval_error = str(e)
                error = str(e)

            save_traj(
                agent,
                traj_path,
                exit_status=exit_status,
                result=result,
                extra_info=extra_info,
                reward=reward,
                eval_error=eval_error,
            )

    return (agent.messages if agent is not None else [], reward, error)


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

    Generates trajectories using minisweagent in Docker/Podman containers,
    evaluates them against instance eval scripts, and returns tokenized
    outputs with loss masks for GRPO training.
    """

    def __init__(
        self,
        generator_cfg: Union[GeneratorConfig, DictConfig],
        skyrl_gym_cfg: Union[SkyRLGymConfig, DictConfig],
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
        self.base_url = (
            f"http://{self.http_server_inference_engine_client_host}"
            f":{self.http_server_inference_engine_client_port}"
        )
        self.generator_cfg = generator_cfg
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.litellm_model_name = "openai/" + self.model_name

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
        sweagent_config = yaml.safe_load(
            get_config_path(self.generator_cfg.swesmith_config_path).read_text()
        )

        # NOTE: The input `prompt` is not used directly because minisweagent
        # uses the problem_statement from the instance object.
        messages, reward, error = await init_and_run.remote(
            env_extras["instance"],
            self.litellm_model_name,
            sweagent_config,
            self.generator_cfg,
            env_extras["data_source"],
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

        # Remove trailing user messages (minisweagent appends a final git diff)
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
