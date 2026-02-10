# Current State: SkyRL GRPO Training Integration

## Goal

Integrate SkyRL's GRPO (Group Relative Policy Optimization) training framework into this repository to train a SWE-agent on the SWE-smith dataset, modeled after the [Mini-SWE-Agent example](https://skyrl.readthedocs.io/en/latest/examples/mini_swe_agent.html).

## Environment

- **Python**: 3.12.12 (conda env: `subagent-rlvf-py312`)
- **Activation**: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate subagent-rlvf-py312 && source .venv/bin/activate`
- **PyTorch**: 2.10.0+cu128
- **skyrl-train**: 0.2.0, **skyrl-gym**: 0.1.1
- **flash-attn**: 2.8.3, **flashinfer-jit-cache**: 0.5.3+cu128
- **Container runtime**: Podman (not Docker — HPC requirement)

## Research Completed ✅

All reference code from [NovaSky-AI/SkyRL](https://github.com/NovaSky-AI/SkyRL) (commit `1a721e5`) has been retrieved and analyzed. The SkyRL API types have been inspected. The full SWE-agent `RunSingle` class has been reviewed.

## Implementation Status ✅

### 1. `SweSmithGenerator` class — `src/subagent_rlvf/swesmith_generator.py` ✅

**COMPLETED**: Extends `SkyRLGymGenerator` and implements `async generate(self, input_batch: GeneratorInput) -> GeneratorOutput`.

**Implementation**: Uses the full **SWE-agent's `RunSingle`** class (from `sweagent.run.run_single`) instead of `minisweagent`. The spawn tool bundle at `../custom_tools/spawn` can be configured via the YAML config.

**Pattern**: Each trajectory is a `@ray.remote` task that:
1. Creates SWE-agent environment + agent from a YAML config
2. Runs the agent on the instance's problem_statement
3. Evaluates by applying the git patch and running eval_script
4. Returns `(messages, reward, error)`

The generator collects results, tokenizes messages, builds loss masks, and returns `GeneratorOutput`.

### 2. Dataset preprocessing — `scripts/preprocess_swesmith.py`

Converts SWE-smith dataset to SkyRL parquet format:
```python
{"data_source": "...", "prompt": [{"role": "user", "content": problem_statement}], "env_class": "null", "instance": <full_example_dict>}
```
Use `datasets.load_dataset("SWE-bench/SWE-smith", "default")["train"]`.

### 3. SWE-agent config for training — `configs/swesmith_grpo.yaml`

Based on the Mini-SWE-Agent's `swebench.yaml`. Must include:
- `agent.system_template`, `agent.instance_template`, `agent.action_observation_template`, `agent.format_error_template`
- `agent.step_limit: 20`, `agent.cost_limit: 3.`
- `environment.cwd: "/testbed"`, `environment.timeout: 180`, `environment.environment_class: docker`, `environment.executable: podman`
- `model.model_name: ""` (filled at runtime by SkyRL)
- Tool bundles including `../custom_tools/spawn`

### 4. Training entry point — `src/subagent_rlvf/main_swesmith.py`

```python
class SweSmithPPOExp(BasePPOExp):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        return SweSmithGenerator(...)

@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg): ...

@hydra.main(config_path=config_dir, config_name="ppo_base_config", version_base=None)
def main(cfg): ...
```

### 5. Training shell script — `scripts/run_swesmith_grpo.sh`

### 6. Update `README.md` with GRPO training instructions

## SkyRL API Reference

### `GeneratorInput` (TypedDict)
```
prompts: List[List[Dict[str, str]]]       # Chat messages per instance
env_classes: List[str]                      # Environment class names
env_extras: Optional[List[Dict[str, Any]]]  # Extra env info (instance data goes here)
sampling_params: Optional[Dict[str, Any]]
trajectory_ids: Optional[List[TrajectoryID]]
batch_metadata: Optional[BatchMetadata]
```

### `GeneratorOutput` (TypedDict)
```
prompt_token_ids: List[List[int]]
response_ids: List[List[int]]
rewards: Union[List[float], List[List[float]]]
loss_masks: List[List[int]]
stop_reasons: Optional[List[str]]
rollout_metrics: Optional[Dict[str, Any]]
rollout_logprobs: Optional[List[List[float]]]
```

### `BatchMetadata`: `{global_step: int, training_phase: Literal['train', 'eval']}`
### `TrajectoryID`: `{instance_id: str, repetition_id: int}`

### `BasePPOExp` (from `skyrl_train.entrypoints.main_base`)
Override `get_generator(self, cfg, tokenizer, inference_engine_client)` to return custom generator.
`config_dir` points to `skyrl_train/config/` (contains `ppo_base_config.yaml`).

### Key utility functions (from `skyrl_train.generators.utils`)
- `get_rollout_metrics(responses, rewards)` — computes token/reward statistics
- `encode_messages_subset(messages, tokenizer)` — tokenizes message subset using fixed-base approach
- `get_sampling_params_for_backend(backend, sampling_params)` — from `skyrl_train.inference_engines.utils`

### ⚠️ `get_response_ids_and_loss_mask_from_messages` does NOT exist in installed v0.2.0
The Mini-SWE-Agent example uses it but it's from a newer/different version. You must implement tokenization + loss mask construction manually using `encode_messages_subset` or `tokenizer.apply_chat_template`.

## Key Files in This Repo

| File | Purpose |
|------|---------|
| `pyproject.toml` | Dependencies, build config. Python ==3.12. |
| `SWE-agent/sweagent/run/run_single.py` | `RunSingle` class — `from_config(RunSingleConfig)` and `run()` |
| `custom_tools/spawn/config.yaml` | Spawn tool signature: `spawn <instruction> <context_bundle> <can_spawn>` |
| `custom_tools/spawn/bin/spawn` | Spawn entry point. Env vars: `SPAWN_MODEL_NAME`, `SPAWN_API_BASE`, `SPAWN_SUBAGENT_CONFIG`, `SPAWN_DEPTH`, `SPAWN_TRACE_DIR` |
| `configs/test_run.yaml` | Existing SWE-agent config with spawn tool (reference for tool bundle config) |
| `configs/vllm_qwen.yaml` | Existing SWE-agent config without spawn |
| `src/subagent_rlvf/core.py` | Placeholder code (greet, add_numbers) — can be replaced |
| `src/subagent_rlvf/__init__.py` | Package init |

## Reference: Mini-SWE-Agent `swebench.yaml` (SWE-agent config for training)

The full YAML is at https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5d6f96303e9bb76f52fbc43c8cf0ef322f/skyrl-train/examples/mini_swe_agent/swebench.yaml

Key structure:
```yaml
agent:
  system_template: |
    # Instructions for bash-based agent with THOUGHT + single code block format
  instance_template: |
    # PR description template with {{task}} placeholder
  action_observation_template: |
    # Template with {{output.returncode}} and {{output.output}}, truncation at 10000 chars
  format_error_template: |
    # Error message when agent provides wrong format
  step_limit: 20
  cost_limit: 3.
environment:
  cwd: "/testbed"
  timeout: 180
  pull_timeout: 1200
  env: {PAGER: cat, MANPAGER: cat, LESS: -R, PIP_PROGRESS_BAR: 'off', TQDM_DISABLE: '1'}
  environment_class: docker
  executable: podman
model:
  model_name: ""  # Filled at runtime
  model_kwargs: {drop_params: true}
```

## Reference: Mini-SWE-Agent `init_and_run` Ray Task Pattern

```python
@ray.remote(num_cpus=0.01)
def init_and_run(instance, litellm_model_name, sweagent_config, generator_cfg, data_source, sampling_params, trajectory_id, global_step, training_phase):
    # 1. Create model from litellm_model_name + sampling_params
    # 2. Create environment via get_sb_environment(sweagent_config, instance, data_source)
    # 3. Create agent (DefaultAgentWithReminder) with model + env
    # 4. Run: exit_status, result = agent.run(instance["problem_statement"])
    # 5. Evaluate: result = evaluate_trajectory(instance, result, sweagent_config, data_source)
    # 6. reward = int(result["resolved"])
    # 7. Save trajectory to generator_cfg.miniswe_traj_dir
    # 8. Return (agent.messages, reward, error)
```

## Reference: Mini-SWE-Agent `evaluate_trajectory` Pattern

```python
def evaluate_trajectory(instance, model_patch, sweagent_config, data_source):
    env = get_sb_environment(sweagent_config, instance, data_source)  # fresh env
    env.execute(f"git apply <<'{delimiter}'\n{model_patch}\n{delimiter}")  # apply patch
    env.execute(f"bash <<'EOF'\n{instance['eval_script']}\nEOF", timeout=3600)  # run tests
    ret["resolved"] = obs["returncode"] == 0
    return ret
```

## Reference: `run_mini_swe_8B.sh` Key CLI Overrides

```bash
uv run -m examples.mini_swe_agent.main_mini_swe \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.policy.model.path="Qwen/Qwen3-8B" \
  trainer.placement.colocate_all=true \
  trainer.strategy=fsdp2 \
  # ... GPU/node config ...
  generator.sampling_params.max_generate_length=4096 \
  generator.max_input_length=30720 \
  generator.max_turns=20 \
  generator.backend=vllm \
  generator.n_samples_per_prompt=4 \
  +generator.miniswe_config_path="examples/mini_swe_agent/swebench.yaml" \
  +generator.miniswe_traj_dir=$MINISWE_TRAJ_DIR
```

## Implementation Notes ✅

1. **✅ RunSingle Integration**: Uses SWE-agent's `RunSingle` directly:
   - `RunSingleConfig.model_validate(config_dict)` then `RunSingle.from_config(config).run()`
   - Config in proper SWE-agent format (`env.deployment`, `agent.model`, `agent.templates`, `agent.tools`)
   - Messages extracted from `.traj` file's `"history"` key
   - Submission patch from `result.info["submission"]`

2. **✅ Spawn tool integration**: Config includes `bundles: [{path: ../custom_tools/spawn}]`.
   `SPAWN_MODEL_NAME` and `SPAWN_API_BASE` env vars are injected at runtime by `init_and_run`
   to point sub-agents to SkyRL's vLLM inference engine.

3. **✅ Evaluation**: Spins up a fresh container via Podman, applies the submission patch with
   `git apply`, and runs the instance's `eval_script`. Resolved if exit code is 0.

4. **✅ Loss mask construction**: Implemented with fallback for SkyRL v0.2.0:
   - Tries to import `get_response_ids_and_loss_mask_from_messages` from SkyRL
   - Falls back to manual implementation using `encode_messages_subset`
   - Build loss mask: 1 for assistant tokens, 0 for user/observation tokens

5. **✅ Docker image override**: Per-instance image name from `instance["image_name"]` or
   constructed from `instance_id` using SWE-bench naming convention.

## SkyRL Base Config (`ppo_base_config.yaml`) Key Defaults

Located at `.venv/lib/python3.12/site-packages/skyrl_train/config/ppo_base_config.yaml`:
- `trainer.algorithm.advantage_estimator: "grpo"`
- `trainer.strategy: fsdp2`
- `trainer.algorithm.use_kl_loss: true`, `kl_loss_coef: 0.001`
- `trainer.policy.optimizer_config.lr: 1.0e-6`
- `generator.backend`, `generator.max_turns`, `generator.batched`, etc. are configurable via CLI

## Files from Reference Implementation (URLs)

All at commit `1a721e5d6f96303e9bb76f52fbc43c8cf0ef322f`:
- Generator: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/mini_swe_generator.py
- Utils: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/mini_swe_utils.py
- Config: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/swebench.yaml
- Preprocess: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/preprocess_swegym.py
- Main: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/main_mini_swe.py
- Run script: https://raw.githubusercontent.com/NovaSky-AI/SkyRL/1a721e5/skyrl-train/examples/mini_swe_agent/run_mini_swe_8B.sh
