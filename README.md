# Hierarchical Sub-Agent Delegation for SWE-agent with RLVF

A research project implementing hierarchical task delegation for [SWE-agent](https://github.com/SWE-agent/SWE-agent), where AI agents can spawn sub-agents to handle subtasks independently. This enables more complex problem-solving through task decomposition and parallel exploration of solution approaches.

The project uses **Reinforcement Learning from Verifier Feedback (RLVF)** to train agents to effectively delegate tasks and combines this with the [SWE-smith dataset](https://huggingface.co/datasets/SWE-bench/SWE-smith) (52k real-world software engineering tasks) for evaluation.

## Key Features

- � **Hierarchical Sub-Agent Spawning**: Custom `spawn` tool bundle that allows agents to delegate subtasks to independent sub-agents
- 🛠️ **SWE-agent Integration**: Full integration with SWE-agent's tool system and execution environment
- 📊 **SWE-smith Dataset Support**: Evaluation on 52k real-world software engineering tasks
- 🤖 **RLVF Training**: Reinforcement learning from verifier feedback for improved task delegation
- 🚀 **Local vLLM Inference**: Support for local model serving with function calling (Qwen, Llama, etc.)
- �️ **HPC Cluster Support**: Slurm-based distributed execution on compute clusters (tested on Mila cluster)
- 🐳 **Podman/Docker Containerization**: Isolated execution environments with rootless container support
- 🔒 **Recursion Safety**: Built-in depth limits and permission controls to prevent runaway spawning
- 📈 **Comprehensive Metrics**: Token usage, tool calls, spawn depth, and execution time tracking

## Installation

### Prerequisites

- Python 3.12 or higher
- [UV package manager](https://github.com/astral-sh/uv) (recommended)
- Git
- [SWE-agent](https://github.com/SWE-agent/SWE-agent) (cloned locally, required dependency)
- [vLLM](https://github.com/vllm-project/vllm) (for local LLM inference)
- [Podman](https://podman.io/) or Docker (for containerized execution)
- CUDA 12.1+ (optional, for GPU acceleration)
- Slurm (optional, for HPC cluster execution)

### Using UV (Recommended)

```bash
# 1. Clone the SWE-agent repository (required dependency)
git clone https://github.com/SWE-agent/SWE-agent.git

# 2. Install UV if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Create a virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 4. Install vLLM (automatically detects GPU/CPU)
uv pip install vllm --torch-backend=auto

# 5. Install the project with development dependencies
uv pip install -e ".[dev]"

# Or install with all dependencies (including ML libraries)
uv pip install -e ".[all]"
```

### Using pip

```bash
# 1. Clone the SWE-agent repository (required dependency)
git clone https://github.com/SWE-agent/SWE-agent.git

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install vLLM (automatically detects GPU/CPU)
pip install vllm --torch-backend=auto

# 4. Install the project
pip install -e ".[dev]"
```

## Environment Setup

### GitHub Token Configuration (Required)

Before running SWE-agent, you need to set up a GitHub token to avoid API rate limits and enable fetching GitHub issues.

#### Why You Need It

The GitHub token is required for:
- Fetching GitHub issues (problem statements)
- Cloning private repositories
- Avoiding GitHub API rate limits (60 requests/hour without token, 5000 with token)

#### How to Set It Up

1. **Create a GitHub Personal Access Token**:
   - Go to https://github.com/settings/tokens
   - Click "Generate new token" → "Generate new token (classic)"
   - Give it a name (e.g., "SWE-agent on Mila")
   - Select scopes:
     - ✅ `repo` (for private repositories)
     - ✅ `public_repo` (for public repositories)
   - Click "Generate token"
   - **Copy the token** (you won't be able to see it again!)

2. **Create a `.env` file** in the project root:

```bash
# Create .env file with your GitHub token
echo "GITHUB_TOKEN=ghp_your_token_here" > .env
```

Replace `ghp_your_token_here` with your actual token.

3. **Verify the setup**:

```bash
# Check that the .env file exists
cat .env

# Should show:
# GITHUB_TOKEN=ghp_...
```

#### How It Works

1. **SLURM Script** (`scripts/serve_vllm.slurm`):
   - Changes to the project directory
   - Loads the `.env` file and exports variables
   - Verifies `GITHUB_TOKEN` is set

2. **SWE-agent**:
   - Automatically loads `.env` files from the current directory or repo root
   - Uses the token when fetching GitHub issues

#### Security Notes

⚠️ **Important**:
- Never commit the `.env` file to git (it's already in `.gitignore`)
- Keep your tokens private

#### Troubleshooting

**Problem: "No .env file found"**

```bash
# Check if file exists
ls -la .env

# If not, create it
echo "GITHUB_TOKEN=your_token_here" > .env
```

**Problem: "Empty problem statement" or "Blank message"**

This usually means the GitHub token isn't working. Test your token:

```bash
# Test GitHub API access
curl -H "Authorization: token YOUR_TOKEN" \
  https://api.github.com/repos/SWE-agent/test-repo/issues/1

# Should return JSON with issue title and body
```

**Problem: SLURM script shows "GITHUB_TOKEN is set: no"**

Check that:
- The `.env` file exists in the project root
- The file contains `GITHUB_TOKEN=your_token`
- There are no extra spaces or quotes around the token

## Project Structure

```
subagent-rlvf/
├── pyproject.toml                    # Project configuration and dependencies
├── Makefile                          # Development task automation
├── README.md                         # This file
├── .env                              # Environment variables (GitHub token, API keys)
├── .gitignore                        # Git ignore patterns
├── .github/
│   └── workflows/
│       └── lint.yml                  # CI/CD linting workflow
├── .config/
│   └── containers/
│       ├── storage.conf              # Podman storage configuration
│       └── containers.conf           # Podman container configuration
├── SWE-agent/                        # SWE-agent repository (git submodule/clone)
│   ├── sweagent/                     # SWE-agent core package
│   └── tools/
│       ├── spawn/                    # ⭐ Custom spawn tool bundle
│       │   ├── config.yaml           # Tool signature and arguments
│       │   ├── install.sh            # Setup script
│       │   ├── bin/
│       │   │   └── spawn             # Executable spawn command
│       │   └── lib/
│       │       ├── __init__.py       # Package initialization
│       │       └── spawn_agent.py    # Core spawn logic (535 lines)
│       ├── registry/                 # Registry and state management
│       ├── edit_anthropic/           # File editing tools
│       └── review_on_submit_m/       # Submission review tools
├── configs/
│   ├── swesmith_grpo.yaml            # ⭐ SWE-agent config for GRPO training
│   ├── litellm_models.json           # LiteLLM model registry for cost tracking
│   ├── test_run.yaml                 # Test configuration with spawn tool
│   └── vllm_qwen.yaml                # vLLM + Qwen model configuration
├── scripts/
│   ├── run_swesmith_grpo.slurm       # ⭐ SLURM job: crash-retry loop, image loading
│   ├── run_swesmith_grpo.sh          # ⭐ GRPO training launch (Hydra overrides)
│   ├── preprocess_swesmith.py        # ⭐ Dataset preprocessing to SkyRL format
│   ├── prepull_to_tars.slurm         # ⭐ Prepull training images → tar files (run once)
│   ├── prepull_swebench_tars.slurm   # ⭐ Prepull eval images → tar files (run once)
│   ├── cache_repos.py                # Pre-clone GitHub repos to avoid training timeouts
│   ├── warm_repo_cache.py            # Warm repo cache for training instances
│   ├── serve_vllm.slurm              # Slurm script for vLLM server
│   ├── test_swesmith.slurm           # Slurm script for SWE-smith testing
│   └── test_swesmith_sample.py       # SWE-smith sample runner
├── src/
│   └── subagent_rlvf/
│       ├── __init__.py              # Package initialization
│       ├── core.py                  # Core utility functions
│       ├── swesmith_generator.py    # ⭐ SweSmithGenerator for SkyRL GRPO
│       ├── swesmith_utils.py        # ⭐ Environment setup & evaluation utils
│       └── main_swesmith.py         # ⭐ Training entry point (SweSmithPPOExp)
├── tests/
│   ├── __init__.py                   # Test package initialization
│   └── test_core.py                  # Unit tests
└── trajectories/                     # Agent execution trajectories
    └── test_runs/                    # Test run outputs
```

## Usage

### The Spawn Tool

The `spawn` tool enables hierarchical task delegation. Agents can spawn sub-agents to handle subtasks independently:

```yaml
# In SWE-agent configuration (configs/test_run.yaml)
agent:
  tools:
    bundles:
      - path: tools/spawn  # Enable hierarchical delegation
```

**Tool Signature:**
```
spawn <instruction> <context_bundle> <can_spawn>
```

**Arguments:**
- `instruction` (string): Natural language description of the subtask
- `context_bundle` (JSON object): Context with issue_text, file_paths, code_snippets, stack_trace, test_output, failing_tests, state_summary
- `can_spawn` (boolean): Whether the sub-agent can recursively spawn (set to `false` to prevent infinite recursion)

**Example Usage (from agent):**
```bash
# Spawn a sub-agent to analyze a specific file
spawn "Analyze the authentication logic in auth.py and identify potential security issues" \
  '{"issue_text": "Users report unauthorized access", "file_paths": ["src/auth.py"], "code_snippets": ["def authenticate(user, password): ..."]}' \
  false
```

**Safety Features:**
- Maximum recursion depth: 5 levels
- Explicit `can_spawn` permission control
- Timeout: 300 seconds (configurable)
- Comprehensive error handling

### Running SWE-Agent with Spawn Tool

A simple test case is provided to verify the Podman setup and SWE-agent functionality.

**Prerequisites**: Make sure you've created the `.env` file with your GitHub token (see [Environment Setup](#environment-setup) above).

```bash
# Submit the test job to SLURM
sbatch scripts/serve_vllm.slurm

# Check job status
squeue -u $USER

# View the output (replace JOBID with your actual job ID)
tail -f logs/install-JOBID.out
```

The test case:
- **Repository**: [SWE-agent/test-repo](https://github.com/SWE-agent/test-repo) - Public test repository
- **Problem**: [Issue #1](https://github.com/SWE-agent/test-repo/issues/1) - Simple syntax error in calculator
- **Expected**: The agent should identify and fix the syntax error
- **Config**: `configs/test_run.yaml` - Uses GitHub repository and issue

You can also run SWE-agent on your own repositories:

```bash
# For a GitHub issue
python -m sweagent.run.run_single \
    --config configs/vllm_qwen.yaml \
    --env.repo.github_url=https://github.com/owner/repo \
    --problem_statement.github_url=https://github.com/owner/repo/issues/123

# For a local repository with a custom problem
python -m sweagent.run.run_single \
    --config configs/vllm_qwen.yaml \
    --env.repo.path=/path/to/repo \
    --problem_statement.text="Fix the bug in the login function"
```

### Running on SWE-smith Dataset

The project includes integration with the [SWE-smith dataset](https://huggingface.co/datasets/SWE-bench/SWE-smith) (52k real-world software engineering tasks) for evaluating hierarchical delegation:

```bash
# Install the datasets library
uv pip install datasets

# Run on a single sample from the dataset
sbatch scripts/test_swesmith.slurm 0  # Test sample at index 0

# Or run locally
python scripts/test_swesmith_sample.py --index 0 --config configs/test_run.yaml
```

The spawn tool enables agents to:
- **Decompose complex tasks** into manageable subtasks
- **Parallel exploration** of different solution approaches
- **Specialized analysis** by delegating to focused sub-agents
- **Iterative refinement** through multiple delegation levels

### GRPO Training on SWE-smith with SkyRL

This project integrates [SkyRL](https://github.com/NovaSky-AI/SkyRL)'s GRPO (Group Relative Policy Optimization) framework to train a SWE-agent on the SWE-smith dataset using a SLURM HPC cluster.

**Architecture**: Each training step generates trajectories as Ray tasks using SWE-agent's `RunSingle` API in Podman containers, evaluates them against instance eval scripts, and feeds the rewards back into GRPO for policy optimization. Training uses FSDP2 ZeRO3 for the policy model colocated with a vLLM inference engine on the same GPUs.

**Current configuration**: Qwen3-4B-Instruct with LoRA (rank=64) on 1 node × 4× H100 80GB, tensor parallel size 4.

---

#### Step 0: One-Time Setup

##### 0a. Preprocess the dataset

```bash
python scripts/preprocess_swesmith.py --output_dir $SCRATCH/swesmith
```

Creates `train.parquet` (41k instances, 151 unique images) and `validation.parquet` (500 SWE-bench Verified instances) in the output directory. Only needs to run once.

##### 0b. Log in to Docker Hub

The training job pulls ~700 container images. Docker Hub rate-limits unauthenticated pulls to 100/6h per IP; authenticated accounts get 200/6h. Log in once and the credentials are stored persistently:

```bash
podman login docker.io
# Enter your Docker Hub username and password when prompted.
# Credentials are saved to ~/.config/containers/auth.json.
```

##### 0c. Pre-pull Docker images to tar files

Each training step runs SWE-smith instances in isolated containers. All required images must be pre-pulled to avoid Docker Hub rate limits during training. There are two image sets:

**Training images** (`jyangballin/swesmith.*`, 222 images, ~546 GB total):

```bash
# Generate the image list from the training parquet
source .venv/bin/activate
python3 -c "
import pandas as pd
train = pd.read_parquet('$SCRATCH/swesmith/train.parquet')
with open('$SCRATCH/image-tars-list.txt', 'w') as f:
    for img in sorted(train['image_name'].unique()):
        prefix = 'docker.io/'
        f.write((img[len(prefix):] if img.startswith(prefix) else img) + '\n')
print('Wrote image list to \$SCRATCH/image-tars-list.txt')
"

# Submit prepull job (~2-3 hours, 8 parallel workers on a CPU node)
sbatch scripts/prepull_to_tars.slurm
```

**Eval images** (`swebench/sweb.eval.*`, 500 images, ~1–1.5 TB estimated):

```bash
# Generate the image list
source .venv/bin/activate
python3 -c "
import pandas as pd
val = pd.read_parquet('$SCRATCH/swesmith/validation.parquet')
with open('$SCRATCH/swebench_eval_images.txt', 'w') as f:
    for _, row in val.iterrows():
        iid = row['instance_id'].replace('__', '_1776_')
        f.write(f'swebench/sweb.eval.x86_64.{iid}\n'.lower())
print('Wrote eval image list to \$SCRATCH/swebench_eval_images.txt')
"

# Submit prepull job (~8-12 hours, 8 parallel workers)
sbatch scripts/prepull_swebench_tars.slurm
```

Both jobs save `.tar` files to `$SCRATCH/image-tars/`. The SLURM training script loads all tars from this directory at startup using 8 parallel workers (~15-20 min for 700 tars).

**Note**: Pre-pulling is only needed once per scratch filesystem. If you lose scratch (or switch clusters), repeat this step.

---

#### Step 1: Submit the Training Job

```bash
sbatch scripts/run_swesmith_grpo.slurm
```

The SLURM script handles the full lifecycle: loading image tars, configuring Podman, activating the venv, and running the training loop with automatic crash recovery.

**Recommended SLURM settings** (set in `run_swesmith_grpo.slurm`):

| Setting | Value | Notes |
|---------|-------|-------|
| `--time` | `23:59:00` | Just under 24h (b5 backfill tier) |
| `--gres` | `gpu:h100:4` | 4× H100 80GB |
| `--mem` | `128G` | System RAM for Ray workers |
| `--cpus-per-task` | `16` | CPU parallelism for trajectory workers |

**Key training hyperparameters** (set in `run_swesmith_grpo.sh`):

| Parameter | Value | Notes |
|-----------|-------|-------|
| `trainer.policy.model.lora.rank` | 64 | LoRA rank; increase for more capacity |
| `generator.gpu_memory_utilization` | 0.5 | Reduced from default 0.85 for LoRA colocated training |
| `trainer.ckpt_interval` | 1 | Save checkpoint every step |
| `trainer.eval_before_train` | false | Skip eval on crash restarts (saves ~12 min/restart) |
| `trainer.eval_interval` | 5 | Run SWE-bench Verified eval every 5 steps |
| `trainer.max_ckpts_to_keep` | -1 | No in-training cleanup (see note below) |

---

#### Step 2: Monitor Training

```bash
# Check job status
squeue -u $USER

# Tail training output
tail -f logs/swesmith-grpo-<JOB_ID>.out

# Check saved checkpoints
ls $SCRATCH/ckpts/swesmith_grpo_1gpu_lora/

# WandB dashboard: https://wandb.ai/<entity>/swesmith_grpo
# Run ID is persisted across SLURM job restarts in:
#   $SCRATCH/ckpts/swesmith_grpo_1gpu_lora/wandb_run_id.txt
```

---

#### Time Estimates

| Phase | Duration | Notes |
|-------|----------|-------|
| Job startup (image loading) | ~15–20 min | 700 tars loaded in parallel from `$SCRATCH/image-tars/` |
| Model initialization (vLLM + FSDP) | ~8 min | First run only; faster on resume |
| Per-step: trajectory generation | ~15 min | 900s timeout, 64 trajectories (16 prompts × 4 samples) |
| Per-step: training update | ~1 min | FSDP2 backward + optimizer step |
| Per-step: checkpoint save | ~1 min | LoRA shards written to Lustre |
| **Per-step total** | **~17 min** | Wall-clock per completed step |
| Crash restart overhead | ~12 min | vLLM+FSDP reload, image re-load skipped |
| **Effective cycle time** | **~29 min/step** | Including crash/restart |

With a 24h wallclock and ~60 min startup, expect roughly **40–45 training steps** per SLURM job.

---

#### Crash Recovery

The training job crashes after most steps due to a vLLM `EngineDeadError` (CUDA illegal memory access in vLLM's EngineCore during sleep mode + LoRA weight sync). **This is expected and handled automatically**: the SLURM retry loop restarts training from the latest checkpoint. Each step is checkpointed before the crash, so no training progress is lost.

The SLURM script automatically:
1. Catches non-zero exit codes and restarts with `trainer.resume_mode=latest`
2. Prunes old checkpoints (keeps latest 3) after each crash
3. Persists the WandB run ID so all restarts appear as one continuous run

Checkpoint cleanup (`rm -rf` of 8.4 GB on Lustre) is done during the restart window (not inside the training loop) to avoid extending the vLLM sleep period that triggers the crash.

---

#### Inode and Storage Budget

The scratch filesystem has a per-user inode limit. Pre-pulled tars use 1 inode each; training checkpoints use ~20 inodes each.

| Resource | Usage |
|----------|-------|
| Image tars (training, 222) | 222 inodes, ~546 GB |
| Image tars (eval, 500) | 500 inodes, ~500 GB–1.5 TB |
| Checkpoints (3 kept) | ~60 inodes, ~25 GB |
| Repo cache | ~200 inodes, ~3 GB |

**Do not** store image tars as overlay directories (1 tar = 1 inode vs. ~28K inodes per image in overlay format).

---

#### Key Files

| File | Purpose |
|------|---------|
| `scripts/run_swesmith_grpo.slurm` | SLURM job: image loading, crash-retry loop, checkpoint pruning |
| `scripts/run_swesmith_grpo.sh` | Training launch: Hydra config overrides passed to Python |
| `scripts/prepull_to_tars.slurm` | Prepull SWE-smith training images → `$SCRATCH/image-tars/` |
| `scripts/prepull_swebench_tars.slurm` | Prepull SWE-bench eval images → `$SCRATCH/image-tars/` |
| `bin/podman` | Wrapper: routes Podman storage to localscratch (job) or `$SCRATCH` (login) |
| `src/subagent_rlvf/swesmith_generator.py` | `SweSmithGenerator` — SkyRL generator running SWE-agent trajectories |
| `src/subagent_rlvf/swesmith_utils.py` | Docker image naming, trajectory evaluation |
| `src/subagent_rlvf/main_swesmith.py` | Training entry point (`SweSmithPPOExp`) |
| `configs/swesmith_grpo.yaml` | SWE-agent config: prompts, tools, step limit |

---

#### Troubleshooting

- **`The decoder prompt is longer than the maximum model length`**: increase `max_input_length` in `run_swesmith_grpo.sh` or reduce `step_limit` in `configs/swesmith_grpo.yaml`.
- **All rewards are zero after many steps (cold-start problem)**: if `reward/avg_pass_at_4` stays at `0.0` for more than ~20 steps, the base model likely doesn't know the SWE-agent tool-use format. GRPO cannot learn from all-zero rewards (all advantages = 0). **Fix**: perform supervised fine-tuning (SFT) on a set of successful SWE-agent trajectories first, then resume GRPO from the SFT checkpoint.
- **`Disk quota exceeded` (kernel keyring)**: each container creates a session keyring; the per-user limit is 200. Fixed by `keyring = false` in `~/.config/containers/containers.conf`.
- **`/tmp/container-storage-*` filling RAM**: Podman creates temp dirs in `$TMPDIR` (falls back to `/tmp` if unset). The `bin/podman` wrapper sets `TMPDIR` to the storage root automatically.
- **Job stuck PENDING**: GPU nodes in `gpubase_bynode_b5` are fully allocated. The job will start when nodes free up; typical wait is 30 min–6 hours.
- **Docker Hub rate limit during training**: ensure `podman login docker.io` was run and `~/.config/containers/auth.json` exists. All images should be pre-pulled as tars before submitting the job.

### Running vLLM Server for Local Inference

For local model serving with function calling support:

```bash
# Start vLLM server with Qwen model (supports function calling)
sbatch scripts/serve_vllm.slurm

# Or run directly
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-8B \
    --served-model-name openai/Qwen/Qwen3-8B \
    --port 8001 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes

# Check server status
curl http://localhost:8001/v1/models
```

**Supported Models:**
- Qwen/Qwen3-8B (recommended, supports function calling)
- Qwen/Qwen2.5-Coder-7B-Instruct
- meta-llama/Llama-3.1-8B-Instruct
- Any vLLM-compatible model with function calling support

### Running Tests

Using the Makefile:

```bash
# Run all tests
make test

# Run only unit tests
make test-unit

# Run only integration tests
make test-integration

# Run tests excluding slow tests
make test-fast

# Run tests with coverage
make test-cov

# Generate HTML coverage report
make coverage-html
```

Or use pytest directly:

```bash
# Run all tests
pytest

# Run tests with coverage report
pytest --cov=src/subagent_rlvf --cov-report=html

# Run specific test file
pytest tests/test_core.py

# Run tests with specific markers
pytest -m unit
pytest -m "not slow"
```

### Code Formatting

Using the Makefile:

```bash
# Format code (black + isort)
make format

# Check formatting without changes
make lint
```

Or use the tools directly:

```bash
# Format code with Black
black src/ tests/

# Sort imports with isort
isort src/ tests/

# Check formatting without making changes
black --check src/ tests/
isort --check-only src/ tests/
```

### Type Checking

Using the Makefile:

```bash
# Run mypy type checker
make type-check
```

Or run directly:

```bash
# Run mypy type checker
mypy src/
```

## Development

### Setting Up Development Environment

The easiest way to set up the development environment is using the Makefile:

```bash
# Complete setup (clones SWE-agent, installs vLLM, creates venv)
make dev-setup

# Activate the virtual environment
source .venv/bin/activate

# Install development dependencies
make install-dev
```

Or manually:

```bash
# 1. Clone SWE-agent (required dependency)
git clone https://github.com/SWE-agent/SWE-agent.git

# 2. Create and activate virtual environment
uv venv
source .venv/bin/activate

# 3. Install vLLM (automatically detects GPU/CPU)
uv pip install vllm --torch-backend=auto

# 4. Install development dependencies
uv pip install -e ".[dev]"

# Install pre-commit hooks (optional)
# pip install pre-commit
# pre-commit install
```

### VS Code Setup (Recommended)

For the best development experience with automatic formatting:

```bash
# Open the workspace file in VS Code
code subagent-rlvf.code-workspace
```

This provides:
- ✅ **Auto-format on save** with Black and isort
- ✅ **Real-time type checking** with mypy
- ✅ **Integrated tasks** for running make commands
- ✅ **Consistent settings** across the team

See [VSCODE_SETUP.md](VSCODE_SETUP.md) for detailed setup instructions.

### Running All Quality Checks

Using the Makefile (recommended):

```bash
# Run all checks (format, type-check, test)
make check

# Or run individual tasks
make format      # Format code with black and isort
make lint        # Check formatting without changes
make type-check  # Run mypy
make test        # Run all tests
make test-cov    # Run tests with coverage
```

Or run commands directly:

```bash
# Format code
black src/ tests/
isort src/ tests/

# Type check
mypy src/

# Run tests
pytest
```

## Spawn Tool Implementation

The spawn tool bundle consists of several components:

### Core Components

**`SWE-agent/tools/spawn/lib/spawn_agent.py`** (535 lines):
- `ContextBundle`: Dataclass for context information (issue_text, file_paths, code_snippets, etc.)
- `SpawnMetrics`: Tracks tokens, tool_calls, spawns, depth, execution_time
- `SpawnArtifacts`: Extracts suspected_locations, suggested_patch, suggested_commands from responses
- `SpawnResult`: Complete result with success status, trace, artifacts, and metrics
- `SpawnAgent`: Main class with:
  - `spawn()`: Entry point with recursion/permission checks
  - `_execute_subagent()`: Creates and runs sub-agent, queries model
  - `_build_problem_statement()`: Formats instruction + context
  - `_get_subagent_config()`: Reads config from registry/environment
  - `_filter_spawn_from_tools()`: Removes spawn when can_spawn=False
  - `_extract_artifacts()`: Parses response for file locations, patches, commands

**`SWE-agent/tools/spawn/bin/spawn`**:
- Executable Python script that parses command-line arguments
- Creates `SpawnAgent` instance and executes spawn
- Outputs structured JSON result to stdout

**`SWE-agent/tools/spawn/config.yaml`**:
- Defines tool signature and arguments for SWE-agent
- Includes comprehensive docstring for agent understanding

### Configuration

Sub-agent configuration can be provided via:

1. **Registry** (preferred):
```python
from registry import registry
registry["subagent_config"] = {
    "model": {"name": "openai/gpt-4o-mini", ...},
    "tools": {"bundles": [...]},
    ...
}
```

2. **Environment Variable**:
```bash
export SPAWN_SUBAGENT_CONFIG='{"model": {...}, "tools": {...}}'
```

3. **Environment Variables** (individual):
```bash
export SPAWN_MODEL_NAME="openai/Qwen/Qwen3-8B"
export SPAWN_API_BASE="http://localhost:8001/v1"
```

## Dependencies

### Required Dependencies

- **SWE-agent**: Core agent framework and execution environment
- **SWE-smith**: Dataset and evaluation framework (via `datasets` library)
- **vLLM**: Local model serving with function calling support
- **Podman/Docker**: Container runtime for isolated execution
- **Python 3.12+**: Modern Python with type hints

### Optional Dependencies

The project includes optional dependency groups:

- **ml**: Machine learning libraries (PyTorch, Transformers, pandas, scikit-learn)
- **dev**: Development tools (pytest, black, isort, mypy)
- **all**: All optional dependencies

Install specific groups:

```bash
uv pip install -e ".[ml]"     # ML dependencies only
uv pip install -e ".[dev]"    # Development dependencies only
uv pip install -e ".[all]"    # Everything
```

## CI/CD

The project includes a GitHub Actions workflow that automatically:

- Checks code formatting with Black
- Validates import sorting with isort
- Runs type checking with mypy
- Executes the test suite with pytest

The workflow runs on:
- Pull requests to the main branch
- Pushes to the main branch

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run the quality checks (formatting, type checking, tests)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## License

This project is licensed under the MIT License.

## Research Context

This project explores **hierarchical task delegation** as a mechanism for improving AI agent performance on complex software engineering tasks. Key research questions:

1. **When should agents delegate?** Learning optimal delegation policies through RLVF
2. **How deep should delegation go?** Balancing task decomposition vs. coordination overhead
3. **What context is sufficient?** Minimal context transfer for effective sub-agent execution
4. **How to verify sub-agent results?** Feedback mechanisms for reinforcement learning

### Related Work

- **SWE-agent**: [https://github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent)
- **SWE-bench**: [https://www.swebench.com/](https://www.swebench.com/)
- **SWE-smith**: [https://huggingface.co/datasets/SWE-bench/SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith)
- **vLLM**: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)

## Acknowledgments

- Built on [SWE-agent](https://github.com/SWE-agent/SWE-agent) by Princeton NLP
- Evaluated on [SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith) dataset
- Local inference powered by [vLLM](https://github.com/vllm-project/vllm)
- Package management with [UV](https://github.com/astral-sh/uv)
- Developed on the [Mila](https://mila.quebec/) compute cluster
- Code formatting by [Black](https://github.com/psf/black) and [isort](https://github.com/PyCQA/isort)
- Testing with [pytest](https://github.com/pytest-dev/pytest)
