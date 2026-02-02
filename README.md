# AI Research Project

A modern Python AI research project scaffold with best practices, comprehensive tooling, and CI/CD integration.

## Features

- 🚀 Modern Python 3.12+ with UV package manager
- 🎨 Code formatting with Black and isort
- ✅ Testing with pytest and coverage reporting
- 🔍 Type checking with mypy
- 🤖 GitHub Actions CI/CD for automated linting
- 📦 Structured as an importable library
- 🧠 Optional ML dependencies (PyTorch, Transformers, etc.)
- 💻 VS Code workspace with auto-format on save

## Installation

### Prerequisites

- Python 3.12 or higher
- [UV package manager](https://github.com/astral-sh/uv) (recommended)
- Git
- [vLLM](https://github.com/vllm-project/vllm) (for LLM inference)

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
├── pyproject.toml          # Project configuration and dependencies
├── Makefile                # Development task automation
├── README.md               # This file
├── .gitignore             # Git ignore patterns
├── .github/
│   └── workflows/
│       └── lint.yml       # CI/CD linting workflow
├── src/
│   └── subagent_rlvf/
│       ├── __init__.py    # Package initialization
│       └── core.py        # Core functionality
└── tests/
    ├── __init__.py        # Test package initialization
    └── test_core.py       # Example tests
```

## Usage

### Basic Usage

```python
from subagent_rlvf.core import greet, add_numbers

# Use the example functions
message = greet("World")
print(message)  # Output: Hello, World!

result = add_numbers(5, 3)
print(result)  # Output: 8
```

### Running SWE-Agent Test Case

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

The project includes integration with the [SWE-smith dataset](https://huggingface.co/datasets/SWE-bench/SWE-smith) (52k real-world software engineering tasks):

```bash
# Install the datasets library
uv pip install datasets

# Run on a single sample from the dataset
sbatch scripts/test_swesmith.slurm 0  # Test sample at index 0

# Or run locally
python scripts/test_swesmith_sample.py --index 0 --config configs/test_run.yaml
```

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

## Optional Dependencies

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

## Acknowledgments

- Built with [UV](https://github.com/astral-sh/uv) for fast, reliable package management
- Code formatting by [Black](https://github.com/psf/black)
- Import sorting by [isort](https://github.com/PyCQA/isort)
- Testing with [pytest](https://github.com/pytest-dev/pytest)
