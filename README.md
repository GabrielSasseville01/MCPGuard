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
