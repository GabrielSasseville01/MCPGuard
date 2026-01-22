# Makefile Quick Reference

This project includes a comprehensive Makefile to automate common development tasks.

## Quick Start

```bash
# See all available commands
make help

# Run all quality checks (recommended before committing)
make check
```

## Installation Commands

| Command | Description |
|---------|-------------|
| `make install` | Install the package in editable mode (basic) |
| `make install-dev` | Install with development dependencies (pytest, black, isort, mypy) |
| `make install-ml` | Install with ML dependencies (torch, transformers, pandas, etc.) |
| `make install-all` | Install with all dependencies (dev + ml) |
| `make dev-setup` | Create virtual environment (run once at project start) |

## Code Quality Commands

| Command | Description |
|---------|-------------|
| `make format` | Format code with Black and sort imports with isort |
| `make lint` | Check code formatting without making changes |
| `make type-check` | Run mypy type checker on source code |

## Testing Commands

| Command | Description |
|---------|-------------|
| `make test` | Run all tests |
| `make test-unit` | Run only unit tests (marked with `@pytest.mark.unit`) |
| `make test-integration` | Run only integration tests (marked with `@pytest.mark.integration`) |
| `make test-fast` | Run tests excluding slow tests (marked with `@pytest.mark.slow`) |
| `make test-cov` | Run tests with coverage report in terminal |
| `make coverage-html` | Generate HTML coverage report (opens in browser) |

## Workflow Commands

| Command | Description |
|---------|-------------|
| `make check` | Run all checks: lint + type-check + test (recommended before commit) |
| `make all` | Same as `make check` |
| `make quick-check` | Format + type-check + fast tests (quick development workflow) |
| `make clean` | Remove build artifacts, cache files, and coverage reports |

## Common Workflows

### First Time Setup

```bash
# 1. Create virtual environment
make dev-setup

# 2. Activate it
source .venv/bin/activate

# 3. Install dependencies
make install-dev
```

### Daily Development Workflow

```bash
# 1. Make your changes to the code

# 2. Format and run quick checks
make quick-check

# 3. Before committing, run full checks
make check
```

### Before Committing

```bash
# Run all checks (this is what CI will run)
make check
```

If this passes, your code is ready to commit!

### Running Specific Tests

```bash
# Run only unit tests (fast)
make test-unit

# Run only integration tests
make test-integration

# Run all tests except slow ones
make test-fast

# Run all tests with coverage
make test-cov
```

### Checking Code Quality

```bash
# Just format the code
make format

# Check if code is formatted (without changing it)
make lint

# Check types
make type-check
```

### Cleaning Up

```bash
# Remove all build artifacts and cache files
make clean
```

This is useful when:
- You want to start fresh
- Build artifacts are causing issues
- You want to free up disk space

## Tips

1. **Always run `make check` before pushing code** - This ensures your code passes all CI checks

2. **Use `make quick-check` during development** - Faster feedback loop while coding

3. **Run `make format` frequently** - Keep your code formatted as you work

4. **Use `make test-unit` for rapid iteration** - Unit tests are faster than integration tests

5. **Check coverage with `make coverage-html`** - Identify untested code paths

## What Each Check Does

### `make format`
- Runs Black to format Python code (88 char line length)
- Runs isort to sort and organize imports
- **Modifies files** to fix formatting

### `make lint`
- Runs Black in check mode (no changes)
- Runs isort in check mode (no changes)
- **Fails if code is not formatted** - useful for CI

### `make type-check`
- Runs mypy on `src/` directory
- Checks type hints and catches type errors
- Uses strict configuration from `pyproject.toml`

### `make test`
- Runs pytest on all tests
- Uses configuration from `pyproject.toml`
- Shows test results and summary

### `make check`
- Runs: lint → type-check → test
- **This is what GitHub Actions CI runs**
- All must pass for the check to succeed

## Troubleshooting

### "make: command not found"
- Install make: `sudo apt-get install make` (Linux) or `brew install make` (macOS)

### "uv: command not found"
- Install UV: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Restart your terminal

### "No module named 'pytest'" (or other tools)
- Make sure you've installed dev dependencies: `make install-dev`
- Make sure virtual environment is activated: `source .venv/bin/activate`

### Tests failing
- Make sure you're in the virtual environment
- Try cleaning and reinstalling: `make clean && make install-dev`

## Integration with CI/CD

The GitHub Actions workflow (`.github/workflows/lint.yml`) runs the equivalent of:

```bash
make lint        # Check formatting
make type-check  # Check types
make test-cov    # Run tests with coverage
```

So if `make check` passes locally, your CI should pass too!

## Customization

You can modify the `Makefile` to add your own targets. For example:

```makefile
.PHONY: my-custom-task
my-custom-task:
	@echo "Running my custom task..."
	# Your commands here
```

Then run it with: `make my-custom-task`

