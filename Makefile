.PHONY: help install install-dev install-ml install-all clean format lint type-check test test-unit test-integration test-cov test-fast coverage-html check all dev-setup clone-swe-agent install-vllm

# Default target
help:
	@echo "Available targets:"
	@echo "  make clone-swe-agent  - Clone the SWE-agent repository (required)"
	@echo "  make install-vllm     - Install vLLM with automatic GPU detection"
	@echo "  make install          - Install the package in editable mode"
	@echo "  make install-dev      - Install with development dependencies"
	@echo "  make install-ml       - Install with ML dependencies"
	@echo "  make install-all      - Install with all dependencies"
	@echo ""
	@echo "  make format           - Format code with black and isort"
	@echo "  make lint             - Check code formatting (black and isort)"
	@echo "  make type-check       - Run mypy type checker"
	@echo "  make test             - Run all tests"
	@echo "  make test-unit        - Run only unit tests"
	@echo "  make test-integration - Run only integration tests"
	@echo "  make test-fast        - Run tests excluding slow tests"
	@echo "  make test-cov         - Run tests with coverage report"
	@echo "  make coverage-html    - Generate HTML coverage report"
	@echo ""
	@echo "  make check            - Run all checks (format, lint, type-check, test)"
	@echo "  make all              - Same as 'make check'"
	@echo "  make clean            - Remove build artifacts and cache files"
	@echo "  make dev-setup        - Complete development environment setup"

# Clone SWE-agent repository
clone-swe-agent:
	@if [ -d "SWE-agent" ]; then \
		echo "SWE-agent directory already exists. Skipping clone."; \
	else \
		echo "Cloning SWE-agent repository..."; \
		git clone https://github.com/SWE-agent/SWE-agent.git; \
		echo "✅ SWE-agent cloned successfully!"; \
	fi

# Install vLLM with automatic GPU detection
install-vllm:
	@echo "Installing vLLM 0.11.0 (targeted by skyrl-train v0.3.0)..."
	@uv pip install "vllm==0.11.0" "torch==2.8.0" "transformers>=4.55.2,<5.0"
	@uv pip install --no-deps "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
	@echo "✅ vLLM 0.11.0 + flash-attn 2.8.3 installed successfully!"

# Installation targets
install: clone-swe-agent
	uv pip install -e .

install-dev: clone-swe-agent
	uv pip install -e ".[dev]"

install-ml: clone-swe-agent
	uv pip install -e ".[ml]"

install-all: clone-swe-agent
	uv pip install -e ".[all]"

# Development setup
dev-setup: clone-swe-agent install-vllm
	@echo "Setting up development environment..."
	uv venv
	@echo "✅ Virtual environment created!"
	@echo ""
	@echo "Next steps:"
	@echo "  1. Activate the virtual environment:"
	@echo "     source .venv/bin/activate"
	@echo "  2. Install dependencies:"
	@echo "     make install-dev"

# Code formatting
format:
	@echo "Formatting code with black..."
	black --extend-exclude="SWE-agent" src/ tests/
	@echo "Sorting imports with isort..."
	isort --extend-skip-glob="SWE-agent/*" src/ tests/
	@echo "✅ Code formatted successfully!"

# Linting (check without modifying)
lint:
	@echo "Checking code formatting with black..."
	black --check --extend-exclude="SWE-agent" src/ tests/
	@echo "Checking import sorting with isort..."
	isort --check-only --extend-skip-glob="SWE-agent/*" src/ tests/
	@echo "✅ Linting passed!"

# Type checking
type-check:
	@echo "Running mypy type checker..."
	mypy --exclude="SWE-agent" src/
	@echo "✅ Type checking passed!"

# Testing targets
test:
	@echo "Running all tests..."
	pytest
	@echo "✅ All tests passed!"

test-unit:
	@echo "Running unit tests..."
	pytest -m unit
	@echo "✅ Unit tests passed!"

test-integration:
	@echo "Running integration tests..."
	pytest -m integration
	@echo "✅ Integration tests passed!"

test-fast:
	@echo "Running fast tests (excluding slow tests)..."
	pytest -m "not slow"
	@echo "✅ Fast tests passed!"

test-cov:
	@echo "Running tests with coverage..."
	pytest --cov=src/subagent_rlvf --cov-report=term-missing
	@echo "✅ Tests with coverage completed!"

coverage-html:
	@echo "Generating HTML coverage report..."
	pytest --cov=src/subagent_rlvf --cov-report=html
	@echo "✅ Coverage report generated in htmlcov/index.html"
	@echo "Open it with: open htmlcov/index.html (macOS) or xdg-open htmlcov/index.html (Linux)"

# Run all checks
check: lint type-check test
	@echo "✅ All checks passed!"

all: check

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pyd" -delete
	@echo "✅ Cleaned successfully!"

# Quick development workflow
.PHONY: quick-check
quick-check: format type-check test-fast
	@echo "✅ Quick check completed!"
