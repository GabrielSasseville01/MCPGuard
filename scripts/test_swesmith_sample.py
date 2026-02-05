#!/usr/bin/env python3
"""
Test script to run SWE-agent on a single sample from the SWE-smith dataset.

This script:
1. Loads the SWE-smith dataset from HuggingFace
2. Takes one sample from the dataset
3. Runs SWE-agent on that sample using your local vLLM setup

Usage:
    python scripts/test_swesmith_sample.py [--index INDEX] [--config CONFIG]

Example:
    python scripts/test_swesmith_sample.py --index 0 --config configs/test_run.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml
from datasets import load_dataset

# Add SWE-agent to path
sys.path.insert(0, str(Path(__file__).parent.parent / "SWE-agent"))

from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.run.run_single import RunSingle, RunSingleConfig


def load_swesmith_sample(index: int = 0, split: str = "train"):
    """Load a single sample from the SWE-smith dataset.

    Args:
        index: Index of the sample to load (default: 0)
        split: Dataset split to use (default: "train")

    Returns:
        A single task instance from the dataset
    """
    print(f"📦 Loading SWE-smith dataset (split={split})...")
    ds = load_dataset("SWE-bench/SWE-smith", split=split)
    print(f"✅ Dataset loaded: {len(ds)} task instances")

    if index >= len(ds):
        raise ValueError(
            f"Index {index} out of range. Dataset has {len(ds)} instances."
        )

    task = ds[index]
    print(f"\n📋 Selected task instance {index}:")
    print(f"   Instance ID: {task.get('instance_id', 'N/A')}")
    print(f"   Repo: {task.get('repo', 'N/A')}")
    print(f"   Problem Statement: {task.get('problem_statement', 'N/A')[:100]}...")

    return task


def create_problem_statement_from_task(task):
    """Create a SWE-agent ProblemStatement from a SWE-smith task.

    Args:
        task: A task instance from the SWE-smith dataset

    Returns:
        A TextProblemStatement object
    """
    # Extract the problem statement text
    problem_text = task.get("problem_statement", "")

    # Create extra fields with task metadata
    # NOTE: Don't include 'repo' or 'base_commit' here as they conflict with
    # the environment config when rendering templates
    extra_fields = {
        "instance_id": task.get("instance_id", ""),
        "patch": task.get("patch", ""),
        "test_patch": task.get("test_patch", ""),
        "version": task.get("version", ""),
    }

    # Create the problem statement
    # Note: id will be auto-generated from text hash if not provided
    problem_statement = TextProblemStatement(
        text=problem_text,
        extra_fields=extra_fields,
    )

    # Manually set the id after creation to use the instance_id
    problem_statement.id = task.get("instance_id", "unknown")

    return problem_statement


def run_agent_on_task(task, config_path: Path):
    """Run SWE-agent on a SWE-smith task.

    Args:
        task: A task instance from the SWE-smith dataset
        config_path: Path to the SWE-agent configuration file
    """
    print(f"\n🚀 Running SWE-agent on task...")

    # Load the config
    config = RunSingleConfig.model_validate(yaml.safe_load(config_path.read_text()))

    # Create problem statement from task
    problem_statement = create_problem_statement_from_task(task)

    # Override the problem statement in the config
    config.problem_statement = problem_statement

    # Override the repository configuration if available
    # We need to import GithubRepoConfig to create a new repo config
    from sweagent.environment.repo import GithubRepoConfig

    if "repo" in task:
        repo_url = f"https://github.com/{task['repo']}"
        # Create a new GithubRepoConfig object
        # Note: SWE-smith dataset doesn't have base_commit, so we use HEAD
        base_commit = task.get("base_commit", "HEAD")
        config.env.repo = GithubRepoConfig(github_url=repo_url, base_commit=base_commit)
        print(f"   Repository: {repo_url}")
        print(f"   Base commit: {base_commit}")

    # Set output directory
    output_dir = Path("trajectories/swesmith_tests") / task.get(
        "instance_id", "unknown"
    )
    config.output_dir = output_dir
    print(f"   Output directory: {output_dir}")

    # Run the agent
    print(f"\n🤖 Starting agent run...")
    runner = RunSingle.from_config(config)
    runner.run()

    print(f"\n✅ Agent run completed!")
    print(f"   Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Test SWE-agent on a single sample from the SWE-smith dataset"
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the sample to test (default: 0)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/test_run.yaml"),
        help="Path to SWE-agent config file (default: configs/test_run.yaml)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use (default: train)",
    )

    args = parser.parse_args()

    # Validate config file exists
    if not args.config.exists():
        print(f"❌ Error: Config file not found: {args.config}")
        sys.exit(1)

    try:
        # Load a sample from the dataset
        task = load_swesmith_sample(index=args.index, split=args.split)

        # Run the agent on the task
        run_agent_on_task(task, args.config)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
