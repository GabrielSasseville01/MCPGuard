#!/usr/bin/env python3
"""
Test the spawn tool with a complex SWE-smith task.

This script runs SWE-agent on a complex task that modifies 5 files,
which should encourage the LLM to use the spawn tool for hierarchical
task delegation.

Task: oauthlib__oauthlib.1fd52536.pr_885
- 5 files modified
- 6 failing tests
- Complex OAuth library code
"""

import sys
from pathlib import Path

import yaml
from datasets import load_dataset

# Add SWE-agent to path
sys.path.insert(0, str(Path(__file__).parent.parent / "SWE-agent"))

from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.repo import GithubRepoConfig
from sweagent.run.run_single import RunSingle, RunSingleConfig


def main():
    print("=" * 80)
    print("TESTING SPAWN TOOL WITH COMPLEX TASK")
    print("=" * 80)
    print()

    # Load the specific complex task
    print("Loading SWE-smith dataset...")
    ds = load_dataset("SWE-bench/SWE-smith", split="train")

    target_id = "oauthlib__oauthlib.1fd52536.pr_885"
    task = None

    for t in ds:
        if t["instance_id"] == target_id:
            task = t
            break

    if not task:
        print(f"ERROR: Task {target_id} not found!")
        return 1

    print(f"✓ Found task: {task['instance_id']}")
    print(f"  Repository: {task['repo']}")
    print(f"  Files modified: 5")
    print(f"  Failing tests: 6")
    print()

    # Load the test configuration
    config_path = Path(__file__).parent.parent / "configs" / "test_run.yaml"
    print(f"Loading config from: {config_path}")

    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    config = RunSingleConfig(**config_dict)

    # Override with the complex task
    repo_url = f"https://github.com/{task['repo']}"
    config.env.repo = GithubRepoConfig(github_url=repo_url, base_commit="HEAD")

    # Set the problem statement
    config.problem_statement = TextProblemStatement(text=task["problem_statement"])

    # Update output directory
    config.output_dir = Path("trajectories/spawn_test")

    print(f"✓ Configuration loaded")
    print(f"  Repository: {repo_url}")
    print(f"  Output: {config.output_dir}")
    print()

    print("=" * 80)
    print("STARTING SWE-AGENT RUN")
    print("=" * 80)
    print()
    print("The LLM should use the spawn tool to delegate analysis of the 5 files")
    print("to sub-agents. Watch for spawn tool usage in the logs!")
    print()

    # Run the agent
    try:
        runner = RunSingle.from_config(config)
        runner.run()
        print("\n✓ Run completed successfully!")
        return 0
    except Exception as e:
        print(f"\n✗ Run failed with error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
