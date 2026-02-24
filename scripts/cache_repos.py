#!/usr/bin/env python3
"""Pre-clone git repositories for SWE-smith dataset to avoid clone overhead during training.

This script clones the most common repositories to a local cache directory on $SCRATCH.
This eliminates 60-120s of git clone time per trajectory for large repos.

Usage:
    python scripts/cache_repos.py --dataset $SCRATCH/data/swesmith/train.parquet --cache-dir $SCRATCH/repo_cache --top-n 50
"""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from loguru import logger


def get_repo_stats(dataset_path: Path) -> Counter:
    """Get repository usage statistics from dataset."""
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_parquet(dataset_path)

    repo_counts = Counter(df["repo"].values)
    logger.info(f"Found {len(repo_counts)} unique repositories in dataset")
    logger.info(f"Total instances: {len(df)}")

    return repo_counts


def clone_repo(repo_name: str, cache_dir: Path, github_token: str = None) -> bool:
    """Clone a repository to the cache directory."""
    repo_cache_path = cache_dir / repo_name.replace("/", "_")

    if repo_cache_path.exists():
        logger.info(f"Repository {repo_name} already cached at {repo_cache_path}")
        return True

    github_url = f"https://github.com/{repo_name}.git"
    if github_token:
        github_url = f"https://{github_token}@github.com/{repo_name}.git"

    logger.info(f"Cloning {repo_name} to {repo_cache_path}...")

    try:
        # Clone as a normal working-tree repo (NOT --mirror / --bare).
        # SWE-agent's LocalRepoConfig zips the repo directory and uploads it
        # to the container.  A bare repo has no working tree, so git commands
        # like `git status`, `git restore .`, and `git clean` all fail inside
        # the container with "fatal: this operation must be run in a work tree".
        # A regular clone has a checked-out working tree and the full object
        # history for all remote branches, so any base_commit in the dataset
        # can be checked out inside the container via `git checkout <hash>`.
        result = subprocess.run(
            ["git", "clone", github_url, str(repo_cache_path)],
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout per repo
        )

        if result.returncode == 0:
            # Get repo size
            size_result = subprocess.run(
                ["du", "-sh", str(repo_cache_path)],
                capture_output=True,
                text=True,
            )
            size = (
                size_result.stdout.split()[0]
                if size_result.returncode == 0
                else "unknown"
            )
            logger.success(f"✓ Cloned {repo_name} ({size})")
            return True
        else:
            logger.error(f"✗ Failed to clone {repo_name}: {result.stderr}")
            return False

    except subprocess.TimeoutExpired:
        logger.error(f"✗ Timeout cloning {repo_name}")
        return False
    except Exception as e:
        logger.error(f"✗ Error cloning {repo_name}: {e}")
        return False


def update_repo(repo_cache_path: Path) -> bool:
    """Update an existing cached repository.

    Uses ``git fetch --all --prune`` which works for normal (non-bare) clones.
    ``git remote update`` is the bare-repo equivalent; avoid it here.
    """
    logger.info(f"Updating {repo_cache_path.name}...")

    try:
        result = subprocess.run(
            ["git", "-C", str(repo_cache_path), "fetch", "--all", "--prune"],
            capture_output=True,
            text=True,
            timeout=300,
        )

        if result.returncode == 0:
            logger.success(f"✓ Updated {repo_cache_path.name}")
            return True
        else:
            logger.error(f"✗ Failed to update {repo_cache_path.name}: {result.stderr}")
            return False

    except Exception as e:
        logger.error(f"✗ Error updating {repo_cache_path.name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Pre-clone git repositories for SWE-smith"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to SWE-smith dataset parquet file",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Directory to cache repositories (should be on $SCRATCH)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Number of most common repos to cache (default: 50)",
    )
    parser.add_argument(
        "--github-token",
        type=str,
        default=None,
        help="GitHub token for authentication (avoids rate limits)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update existing cached repositories",
    )

    args = parser.parse_args()

    if not args.dataset.exists():
        logger.error(f"Dataset not found: {args.dataset}")
        sys.exit(1)

    # Create cache directory
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Cache directory: {args.cache_dir}")

    # Get repository statistics
    repo_counts = get_repo_stats(args.dataset)

    # Get top N most common repos
    top_repos = repo_counts.most_common(args.top_n)

    logger.info(f"Will cache top {len(top_repos)} repositories")
    logger.info(
        f"Coverage: {sum(count for _, count in top_repos)} / {sum(repo_counts.values())} instances"
    )

    # Clone/update repositories
    success_count = 0
    skip_count = 0
    fail_count = 0

    for i, (repo_name, count) in enumerate(top_repos, 1):
        repo_cache_path = args.cache_dir / repo_name.replace("/", "_")

        logger.info(
            f"[{i}/{len(top_repos)}] Processing {repo_name} (used by {count} instances)"
        )

        if repo_cache_path.exists() and args.update:
            if update_repo(repo_cache_path):
                success_count += 1
            else:
                fail_count += 1
        elif repo_cache_path.exists():
            logger.info(f"Skipping {repo_name} (already cached)")
            skip_count += 1
        else:
            if clone_repo(repo_name, args.cache_dir, args.github_token):
                success_count += 1
            else:
                fail_count += 1

    # Get total cache size
    size_result = subprocess.run(
        ["du", "-sh", str(args.cache_dir)],
        capture_output=True,
        text=True,
    )
    total_size = (
        size_result.stdout.split()[0] if size_result.returncode == 0 else "unknown"
    )

    # Summary
    logger.info("=" * 60)
    logger.info("Repository Cache Summary:")
    logger.info(f"  Successfully cached/updated: {success_count}")
    logger.info(f"  Skipped (already cached): {skip_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Total: {len(top_repos)}")
    logger.info(f"  Cache size: {total_size}")
    logger.info(f"  Cache location: {args.cache_dir}")
    logger.info("=" * 60)

    if fail_count > 0:
        logger.warning(
            f"{fail_count} repos failed to cache - training may be slower for those instances"
        )

    sys.exit(0 if fail_count == 0 else 1)


if __name__ == "__main__":
    main()
