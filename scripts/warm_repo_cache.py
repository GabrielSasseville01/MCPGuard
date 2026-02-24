#!/usr/bin/env python3
"""Pre-clone git repositories for SWE-smith dataset to avoid clone overhead during training.

This script analyzes the dataset and clones the most common repositories to local
cache storage. This eliminates 60-120s of git clone time per trajectory.

Usage:
    python scripts/warm_repo_cache.py --dataset $SCRATCH/data/swesmith/train.parquet --cache-dir $SCRATCH/repo_cache --top-n 50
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


def clone_repo(repo_name: str, cache_dir: Path, github_url_base: str = "https://github.com") -> bool:
    """Clone a single repository to cache."""
    repo_cache_path = cache_dir / repo_name.replace("/", "_")
    
    if repo_cache_path.exists():
        logger.info(f"Repository {repo_name} already cached at {repo_cache_path}")
        return True
    
    github_url = f"{github_url_base}/{repo_name}"
    logger.info(f"Cloning {github_url} to {repo_cache_path}...")
    
    try:
        result = subprocess.run(
            ["git", "clone", "--bare", github_url, str(repo_cache_path)],
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout per repo
        )
        
        if result.returncode == 0:
            logger.success(f"✓ Cloned {repo_name}")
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


def main():
    parser = argparse.ArgumentParser(description="Pre-clone repositories for SWE-smith")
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
        help="Directory to store cached repositories (should be in $SCRATCH)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Number of most common repos to clone (default: 50)",
    )
    parser.add_argument(
        "--github-url-base",
        type=str,
        default="https://github.com",
        help="GitHub URL base (default: https://github.com)",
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
    
    logger.info(f"Will clone top {len(top_repos)} repositories")
    logger.info(f"Coverage: {sum(count for _, count in top_repos)} / {sum(repo_counts.values())} instances")
    
    # Clone repositories
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for i, (repo_name, count) in enumerate(top_repos, 1):
        logger.info(f"[{i}/{len(top_repos)}] Processing {repo_name} (used by {count} instances)")
        
        repo_cache_path = args.cache_dir / repo_name.replace("/", "_")
        if repo_cache_path.exists():
            logger.info(f"  Skipping (already cached)")
            skip_count += 1
            continue
        
        if clone_repo(repo_name, args.cache_dir, args.github_url_base):
            success_count += 1
        else:
            fail_count += 1
    
    # Summary
    logger.info("=" * 60)
    logger.info("Repo Cache Warming Summary:")
    logger.info(f"  Successfully cloned: {success_count}")
    logger.info(f"  Skipped (existing): {skip_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Total: {len(top_repos)}")
    logger.info(f"  Cache directory: {args.cache_dir}")
    
    # Estimate cache size
    try:
        result = subprocess.run(
            ["du", "-sh", str(args.cache_dir)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            cache_size = result.stdout.split()[0]
            logger.info(f"  Cache size: {cache_size}")
    except Exception:
        pass
    
    logger.info("=" * 60)
    
    if fail_count > 0:
        logger.warning(f"{fail_count} repos failed to clone - training may be slower for those instances")
    
    sys.exit(0 if fail_count == 0 else 1)


if __name__ == "__main__":
    main()

