"""Preprocess the SWE-smith dataset to SkyRL parquet format.

Converts SWE-smith dataset instances into the format expected by SkyRL's
data loading pipeline. Each instance is stored with its full metadata so
that the generator can reconstruct the environment at training time.

Usage:
    python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith
    python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith --val_data_source SumanthRH/SWE-bench_Verified
"""

import argparse
import json
import os

import datasets

TRAIN_DATA_SOURCE = "SWE-bench/SWE-smith"
DEFAULT_VAL_DATA_SOURCE = "SumanthRH/SWE-bench_Verified"


def make_map_fn(data_source: str):
    """Create a mapping function that converts dataset rows to SkyRL format.

    Each row becomes:
        data_source: str identifying the dataset origin
        prompt: list of chat messages (just the user problem statement)
        env_class: "null" (environment is managed by the generator)
        instance: full original example dict (for env reconstruction)
    """

    def process_fn(example, idx):
        return {
            "data_source": data_source,
            "prompt": [
                {
                    "role": "user",
                    "content": example["problem_statement"],
                }
            ],
            "env_class": "null",
            # Serialize to JSON string to avoid PyArrow's
            # "Nested data conversions not implemented for chunked array outputs"
            # error when reading parquet files with deeply-nested struct columns.
            "instance": json.dumps(dict(example)),
        }

    return process_fn


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SWE-smith dataset to SkyRL parquet format"
    )
    parser.add_argument(
        "--output_dir",
        default="~/data/swesmith",
        help="Output directory for parquet files (default: ~/data/swesmith)",
    )
    parser.add_argument(
        "--val_data_source",
        default=DEFAULT_VAL_DATA_SOURCE,
        help=f"Validation dataset source (default: {DEFAULT_VAL_DATA_SOURCE})",
    )
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading training data from {TRAIN_DATA_SOURCE}...")
    train_dataset = datasets.load_dataset(TRAIN_DATA_SOURCE, "default")["train"]
    print(f"  Loaded {len(train_dataset)} training instances")
    before = len(train_dataset)
    train_dataset = train_dataset.filter(
        lambda ex: bool(ex["problem_statement"] and ex["problem_statement"].strip())
    )
    print(
        f"  Filtered out {before - len(train_dataset)} instances with empty "
        f"problem_statement ({len(train_dataset)} remaining)"
    )

    print(f"Loading validation data from {args.val_data_source}...")
    val_dataset = datasets.load_dataset(args.val_data_source, "default")["test"]
    print(f"  Loaded {len(val_dataset)} validation instances")

    print("Mapping datasets to SkyRL format...")
    print("  Mapping training dataset...")
    train_dataset = train_dataset.map(
        function=make_map_fn(TRAIN_DATA_SOURCE), with_indices=True
    )
    print("  Mapping validation dataset...")
    val_dataset = val_dataset.map(
        function=make_map_fn(args.val_data_source), with_indices=True
    )

    train_path = os.path.join(output_dir, "train.parquet")
    val_path = os.path.join(output_dir, "validation.parquet")

    print(f"Writing training data to {train_path}...")
    try:
        train_dataset.to_parquet(train_path)
        print(f"  Successfully wrote {train_path}")
    except Exception as e:
        print(f"  ERROR writing training data: {e}")
        raise

    print(f"Writing validation data to {val_path}...")
    try:
        val_dataset.to_parquet(val_path)
        print(f"  Successfully wrote {val_path}")
    except Exception as e:
        print(f"  ERROR writing validation data: {e}")
        raise

    print(f"Saved training data to {train_path}")
    print(f"Saved validation data to {val_path}")
    print("Done!")


if __name__ == "__main__":
    main()
