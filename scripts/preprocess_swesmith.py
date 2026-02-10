"""Preprocess the SWE-smith dataset to SkyRL parquet format.

Converts SWE-smith dataset instances into the format expected by SkyRL's
data loading pipeline. Each instance is stored with its full metadata so
that the generator can reconstruct the environment at training time.

Usage:
    python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith
    python scripts/preprocess_swesmith.py --output_dir ~/data/swesmith --val_data_source SumanthRH/SWE-bench_Verified
"""

import argparse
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
            "instance": example,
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

    print(f"Loading validation data from {args.val_data_source}...")
    val_dataset = datasets.load_dataset(args.val_data_source, "default")["test"]
    print(f"  Loaded {len(val_dataset)} validation instances")

    print("Mapping datasets to SkyRL format...")
    train_dataset = train_dataset.map(
        function=make_map_fn(TRAIN_DATA_SOURCE), with_indices=True
    )
    val_dataset = val_dataset.map(
        function=make_map_fn(args.val_data_source), with_indices=True
    )

    train_path = os.path.join(output_dir, "train.parquet")
    val_path = os.path.join(output_dir, "validation.parquet")

    train_dataset.to_parquet(train_path)
    val_dataset.to_parquet(val_path)

    print(f"Saved training data to {train_path}")
    print(f"Saved validation data to {val_path}")
    print("Done!")


if __name__ == "__main__":
    main()

