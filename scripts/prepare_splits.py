#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from pii_redaction.config import DEFAULT_DATASET_PATH, SPLIT_DIR, SplitConfig
from pii_redaction.data import load_local_dataset, make_splits, write_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reproducible train/validation/test splits.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--validation-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=300)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    args = parser.parse_args()
    config = SplitConfig(
        seed=args.seed,
        test_fraction=args.test_fraction,
        validation_fraction=args.validation_fraction,
        train_sample_size=args.train_size,
        validation_sample_size=args.validation_size,
        test_sample_size=args.test_size,
    )
    dataset = load_local_dataset(args.dataset_path)
    splits = make_splits(dataset, config)
    write_splits(splits, args.output_dir, config)
    print(
        "Saved disjoint splits: "
        + ", ".join(f"{name}={len(split)}" for name, split in splits.items())
        + f" to {args.output_dir}"
    )


if __name__ == "__main__":
    main()

