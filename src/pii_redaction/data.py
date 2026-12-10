from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .config import DEFAULT_DATASET_PATH, SPLIT_DIR, SplitConfig


def _find_jsonl_files(dataset_path: Path) -> list[Path]:
    candidates = sorted(dataset_path.glob("*_pii_*.jsonl"))
    if not candidates:
        candidates = sorted(dataset_path.glob("pii-masking-200k/*_pii_*.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"No *_pii_*.jsonl files found in {dataset_path} or its "
            "pii-masking-200k/ child directory."
        )
    return candidates


def _parse_mask(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("privacy_mask must be a list of span objects.")
    spans = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Each privacy_mask item must be an object.")
        span = {
            "text": str(item["value"]),
            "category": str(item["label"]),
            "start": int(item["start"]),
            "end": int(item["end"]),
        }
        if span["start"] < 0 or span["end"] <= span["start"]:
            raise ValueError(f"Invalid privacy span offsets: {span}")
        spans.append(span)
    return spans


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    text = str(record["source_text"])
    spans = _parse_mask(record["privacy_mask"])
    for span in spans:
        if span["end"] > len(text) or text[span["start"]:span["end"]] != span["text"]:
            raise ValueError(
                f"privacy_mask offsets do not match source_text for record "
                f"{record.get('id', '<unknown>')}."
            )
    return {
        "record_id": f"{record.get('language', 'unknown')}:{record.get('id', '')}",
        "language": str(record.get("language", "unknown")),
        "text": text,
        "redacted_text": str(record["target_text"]),
        "spans": spans,
    }


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for record in records:
        key = record["text"]
        previous = unique.get(key)
        if previous is not None:
            if (
                previous["redacted_text"] != record["redacted_text"]
                or previous["spans"] != record["spans"]
            ):
                raise ValueError(
                    "Duplicate input text has conflicting redaction annotations; "
                    "cannot safely split it."
                )
            continue
        unique[key] = record
    return list(unique.values())


def load_local_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dataset:
    from datasets import Dataset, load_dataset

    files = _find_jsonl_files(dataset_path)
    raw = load_dataset("json", data_files={"train": [str(p) for p in files]}, split="train")
    normalized = deduplicate_records([normalize_record(row) for row in raw])
    return Dataset.from_list(normalized)


def _select_seeded(dataset: Dataset, count: int, seed: int) -> Dataset:
    if count <= 0 or count >= len(dataset):
        return dataset
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    return dataset.select(sorted(indices[:count]))


def make_splits(
    dataset: Dataset,
    config: SplitConfig = SplitConfig(),
) -> dict[str, Dataset]:
    if not 0 < config.test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not 0 < config.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    first = dataset.train_test_split(
        test_size=config.test_fraction, seed=config.seed, shuffle=True
    )
    validation_relative = config.validation_fraction / (1.0 - config.test_fraction)
    second = first["train"].train_test_split(
        test_size=validation_relative, seed=config.seed, shuffle=True
    )
    splits = {
        "train": _select_seeded(second["train"], config.train_sample_size, config.seed + 1),
        "validation": _select_seeded(
            second["test"], config.validation_sample_size, config.seed + 2
        ),
        "test": _select_seeded(first["test"], config.test_sample_size, config.seed + 3),
    }
    ids = {name: set(split["record_id"]) for name, split in splits.items()}
    if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
        raise AssertionError("Train, validation, and test splits must not overlap.")
    return splits


def write_splits(
    splits: dict[str, Dataset],
    output_dir: Path = SPLIT_DIR,
    config: SplitConfig = SplitConfig(),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for record in split:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "seed": config.seed,
        "test_fraction": config.test_fraction,
        "validation_fraction": config.validation_fraction,
        "train_sample_size": len(splits["train"]),
        "validation_sample_size": len(splits["validation"]),
        "test_sample_size": len(splits["test"]),
        "record_ids": {
            name: list(split["record_id"]) for name, split in splits.items()
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def ensure_splits(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = SPLIT_DIR,
    config: SplitConfig = SplitConfig(),
) -> None:
    required = [output_dir / f"{name}.jsonl" for name in ("train", "validation", "test")]
    if not all(path.exists() for path in required):
        write_splits(make_splits(load_local_dataset(dataset_path), config), output_dir, config)

