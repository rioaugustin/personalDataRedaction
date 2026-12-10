from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = Path(
    os.environ.get("PII_DATASET_PATH", str(PROJECT_ROOT))
)
SPLIT_DIR = Path(os.environ.get("PII_SPLIT_DIR", str(PROJECT_ROOT / "data/splits")))
OUTPUT_DIR = Path(os.environ.get("PII_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class SplitConfig:
    seed: int = 42
    test_fraction: float = 0.10
    validation_fraction: float = 0.10
    train_sample_size: int = 300
    validation_sample_size: int = 200
    test_sample_size: int = 300


@dataclass(frozen=True)
class LoRAConfig:
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = MODEL_NAME
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    epochs: float = 1.0
    max_steps: int = -1
    max_length: int = 1024
    seed: int = 42
    lora: LoRAConfig = field(default_factory=LoRAConfig)

