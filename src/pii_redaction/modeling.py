from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import TrainingConfig
from .prompts import training_answer, user_prompt


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware_metadata(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except ImportError:
        info["ram_gb"] = None
    if device == "cuda":
        info["accelerator"] = torch.cuda.get_device_name(0)
        info["accelerator_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        )
    elif device == "mps":
        info["accelerator"] = "Apple Metal Performance Shaders"
    else:
        info["accelerator"] = "CPU"
    return info


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for package in ("torch", "transformers", "peft", "datasets", "accelerate"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def load_model(model_name: str, adapter_path: Path | None = None):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    return model, tokenizer


def _tokenize_example(
    record: dict[str, Any], tokenizer, mode: str, max_length: int
) -> dict[str, Any]:
    prompt = user_prompt(record["text"], mode)
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": training_answer(record, mode)},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt tokenization is not a prefix of the training conversation.")
    if len(prompt_ids) >= max_length:
        raise ValueError(
            f"Prompt uses {len(prompt_ids)} tokens, leaving no room for an answer "
            f"within max_length={max_length}."
        )
    full_ids = full_ids[:max_length]
    prompt_length = min(len(prompt_ids), len(full_ids))
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * prompt_length + full_ids[prompt_length:],
    }


def train_lora(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    mode: str,
    output_dir: Path,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    if mode not in ("direct", "spans"):
        raise ValueError(f"Unsupported mode: {mode}")
    set_seed(config.seed)
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=list(config.lora.target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def convert(rows: list[dict[str, Any]]) -> Dataset:
        encoded = [
            _tokenize_example(row, tokenizer, mode, config.max_length) for row in rows
        ]
        return Dataset.from_list(encoded)

    train_data, validation_data = convert(train_rows), convert(validation_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir / "trainer"),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=10,
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        fp16=device == "cuda",
        bf16=False,
        remove_unused_columns=False,
        use_cpu=device == "cpu",
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=collator,
        processing_class=tokenizer,
    )
    started = time.monotonic()
    trainer.train()
    duration_seconds = time.monotonic() - started
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metadata = {
        "task_mode": mode,
        "base_checkpoint": config.model_name,
        "adapter_checkpoint": str(adapter_dir.resolve()),
        "lora": asdict(config.lora),
        "training": {
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "epochs": config.epochs,
            "max_steps": config.max_steps,
            "max_length": config.max_length,
            "seed": config.seed,
            "train_examples": len(train_rows),
            "validation_examples": len(validation_rows),
            "duration_seconds": round(duration_seconds, 2),
        },
        "hardware": hardware_metadata(device),
        "package_versions": _package_versions(),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata

