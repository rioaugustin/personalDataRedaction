#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from pii_redaction.config import MODEL_NAME, OUTPUT_DIR, SPLIT_DIR, TrainingConfig
from pii_redaction.data import ensure_splits, read_jsonl
from pii_redaction.modeling import train_lora


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a standard LoRA adapter.")
    parser.add_argument("--mode", choices=("direct", "spans"), required=True)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules", default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated module names for LoRA.",
    )
    args = parser.parse_args()

    ensure_splits(output_dir=args.split_dir)
    train_rows = read_jsonl(args.split_dir / "train.jsonl")
    validation_rows = read_jsonl(args.split_dir / "validation.jsonl")
    if not train_rows or not validation_rows:
        raise ValueError("Training and validation splits must both contain examples.")
    config = TrainingConfig(
        model_name=args.model,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        max_length=args.max_length,
        seed=args.seed,
        lora=replace(
            TrainingConfig().lora,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=tuple(
                module.strip() for module in args.target_modules.split(",") if module.strip()
            ),
        ),
    )
    if not config.lora.target_modules:
        raise ValueError("At least one LoRA target module must be provided.")
    output_dir = args.output_dir or OUTPUT_DIR / f"lora_{args.mode}"
    metadata = train_lora(train_rows, validation_rows, args.mode, output_dir, config)
    print(f"Adapter saved to {metadata['adapter_checkpoint']}")
    print(f"Training took {metadata['training']['duration_seconds']} seconds.")


if __name__ == "__main__":
    main()

