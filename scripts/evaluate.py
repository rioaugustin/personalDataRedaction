#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from pii_redaction.config import MODEL_NAME, OUTPUT_DIR, SPLIT_DIR
from pii_redaction.data import read_jsonl
from pii_redaction.metrics import direct_redaction_metrics, span_metrics, summarize_rows
from pii_redaction.modeling import load_model, resolve_device
from pii_redaction.prompts import user_prompt
from pii_redaction.redaction import parse_span_response, redact_spans


def generate(model, tokenizer, text: str, mode: str, device: str) -> str:
    prompt = user_prompt(text, mode)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=512 if mode == "direct" else 384,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    answer_ids = generated[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


def _evaluate_one(
    model_name: str,
    adapter_path: Path | None,
    mode: str,
    records: list[dict[str, Any]],
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model, tokenizer = load_model(model_name, adapter_path)
    model.to(device)
    model.eval()
    rows = []
    predictions = []
    label = (
        f"base_{mode}" if adapter_path is None else f"lora_{mode}"
    )
    for record in tqdm(records, desc=label):
        raw_output = generate(model, tokenizer, record["text"], mode, device)
        if mode == "direct":
            output = raw_output
            row = direct_redaction_metrics(record, output)
            row.update(json_valid=None, span_bounds_valid=None)
            row["span_exact"] = None
            parse_error, bounds_errors = None, []
            predicted_spans = []
        else:
            predicted_spans, parse_error = parse_span_response(raw_output)
            exact, valid_spans, bounds_errors = span_metrics(record, predicted_spans)
            try:
                output = redact_spans(record["text"], valid_spans)
            except ValueError as error:
                bounds_errors.append(f"redaction_error: {error}")
                output = record["text"]
            row = direct_redaction_metrics(record, output)
            row.update(
                json_valid=parse_error is None,
                span_bounds_valid=parse_error is None and not bounds_errors,
                span_exact=exact,
            )
        item = {
            "configuration": label,
            "record_id": record["record_id"],
            "language": record["language"],
            "input": record["text"],
            "gold_redaction": record["redacted_text"],
            "prediction": output,
            "raw_model_output": raw_output,
            "gold_spans": record["spans"],
            "predicted_spans": predicted_spans,
            "parse_error": parse_error,
            "span_errors": bounds_errors,
            **row,
        }
        rows.append(row)
        predictions.append(item)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return summarize_rows(rows), predictions


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all four redaction configurations.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "evaluation")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--adapter-direct", type=Path, default=OUTPUT_DIR / "lora_direct/adapter")
    parser.add_argument("--adapter-spans", type=Path, default=OUTPUT_DIR / "lora_spans/adapter")
    parser.add_argument("--max-examples", type=int, default=None)
    args = parser.parse_args()
    test_path = args.split_dir / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(
            f"{test_path} is missing; run scripts/prepare_splits.py first."
        )
    for adapter in (args.adapter_direct, args.adapter_spans):
        if not adapter.is_dir():
            raise FileNotFoundError(
                f"Missing adapter: {adapter}. Train both LoRA configurations first."
            )
    records = read_jsonl(test_path)
    if args.max_examples is not None:
        records = records[:args.max_examples]
    if not records:
        raise ValueError("The held-out test split is empty.")
    ids = [record["record_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("The test split contains duplicate record IDs.")

    device = resolve_device()
    configs = [
        ("base_direct", None, "direct"),
        ("base_spans", None, "spans"),
        ("lora_direct", args.adapter_direct, "direct"),
        ("lora_spans", args.adapter_spans, "spans"),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    all_predictions = []
    for _, adapter, mode in configs:
        summary, predictions = _evaluate_one(
            args.model, adapter, mode, records, device
        )
        name = f"base_{mode}" if adapter is None else f"lora_{mode}"
        summaries[name] = summary
        all_predictions.extend(predictions)

    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "device": device,
                "test_record_ids": ids,
                "configurations": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_jsonl(args.output_dir / "predictions.jsonl", all_predictions[:20])
    failures = [
        item
        for item in all_predictions
        if item["redaction_char"]["f1"] < 1.0
        or item["pii_span_leakage_rate"] > 0.0
        or (
            item["configuration"].endswith("_spans")
            and item["span_exact"]["f1"] < 1.0
        )
        or item["json_valid"] is False
        or item["span_bounds_valid"] is False
    ]
    _write_jsonl(args.output_dir / "failures.jsonl", failures)
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        columns = [
            "configuration", "examples", "redaction_precision", "redaction_recall",
            "redaction_f1", "non_pii_character_preservation", "pii_span_leakage_rate",
            "pii_span_redacted_recall", "span_precision", "span_recall", "span_f1",
            "json_valid", "span_bounds_valid",
        ]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, summary in summaries.items():
            span_summary = summary["span_exact"]
            writer.writerow(
                {
                    "configuration": name,
                    "examples": summary["examples"],
                    "redaction_precision": summary["redaction_char"]["precision"],
                    "redaction_recall": summary["redaction_char"]["recall"],
                    "redaction_f1": summary["redaction_char"]["f1"],
                    "non_pii_character_preservation": summary[
                        "non_pii_character_preservation"
                    ],
                    "pii_span_leakage_rate": summary["pii_span_leakage_rate"],
                    "pii_span_redacted_recall": summary["pii_span_redacted_recall"],
                    "span_precision": span_summary["precision"] if span_summary else None,
                    "span_recall": span_summary["recall"] if span_summary else None,
                    "span_f1": span_summary["f1"] if span_summary else None,
                    "json_valid": summary["json_valid"],
                    "span_bounds_valid": summary["span_bounds_valid"],
                }
            )
    print(f"Evaluated {len(records)} identical held-out examples on {device}.")
    print(f"Comparison table: {args.output_dir / 'comparison.csv'}")
    print(f"Error analysis: {args.output_dir / 'failures.jsonl'}")


if __name__ == "__main__":
    main()

