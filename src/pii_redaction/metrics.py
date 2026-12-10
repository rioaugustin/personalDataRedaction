from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import re
from typing import Any

from .redaction import validate_spans


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _removed_character_mask(source: str, output: str) -> list[bool]:
    removed = [False] * len(source)
    matcher = SequenceMatcher(a=source, b=output, autojunk=False)
    for tag, start, end, _, _ in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            removed[start:end] = [True] * (end - start)
    return removed


def direct_redaction_metrics(record: dict[str, Any], output: str) -> dict[str, Any]:
    source = record["text"]
    gold = [False] * len(source)
    for span in record["spans"]:
        gold[span["start"]:span["end"]] = [True] * (span["end"] - span["start"])
    removed = _removed_character_mask(source, output)
    tp = sum(a and b for a, b in zip(gold, removed))
    fp = sum(not a and b for a, b in zip(gold, removed))
    fn = sum(a and not b for a, b in zip(gold, removed))
    gold_span_count = len(record["spans"])
    leaked = sum(span["text"] in output for span in record["spans"])
    return {
        "redaction_char": _prf(tp, fp, fn),
        "pii_span_leakage_rate": leaked / gold_span_count if gold_span_count else 0.0,
        "pii_span_redacted_recall": 1 - leaked / gold_span_count if gold_span_count else 1.0,
        "non_pii_character_preservation": _preservation_similarity(record, output),
    }


def _preservation_similarity(record: dict[str, Any], output: str) -> float:
    source = record["text"]
    unmarked = list(source)
    for span in record["spans"]:
        unmarked[span["start"]:span["end"]] = [""] * (span["end"] - span["start"])
    non_pii = "".join(unmarked)
    output_without_redaction_tokens = re.sub(r"\[[A-Z0-9_]+\]", "", output)
    return SequenceMatcher(
        a=non_pii, b=output_without_redaction_tokens, autojunk=False
    ).ratio()


def span_metrics(
    record: dict[str, Any], predicted: list[dict[str, Any]]
) -> tuple[dict[str, float], list[dict[str, Any]], list[str]]:
    valid, errors = validate_spans(record["text"], predicted)
    gold_keys = Counter(
        (span["text"], span["category"], span["start"], span["end"])
        for span in record["spans"]
    )
    predicted_keys = Counter(
        (span["text"], span["category"], span["start"], span["end"])
        for span in valid
    )
    tp = sum((gold_keys & predicted_keys).values())
    fp = sum((predicted_keys - gold_keys).values())
    fn = sum((gold_keys - predicted_keys).values())
    return _prf(tp, fp, fn), valid, errors


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize an empty evaluation set.")
    metric_names = (
        "redaction_char",
        "non_pii_character_preservation",
        "pii_span_leakage_rate",
        "pii_span_redacted_recall",
        "json_valid",
        "span_bounds_valid",
        "span_exact",
    )
    summary: dict[str, Any] = {"examples": len(rows)}
    for name in metric_names:
        if name == "redaction_char":
            summary[name] = {
                key: sum(row[name][key] for row in rows) / len(rows)
                for key in ("precision", "recall", "f1")
            }
        elif name == "span_exact":
            values = [row[name] for row in rows if row[name] is not None]
            summary[name] = (
                {
                    key: sum(value[key] for value in values) / len(values)
                    for key in ("precision", "recall", "f1")
                }
                if values
                else None
            )
        elif name in ("json_valid", "span_bounds_valid"):
            values = [row[name] for row in rows if row[name] is not None]
            summary[name] = sum(values) / len(values) if values else None
        else:
            summary[name] = sum(row[name] for row in rows) / len(rows)
    return summary

