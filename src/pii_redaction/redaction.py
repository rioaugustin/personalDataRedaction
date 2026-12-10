from __future__ import annotations

import json
import re
from typing import Any


def parse_span_response(response: str) -> tuple[list[dict[str, Any]], str | None]:
    candidate = response.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        return [], f"invalid_json: {error.msg}"
    if not isinstance(value, list):
        return [], "json_root_not_list"
    spans = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            return [], f"span_{index}_not_object"
        required = {"text", "category", "start", "end"}
        if not required.issubset(item):
            return [], f"span_{index}_missing_fields"
        if set(item) != required:
            return [], f"span_{index}_unexpected_fields"
        if (
            not isinstance(item["text"], str)
            or not isinstance(item["category"], str)
            or isinstance(item["start"], bool)
            or not isinstance(item["start"], int)
            or isinstance(item["end"], bool)
            or not isinstance(item["end"], int)
        ):
            return [], f"span_{index}_invalid_field_types"
        spans.append(
            {
                "text": item["text"],
                "category": item["category"],
                "start": item["start"],
                "end": item["end"],
            }
        )
    return spans, None


def validate_spans(text: str, spans: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    valid, errors = [], []
    for index, span in enumerate(spans):
        start, end = span["start"], span["end"]
        if start < 0 or end <= start or end > len(text):
            errors.append(f"span_{index}_out_of_bounds")
        elif text[start:end] != span["text"]:
            errors.append(f"span_{index}_text_offset_mismatch")
        else:
            valid.append(span)
    return valid, errors


def redact_spans(text: str, spans: list[dict[str, Any]]) -> str:
    ordered = sorted(spans, key=lambda span: (span["start"], span["end"]))
    previous_end = 0
    for span in ordered:
        if (
            span["start"] < 0
            or span["end"] <= span["start"]
            or span["end"] > len(text)
            or text[span["start"]:span["end"]] != span["text"]
        ):
            raise ValueError("Span offsets do not match the input text.")
        if span["start"] < previous_end:
            raise ValueError("Overlapping spans cannot be redacted deterministically.")
        previous_end = span["end"]
    result = text
    for span in reversed(ordered):
        result = (
            result[:span["start"]]
            + f"[{span['category']}]"
            + result[span["end"]:]
        )
    return result

