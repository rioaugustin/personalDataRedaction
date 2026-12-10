from __future__ import annotations

import json


COMMON_INSTRUCTION = (
    "Protect privacy by removing every sensitive personal-data span. "
    "Preserve all other text, punctuation, whitespace, and language exactly. "
    "Replace each removed span with [CATEGORY], using its supplied PII category. "
)


def user_prompt(text: str, mode: str) -> str:
    if mode == "direct":
        task = "Return only the complete redacted text; do not explain your answer."
    elif mode == "spans":
        task = (
            "Return only a JSON array of objects with exactly these fields: "
            '"text", "category", "start", and "end". Offsets are zero-based '
            "Python character offsets into the original input; end is exclusive. "
            "Include every sensitive span and no others. Do not redact or rewrite "
            "the input. If none are present, return []."
        )
    else:
        raise ValueError(f"Unknown task mode: {mode}")
    return f"{COMMON_INSTRUCTION}{task}\n\nInput:\n{text}"


def training_answer(record: dict, mode: str) -> str:
    if mode == "direct":
        return record["redacted_text"]
    if mode == "spans":
        spans = [
            {
                "text": span["text"],
                "category": span["category"],
                "start": span["start"],
                "end": span["end"],
            }
            for span in record["spans"]
        ]
        return json.dumps(spans, ensure_ascii=False, separators=(",", ":"))
    raise ValueError(f"Unknown task mode: {mode}")

