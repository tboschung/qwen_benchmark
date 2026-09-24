"""Compatibility loading for current, historical, and mixed-log results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def last_json_value(text: str) -> Any:
    decoder = json.JSONDecoder()
    starts = [index for index, char in enumerate(text)
              if char in "{[" and (index == 0 or text[index - 1] == "\n")]
    for start in reversed(starts):
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if not text[end:].strip():
            return value
    raise ValueError("no complete JSON result found at the end of the file")


def normalize_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("benchmark result must be a JSON object")
    result = dict(value)
    version = result.get("schema_version")
    if version not in (None, 4, 5):
        raise ValueError(f"unsupported benchmark schema version: {version}")
    if version in (4, 5):
        samples = result.get("samples", [])
        if not isinstance(samples, list):
            raise ValueError("benchmark samples must be a list")
        if version == 4 and "configuration" not in result:
            result["configuration"] = result.get("settings", {})
        result.setdefault("status", "unknown")
        result.setdefault("prompts", [])
        result.setdefault("warmups", [])
        result.setdefault("resets", [])
        result.setdefault("errors", [])
        return result
    summaries = result.get("summaries", result.get("summary", result))
    if not isinstance(summaries, dict) or not any(isinstance(item, dict) for item in summaries.values()):
        raise ValueError("no model summaries found")
    return {"schema_version": None, "status": "legacy", "summary": summaries,
            "samples": [], "prompts": [], "warmups": [], "resets": [], "errors": [],
            "configuration": {}, "system": {}, "model_info": {}}


def load_result(path: Path) -> dict[str, Any]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"could not read {path}: {error}") from error
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = last_json_value(text)
    return normalize_result(value)

