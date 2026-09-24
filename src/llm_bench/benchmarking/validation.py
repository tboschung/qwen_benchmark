"""Input validation for benchmark runs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Any

DEFAULT_MODELS = [
    "phi4-mini:3.8b", "llama3.2:3b", "deepseek-r1:1.5b", "qwen2.5-coder:1.5b",
    "qwen3.5:4b-q4_K_M", "qwen3.5:2b-q4_K_M", "qwen3:0.6b", "qwen3:4b",
    "qwen3:1.7b",
]
DIFFICULTIES = {"easy", "medium", "hard", "expert", "unspecified"}
DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[3] / "prompts.json"


def validate_models(values: Iterable[str]) -> list[str]:
    models: list[str] = []
    for raw in values:
        value = raw.strip()
        if not value or value.startswith("-") or any(char.isspace() for char in value):
            raise ValueError(f"Invalid Ollama model tag: {raw!r}")
        if value not in models:
            models.append(value)
    if not models:
        raise ValueError("At least one model is required")
    return models


def load_prompts(path: Path | None, difficulties: Iterable[str] | None = None) -> list[dict[str, Any]]:
    source = path or DEFAULT_PROMPTS_PATH
    if path is None and not source.exists():
        text = files("llm_bench").joinpath("prompts.json").read_text(encoding="utf-8")
    else:
        text = source.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, list) or not data:
        raise ValueError("Prompts must be a non-empty JSON list")
    prompts = []
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Prompt {index} needs a string 'prompt' field")
        category = item.get("category", "uncategorized")
        difficulty = item.get("difficulty", "unspecified")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Prompt {index} needs a non-empty string 'category' field")
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Prompt {index} has invalid difficulty {difficulty!r}")
        prompts.append({"id": str(item.get("id", index)), "category": category.strip(),
                        "difficulty": difficulty, "prompt": item["prompt"]})
    if difficulties:
        selected = set(difficulties)
        prompts = [prompt for prompt in prompts if prompt["difficulty"] in selected]
        if not prompts:
            raise ValueError("No prompts match the selected difficulties")
    return prompts
