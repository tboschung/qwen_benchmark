"""Derived benchmark summaries and the documented composite score policy."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any


def distribution(values: Iterable[float]) -> dict[str, float] | None:
    numbers = sorted(float(value) for value in values)
    if not numbers:
        return None
    percentile = lambda fraction: numbers[round((len(numbers) - 1) * fraction)]
    return {"mean": statistics.fmean(numbers), "median": statistics.median(numbers),
            "min": numbers[0], "max": numbers[-1],
            "stdev": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
            "p05": percentile(0.05), "p95": percentile(0.95)}


def _metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    numeric = lambda key: [item[key] for item in samples if isinstance(item.get(key), (int, float))]
    ratings = [item["rating"]["overall"] for item in samples
               if isinstance(item.get("rating"), dict)
               and isinstance(item["rating"].get("overall"), (int, float))]
    speeds = numeric("tokens_per_second")
    return {"samples": len(samples), "tokens_per_second": distribution(speeds),
            "tokens_per_second_mean": statistics.fmean(speeds) if speeds else None,
            "tokens_per_second_median": statistics.median(speeds) if speeds else None,
            "wall_seconds": distribution(numeric("wall_seconds")),
            "eval_seconds": distribution(numeric("seconds")),
            "prompt_tokens_per_second": distribution(numeric("prompt_tokens_per_second")),
            "total_input_tokens": sum(numeric("input_tokens")),
            "total_output_tokens": sum(numeric("output_tokens")),
            "total_wall_seconds": sum(numeric("wall_seconds")),
            "gemini_overall_mean": statistics.fmean(ratings) if ratings else None,
            "gemini_rated_samples": len(ratings)}


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample.get("model", "unknown"))].append(sample)
    result = {}
    for model in sorted(grouped):
        group = grouped[model]
        summary = _metrics(group)
        for output_key, sample_key, fallback in (("by_category", "category", "uncategorized"),
                                                  ("by_difficulty", "difficulty", "unspecified"),
                                                  ("by_prompt", "prompt_id", "unknown")):
            labels = sorted({str(item.get(sample_key, fallback)) for item in group})
            summary[output_key] = {label: _metrics([item for item in group
                if str(item.get(sample_key, fallback)) == label]) for label in labels}
        result[model] = summary
    return result


def _number(summary: dict[str, Any], key: str, nested: str | None = None) -> float | None:
    value = summary.get(key)
    if value is None and nested and isinstance(summary.get(nested), dict):
        value = summary[nested].get(key)
    return float(value) if isinstance(value, (int, float)) else None


def score_models(summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for model in sorted(summaries):
        summary = summaries[model]
        mean = _number(summary, "tokens_per_second_mean")
        rows.append({"model": model,
            "speed": mean if mean is not None else _number(summary, "mean", "tokens_per_second"),
            "median": _number(summary, "tokens_per_second_median") or _number(summary, "median", "tokens_per_second"),
            "latency": _number(summary, "mean", "wall_seconds"),
            "stdev": _number(summary, "stdev", "tokens_per_second"),
            "quality": _number(summary, "gemini_overall_mean"),
            "rated": summary.get("gemini_rated_samples", 0), "samples": summary.get("samples", 0)})
    fastest = max((row["speed"] or 0 for row in rows), default=0)
    most = max((row["samples"] if isinstance(row["samples"], int) else 0 for row in rows), default=0)
    ratings_exist = any(row["quality"] is not None for row in rows)
    clamp = lambda value: max(0.0, min(1.0, value))
    for row in rows:
        speed = row["speed"] or 0
        row["speed_score"] = clamp(speed / fastest) if fastest else 0
        row["consistency_score"] = clamp(1 - row["stdev"] / speed) if speed and row["stdev"] is not None else 1
        row["coverage_score"] = clamp(row["samples"] / most) if most and isinstance(row["samples"], int) else 0
        if ratings_exist:
            quality = clamp((row["quality"] or 0) / 10)
            row["overall"] = 100 * (.4 * row["speed_score"] + .4 * quality +
                                      .1 * row["consistency_score"] + .1 * row["coverage_score"])
            row["formula"] = "40% speed + 40% quality + 10% consistency + 10% coverage"
        else:
            row["overall"] = 100 * (.7 * row["speed_score"] + .15 * row["consistency_score"] +
                                      .15 * row["coverage_score"])
            row["formula"] = "70% speed + 15% consistency + 15% coverage"
    return sorted(rows, key=lambda row: (-row["overall"], -(row["speed"] or 0), row["model"]))


def analyze(report: dict[str, Any]) -> dict[str, Any]:
    samples = report.get("samples", [])
    summaries = summarize_samples(samples) if samples else report.get("summary", {})
    summaries = summaries if isinstance(summaries, dict) else {}
    return {"summaries": summaries, "leaderboard": score_models(summaries)}
