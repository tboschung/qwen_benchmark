#!/usr/bin/env python3
"""Print a clean model ranking from a benchmark log or result file."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def last_json_value(text: str) -> Any:
    """Return the final complete JSON value in a mixed text/JSON log."""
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


def model_summaries(value: Any) -> dict[str, dict[str, Any]]:
    """Accept the log's summary object or a complete benchmark report."""
    if not isinstance(value, dict):
        raise ValueError("benchmark result must be a JSON object")
    summaries = value.get("summaries", value.get("summary", value))
    if not isinstance(summaries, dict):
        raise ValueError("benchmark result does not contain model summaries")
    models = {
        str(name): summary
        for name, summary in summaries.items()
        if isinstance(summary, dict)
        and ("tokens_per_second_mean" in summary
             or isinstance(summary.get("tokens_per_second"), dict))
    }
    if not models:
        raise ValueError("no model summaries found")
    return models


def number(summary: dict[str, Any], key: str, nested: str | None = None) -> float | None:
    value = summary.get(key)
    if value is None and nested:
        group = summary.get(nested)
        value = group.get(key) if isinstance(group, dict) else None
    return float(value) if isinstance(value, (int, float)) else None


def format_number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_seconds(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 60:
        return f"{value:.1f}s"
    minutes, seconds = divmod(value, 60)
    return f"{int(minutes)}m {seconds:02.0f}s"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def render_ranking(summaries: dict[str, dict[str, Any]], source: Path) -> str:
    rows = []
    for model, summary in summaries.items():
        mean = number(summary, "tokens_per_second_mean")
        median = number(summary, "tokens_per_second_median")
        rows.append({
            "model": model,
            "mean": mean if mean is not None else number(summary, "mean", "tokens_per_second"),
            "median": median if median is not None else number(summary, "median", "tokens_per_second"),
            "wall": number(summary, "mean", "wall_seconds"),
            "samples": summary.get("samples", 0),
            "quality": number(summary, "gemini_overall_mean"),
            "rated_samples": summary.get("gemini_rated_samples", 0),
            "speed_stdev": number(summary, "stdev", "tokens_per_second"),
        })

    fastest = max((row["mean"] or 0 for row in rows), default=0)
    most_samples = max((row["samples"] for row in rows
                        if isinstance(row["samples"], int)), default=0)
    show_quality = any(row["quality"] is not None for row in rows)
    for row in rows:
        mean = row["mean"] or 0
        row["speed_score"] = clamp(mean / fastest) if fastest else 0
        deviation = row["speed_stdev"]
        row["consistency_score"] = clamp(1 - deviation / mean) if mean and deviation is not None else 1
        samples = row["samples"] if isinstance(row["samples"], int) else 0
        row["coverage_score"] = clamp(samples / most_samples) if most_samples else 0
        if row["quality"] is not None:
            quality_score = clamp(row["quality"] / 10)
            row["overall"] = 100 * (
                .40 * row["speed_score"] + .40 * quality_score
                + .10 * row["consistency_score"] + .10 * row["coverage_score"]
            )
        else:
            # Do not invent a quality score. Reweight the measurable factors when
            # this report was produced without Gemini judging.
            row["overall"] = 100 * (
                .70 * row["speed_score"] + .15 * row["consistency_score"]
                + .15 * row["coverage_score"]
            )

    rows.sort(key=lambda row: (row["overall"], row["mean"] or 0), reverse=True)
    headers = ["#", "Model", "Overall", "Avg tok/s", "Median", "Stable", "Avg time", "Samples"]
    if show_quality:
        headers.insert(5, "Quality")

    table = []
    for rank, row in enumerate(rows, 1):
        cells = [str(rank), row["model"], f'{row["overall"]:.1f}',
                 format_number(row["mean"]), format_number(row["median"]),
                 f'{100 * row["consistency_score"]:.0f}%',
                 format_seconds(row["wall"]), str(row["samples"])]
        if show_quality:
            rated = row["rated_samples"]
            quality = format_number(row["quality"])
            cells.insert(5, f"{quality} ({rated})" if row["quality"] is not None else "-")
        table.append(cells)

    widths = [max(len(headers[i]), *(len(row[i]) for row in table))
              for i in range(len(headers))]

    def line(cells: list[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) if i == 1 else cell.rjust(widths[i])
                         for i, cell in enumerate(cells))

    divider = "  ".join("-" * width for width in widths)
    return "\n".join([
        f"Benchmark leaderboard ({source})",
        "Ranked by overall rating (higher is better). Quality shows Gemini score and rated samples.",
        "", line(headers), divider, *(line(row) for row in table),
        "",
        ("Overall rating: 40% generation speed + 40% output quality + "
         "10% speed consistency + 10% sample coverage."
         if show_quality else
         "Overall rating: 70% generation speed + 15% speed consistency + "
         "15% sample coverage (quality was not rated)."),
        ("Speed is relative to the fastest model; consistency is 1 - (speed stdev / mean); "
         "coverage is relative to the largest sample count."),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_file", nargs="?", type=Path, default=Path("benchmark.log"),
                        help="benchmark log or JSON result (default: benchmark.log)")
    args = parser.parse_args()
    try:
        value = last_json_value(args.result_file.read_text(encoding="utf-8"))
        print(render_ranking(model_summaries(value), args.result_file))
    except (OSError, UnicodeError, ValueError) as error:
        print(f"{args.result_file}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
