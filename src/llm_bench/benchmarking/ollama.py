"""Ollama command adapter and verbose metric parsing."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .telemetry import system_snapshot


def parse_count(metrics: str, name: str) -> int:
    match = re.search(rf"(?m)^{re.escape(name)}:\s+(\d+)\s+token", metrics)
    if not match:
        raise RuntimeError(f"Ollama did not report {name}")
    return int(match.group(1))


def parse_duration_ns(metrics: str, name: str) -> int | None:
    match = re.search(rf"(?m)^{re.escape(name)}:\s+(.+)$", metrics)
    if not match:
        return None
    units = {"ns": 1, "µs": 1_000, "us": 1_000, "ms": 1_000_000,
             "s": 1_000_000_000, "m": 60_000_000_000, "h": 3_600_000_000_000}
    parts = re.findall(r"([0-9]+(?:\.[0-9]+)?)(ns|µs|us|ms|s|m|h)", match.group(1))
    return round(sum(float(amount) * units[unit] for amount, unit in parts)) if parts else None


def parse_rate(metrics: str, name: str) -> float | None:
    match = re.search(rf"(?m)^{re.escape(name)}:\s+([0-9.]+)\s+tokens/s", metrics)
    return float(match.group(1)) if match else None


class OllamaAdapter:
    def __init__(self, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run):
        self._run = run

    def generate(self, model: str, prompt: str) -> dict[str, Any]:
        started_at = datetime.now(UTC).isoformat()
        before = system_snapshot()
        started = time.perf_counter()
        result = self._run(["ollama", "run", model, prompt, "--verbose", "--hidethinking",
                            "--nowordwrap"], text=True, capture_output=True)
        wall = time.perf_counter() - started
        after = system_snapshot()
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "ollama run failed")
        output_tokens = parse_count(result.stderr, "eval count")
        rate = parse_rate(result.stderr, "eval rate")
        if rate is None:
            raise RuntimeError("Ollama did not report eval rate")
        durations = {name.replace(" ", "_") + "_ns": parse_duration_ns(result.stderr, name)
                     for name in ("total duration", "load duration", "prompt eval duration",
                                  "eval duration")}
        eval_ns = durations["eval_duration_ns"]
        return {"started_at": started_at, "finished_at": datetime.now(UTC).isoformat(),
                "input_tokens": parse_count(result.stderr, "prompt eval count"),
                "output_tokens": output_tokens,
                "seconds": eval_ns / 1e9 if eval_ns is not None else output_tokens / rate,
                "wall_seconds": wall, "tokens_per_second": rate,
                "prompt_tokens_per_second": parse_rate(result.stderr, "prompt eval rate"),
                **durations, "system_before": before, "system_after": after,
                "ollama_metrics_raw": result.stderr.strip(),
                "answer": re.sub(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", result.stdout).strip()}

    def stop(self, model: str) -> bool:
        return self._run(["ollama", "stop", model], text=True, capture_output=True).returncode == 0

    def model_info(self, model: str) -> Any:
        result = self._run(["ollama", "show", model, "--json"], text=True, capture_output=True)
        if result.returncode:
            return None
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            return {"raw": result.stdout.strip()}
