"""Benchmark orchestration with checkpointing and injectable adapters."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_bench.models import SCHEMA_VERSION, write_json_atomic

from .ollama import OllamaAdapter
from .rating import judge
from .telemetry import system_info, system_snapshot


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class RunConfig:
    models: list[str]
    prompts: list[dict[str, Any]]
    output: Path
    prompts_path: Path | None = None
    repetitions: int = 3
    warmup: int = 1
    retries: int = 2
    reset_every: int = 8
    gemini_model: str | None = None
    gemini_delay: float = 0.0

    def validate(self) -> None:
        if self.repetitions < 1 or min(self.warmup, self.retries, self.reset_every) < 0:
            raise ValueError("Repetitions must be positive; warmup, retries, and reset-every cannot be negative")


def _attempt(adapter: Any, model: str, prompt: str, retries: int) -> tuple[Any, list[dict[str, Any]]]:
    errors = []
    for attempt in range(1, retries + 2):
        try:
            return adapter.generate(model, prompt), errors
        except Exception as error:
            errors.append({"timestamp": _now(), "type": type(error).__name__, "message": str(error),
                           "attempt": attempt, "exhausted": attempt > retries})
            adapter.stop(model)
    return None, errors


def run_benchmark(config: RunConfig, adapter: Any | None = None,
                  rating_client: Any | None = None) -> dict[str, Any]:
    config.validate()
    backend = adapter or OllamaAdapter()
    prompt_records = [{**prompt, "sha256": hashlib.sha256(prompt["prompt"].encode()).hexdigest(),
                       "character_count": len(prompt["prompt"])} for prompt in config.prompts]
    settings = asdict(config)
    settings.pop("prompts")
    settings["output"] = str(config.output)
    settings["prompts_path"] = str(config.prompts_path) if config.prompts_path else None
    report: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "status": "running",
        "created_at": _now(), "completed_at": None, "configuration": settings,
        "system": system_info(), "model_info": {model: backend.model_info(model) for model in config.models},
        "prompts": prompt_records, "warmups": [], "samples": [], "resets": [], "errors": []}
    write_json_atomic(config.output, report)
    sample_index = 0
    active_model = None
    try:
        for model in config.models:
            active_model = model
            measured = 0
            for warmup_index in range(1, config.warmup + 1):
                generation, errors = _attempt(backend, model, config.prompts[0]["prompt"], config.retries)
                for error in errors:
                    error.update({"phase": "warmup", "model": model, "warmup": warmup_index,
                                  "prompt_id": config.prompts[0]["id"]})
                report["errors"].extend(errors)
                if generation:
                    report["warmups"].append({"model": model, "warmup": warmup_index,
                        "prompt_id": config.prompts[0]["id"], **generation})
                write_json_atomic(config.output, report)
            for prompt in config.prompts:
                for repetition in range(1, config.repetitions + 1):
                    sample_index += 1
                    generation, errors = _attempt(backend, model, prompt["prompt"], config.retries)
                    for error in errors:
                        error.update({"phase": "sample", "model": model, "sample_index": sample_index,
                                      "prompt_id": prompt["id"], "repetition": repetition})
                    report["errors"].extend(errors)
                    if generation:
                        sample = {"sample_index": sample_index, "model": model,
                            "prompt_id": prompt["id"], "category": prompt["category"],
                            "difficulty": prompt["difficulty"], "repetition": repetition, **generation}
                        if rating_client and config.gemini_model:
                            try:
                                sample["rating"] = judge(rating_client, config.gemini_model,
                                                         prompt["prompt"], sample["answer"])
                            except Exception as error:
                                sample["rating"] = {"error": f"{type(error).__name__}: {error}"}
                            if config.gemini_delay:
                                time.sleep(config.gemini_delay)
                        report["samples"].append(sample)
                        measured += 1
                    write_json_atomic(config.output, report)
                    if generation and config.reset_every and measured >= config.reset_every:
                        report["resets"].append({"timestamp": _now(), "model": model,
                            "after_sample_index": sample_index, "reason": "periodic",
                            "successful": backend.stop(model)})
                        measured = 0
                        write_json_atomic(config.output, report)
            backend.stop(model)
        active_model = None
    except BaseException as error:
        if active_model:
            backend.stop(active_model)
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["errors"].append({"timestamp": _now(), "type": type(error).__name__, "message": str(error)})
        report["system"]["final_snapshot"] = system_snapshot()
        write_json_atomic(config.output, report)
        raise
    report["status"] = "completed"
    report["completed_at"] = _now()
    report["system"]["final_snapshot"] = system_snapshot()
    write_json_atomic(config.output, report)
    return report
