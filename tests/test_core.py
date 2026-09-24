import json

import pytest

from llm_bench.benchmarking.ollama import parse_count, parse_duration_ns, parse_rate
from llm_bench.benchmarking.telemetry import system_snapshot
from llm_bench.benchmarking.validation import load_prompts, validate_models
from llm_bench.models import write_json_atomic
from llm_bench.reporting.analysis import distribution, score_models


def test_validation(tmp_path):
    assert validate_models(["a:1", "a:1", "b"]) == ["a:1", "b"]
    with pytest.raises(ValueError):
        validate_models(["bad tag"])
    source = tmp_path / "prompts.json"
    source.write_text(json.dumps([{"prompt": "hello", "difficulty": "easy"}]))
    assert load_prompts(source)[0] == {"id": "0", "category": "uncategorized",
                                       "difficulty": "easy", "prompt": "hello"}


def test_ollama_metric_parsing():
    metrics = "prompt eval count: 12 token(s)\neval count: 5 token(s)\neval duration: 1m2.5s\neval rate: 8.25 tokens/s"
    assert parse_count(metrics, "eval count") == 5
    assert parse_duration_ns(metrics, "eval duration") == 62_500_000_000
    assert parse_rate(metrics, "eval rate") == 8.25
    assert parse_rate(metrics, "missing") is None


def test_distribution_and_scoring_policy():
    assert distribution([]) is None
    assert distribution([1, 2, 3])["median"] == 2
    assert distribution([4])["stdev"] == 0
    summaries = {"fast": {"samples": 2, "tokens_per_second_mean": 20,
                            "tokens_per_second": {"stdev": 2}},
                 "slow": {"samples": 1, "tokens_per_second_mean": 10,
                            "tokens_per_second": {"stdev": 0}}}
    rows = score_models(summaries)
    assert rows[0]["model"] == "fast"
    assert rows[0]["formula"].startswith("70%")
    summaries["fast"].update(gemini_overall_mean=5, gemini_rated_samples=2)
    summaries["slow"].update(gemini_overall_mean=10, gemini_rated_samples=1)
    assert score_models(summaries)[0]["formula"].startswith("40%")


def test_atomic_write_and_telemetry(tmp_path):
    target = tmp_path / "nested" / "result.json"
    write_json_atomic(target, {"snowman": "☃"})
    assert json.loads(target.read_text()) == {"snowman": "☃"}
    assert not list(target.parent.glob(".*.tmp"))
    snapshot = system_snapshot()
    assert isinstance(snapshot["load_average"], list)
    assert "timestamp" in snapshot
