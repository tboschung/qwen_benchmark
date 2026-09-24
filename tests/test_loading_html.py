import json

import pytest

from llm_bench.reporting.analysis import analyze
from llm_bench.reporting.html import render_html
from llm_bench.reporting.loader import last_json_value, load_result


def sample_report(version=5):
    return {"schema_version": version, "status": "completed", "settings": {"warmup": 1},
            "prompts": [{"id": "p<script>", "prompt": "escape <&>"}],
            "samples": [{"sample_index": 1, "model": "m<&>", "prompt_id": "p<script>",
                "category": "cat", "difficulty": "easy", "tokens_per_second": 10,
                "wall_seconds": 2, "seconds": 1, "input_tokens": 2, "output_tokens": 3,
                "answer": "answer </script><b>", "ollama_metrics_raw": "eval rate: 10 tokens/s"}],
            "resets": [{"reason": "periodic"}], "errors": [{"message": "oops"}],
            "system": {"initial_snapshot": {"temperatures_c": {"cpu": 42}}},
            "model_info": {"m<&>": {"size": 3}}}


def test_schema_v5_and_v4_and_mixed_log(tmp_path):
    for version in (4, 5):
        path = tmp_path / f"v{version}.json"
        path.write_text(json.dumps(sample_report(version)))
        loaded = load_result(path)
        assert loaded["samples"][0]["model"] == "m<&>"
        if version == 4:
            assert loaded["configuration"] == {"warmup": 1}
    mixed = tmp_path / "mixed.log"
    mixed.write_text("noise\n{bad\n" + json.dumps({"m": {"tokens_per_second_mean": 2, "samples": 1}}))
    assert load_result(mixed)["status"] == "legacy"
    assert last_json_value("noise\n{}\n") == {}


def test_legacy_malformed_and_raw_samples_take_precedence(tmp_path):
    legacy = tmp_path / "old.json"
    legacy.write_text(json.dumps({"summary": {"old": {"tokens_per_second_mean": 100, "samples": 9}}}))
    assert analyze(load_result(legacy))["leaderboard"][0]["model"] == "old"
    report = sample_report()
    report["summary"] = {"wrong": {"tokens_per_second_mean": 999, "samples": 99}}
    assert analyze(report)["leaderboard"][0]["model"] == "m<&>"
    broken = tmp_path / "broken"
    broken.write_text("not json")
    with pytest.raises(ValueError):
        load_result(broken)


def test_html_sections_filters_order_and_escaping():
    report = sample_report()
    report["samples"].append({**report["samples"][0], "sample_index": 2, "model": "a-model"})
    page = render_html(report)
    for phrase in ("Run status", "Configuration", "Model leaderboard", "Throughput comparison",
                   "Category breakdown", "Difficulty breakdown", "Prompt breakdown",
                   "Per-sample diagnostics", "Environment and model metadata", "Resets and errors"):
        assert phrase in page
    assert "data-search=" in page and "Filter model" in page
    assert "answer &lt;/script&gt;&lt;b&gt;" in page
    assert "m&lt;&amp;&gt;" in page
    assert page.index("a-model") < page.index("m&lt;&amp;&gt;")


def test_html_missing_data_message():
    page = render_html({"status": "interrupted", "samples": [], "summary": {}})
    assert "Per-sample data unavailable" in page
    assert "Throughput unavailable" in page

