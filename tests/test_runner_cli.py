import json
import os
import subprocess
import sys

import pytest

from llm_bench.benchmarking.runner import RunConfig, run_benchmark
from llm_bench.cli import main


class FakeOllama:
    def __init__(self, failures=0):
        self.failures = failures
        self.calls = 0
        self.stops = []

    def model_info(self, model):
        return {"model": model}

    def stop(self, model):
        self.stops.append(model)
        return True

    def generate(self, model, prompt):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("temporary")
        return {"tokens_per_second": 5.0, "wall_seconds": 1.0, "seconds": .5,
                "input_tokens": 2, "output_tokens": 3, "answer": "ok",
                "ollama_metrics_raw": "metrics"}


def config(path, **changes):
    values = {"models": ["m"], "prompts": [{"id": "p", "prompt": "hi", "category": "c",
        "difficulty": "easy"}], "output": path, "warmup": 0, "repetitions": 1,
        "retries": 1, "reset_every": 1}
    values.update(changes)
    return RunConfig(**values)


def test_runner_success_retry_reset_and_schema(tmp_path):
    fake = FakeOllama(failures=1)
    report = run_benchmark(config(tmp_path / "result.json"), fake)
    assert report["schema_version"] == 5 and report["status"] == "completed"
    assert len(report["samples"]) == 1 and len(report["errors"]) == 1
    assert report["resets"][0]["reason"] == "periodic"
    assert "summary" not in report


def test_runner_exhaustion_and_failure_checkpoint(tmp_path):
    report = run_benchmark(config(tmp_path / "skip.json", retries=0), FakeOllama(failures=1))
    assert not report["samples"] and report["errors"][0]["exhausted"]
    class Broken(FakeOllama):
        def model_info(self, model):
            raise RuntimeError("fatal")
    with pytest.raises(RuntimeError):
        run_benchmark(config(tmp_path / "failed.json"), Broken())


@pytest.mark.parametrize("command", ["run", "rate", "report"])
def test_cli_help(command):
    environment = os.environ | {"PYTHONPATH": "src"}
    result = subprocess.run([sys.executable, "-m", "llm_bench.cli", command, "--help"],
                            capture_output=True, text=True, env=environment, check=False)
    assert result.returncode == 0 and "usage:" in result.stdout


def test_cli_report_default_name(tmp_path):
    source = tmp_path / "result.json"
    source.write_text(json.dumps({"summary": {"m": {"tokens_per_second_mean": 2, "samples": 1}}}))
    assert main(["report", str(source)]) == 0
    assert source.with_suffix(".html").exists()


def test_cli_bad_input_exit_code(tmp_path):
    assert main(["report", str(tmp_path / "missing.json")]) == 1
