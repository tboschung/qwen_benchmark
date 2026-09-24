# llm-bench

`llm-bench` measures local Ollama models, optionally rates answers with Gemini, and creates
portable offline HTML reports. Execution records raw facts; reporting derives summaries.

## Installation

Python 3.11+ and Ollama are required.

```bash
python -m pip install .
python -m pip install '.[gemini]'  # optional Gemini ratings
python -m pip install '.[dev]'     # pytest and Ruff
```

## Commands

Run the default model suite or select models and difficulty levels:

```bash
llm-bench run --model qwen3:4b --model llama3.2:3b --repetitions 1
llm-bench run --difficulty hard --difficulty expert --gemini
```

Results default to timestamped JSON files under `reports/`. Useful controls include
`--prompts`, `--output`, `--warmup`, `--repetitions`, `--retries`, and `--reset-every`.
Set `--reset-every 0` to disable periodic model unloads.

Add or replace ratings in an existing result:

```bash
export GEMINI_API_KEY='your-key'
llm-bench rate reports/benchmark-20260925-120000.json
llm-bench rate result.json --in-place --gemini-delay 4
```

The default is `<stem>-rated.json`; `--in-place` explicitly replaces the input. Embedded
prompt text is preferred, with `--prompts` available for older files. The API key is read
from `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `--gemini-key-file` and is never stored.

Create an HTML report beside the result, or choose its path:

```bash
llm-bench report result.json
llm-bench report result.json -o comparison.html
```

The report is one self-contained file with no CDN dependency. It includes run and host
metadata, leaderboard and score policy, performance and quality comparisons, breakdowns,
filterable samples, raw answers and Ollama metrics, telemetry, resets, and errors.

## Schema and scoring

Schema version 5 stores raw configuration, embedded prompts, warm-ups, samples, resets,
errors, system snapshots, and model metadata. Derived summaries stay out of new benchmark
data and are calculated when reporting. The loader also accepts schema-v4 reports, legacy
summary-only JSON, and the last complete JSON value in a mixed log. Valid interrupted
checkpoints remain reportable; unavailable historical fields are identified clearly.

With ratings, the composite is 40% speed, 40% quality, 10% consistency, and 10% coverage.
Without ratings it is 70% speed, 15% consistency, and 15% coverage. Speed is relative to
the fastest model, consistency is `1 - stdev / mean` (clamped), and coverage is relative
to the largest model sample count.

Custom prompt files contain a non-empty JSON list. Each item requires `prompt`; `id`,
`category`, and `difficulty` are supported. Difficulty may be `easy`, `medium`, `hard`, or
`expert`; absent category and difficulty become `uncategorized` and `unspecified`.

## Architecture

- `llm_bench.benchmarking`: validation, Ollama parsing, telemetry, rating, and orchestration.
- `llm_bench.reporting`: compatibility loading, aggregation/scoring, and HTML rendering.
- `llm_bench.models`: schema constants and atomic JSON persistence.
- `llm_bench.cli`: argument parsing and service invocation.

Run contributor checks with `pytest` and `ruff check .`.
