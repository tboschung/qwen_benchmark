# Local-model speed and quality benchmark

This benchmark runs local language models through Ollama, performs a warm-up, measures generated-token throughput, and can ask Gemini to rate each answer. The Gemini API key is read from the environment and is never saved in the results.

## Install

Install Ollama and pull the models you want to benchmark:

```bash
ollama pull phi4-mini:3.8b
ollama pull llama3.2:3b
ollama pull deepseek-r1:1.5b
ollama pull qwen2.5-coder:1.5b
ollama pull qwen3.5:4b-q4_K_M
ollama pull qwen3.5:2b-q4_K_M
ollama pull qwen3:0.6b
ollama pull qwen3:4b
ollama pull qwen3:1.7b
python3 -m pip install -r requirements.txt  # only needed for Gemini ratings
```

## Speed-only benchmark

```bash
python3 benchmark.py --warmup 1 --repetitions 3
```

With no `--model` arguments, the benchmark runs all nine models listed above. Pass one or more `--model` arguments to run a subset or a custom model. Each tag is passed directly to `ollama run`, so no model paths are needed. Ollama manages model loading, quantization, and GPU/CPU placement.

Each `ollama run` invocation is stateless, so conversational context is never reused between samples. By default the runner also calls `ollama stop` after every eight measured generations, releasing the resident runner and its KV/runtime allocations, and always unloads after an error or at the end of a model. Set `--reset-every N` to change the cadence or `--reset-every 0` to retain the model until its benchmark finishes. Resets are recorded in the report; the first sample afterward includes loading in `wall_seconds`, while token evaluation rate remains separate.

A failed Ollama generation is retried twice by default, unloading the model between attempts. After retries are exhausted, that warm-up or sample is recorded in `errors`, skipped, and the rest of the benchmark continues. Change this with `--retries N`; `--retries 0` skips immediately after the first failure.

The default `prompts.json` suite contains 16 longer tasks across instruction following, mathematics, logic, coding, debugging, data engineering, systems design, scientific reasoning, data analysis, security, summarization, multilingual writing, decision making, algorithms, and software architecture. Prompts are labeled `easy`, `medium`, `hard`, or `expert`; these labels are copied into every sample and used for per-category and per-difficulty summaries. Because this suite is substantially longer than the original three prompts, use `--repetitions 1` for a quick comparison.

Select models with repeatable `--model` flags and difficulty levels with repeatable `--difficulty` flags. For example, this runs only hard and expert prompts against three models:

```bash
python3 benchmark.py \
  --model qwen3.5:4b-q4_K_M \
  --model phi4-mini:3.8b \
  --model llama3.2:3b \
  --difficulty hard \
  --difficulty expert \
  --repetitions 1
```

Omitting `--model` selects all default models; omitting `--difficulty` selects all levels.

## Add free-tier Gemini ratings

Create a key in Google AI Studio and set it only in the current shell:

```bash
export GEMINI_API_KEY='your-key-here'

python3 benchmark.py \
  --gemini \
  --gemini-delay 4
```

The default judge is `gemini-3.5-flash-lite`. Use `--gemini-model MODEL` if a different free-tier model is available to your account. Free-tier quotas vary by project; `--gemini-delay` helps avoid request-rate limits. Rating failures are stored in the JSON without discarding local speed results.

If Gemini rating failed but the local benchmark completed, rerun only the ratings:

```bash
python3 benchmark.py --rerate benchmark_results.json --gemini-delay 4
```

This reads the key from `GEMINI_API_KEY`, then `GOOGLE_API_KEY`, and otherwise from `/etc/apikeys/geminikey.txt`. Override the file with `--gemini-key-file PATH`. The key is never written to the results. Existing ratings are replaced, summaries are recalculated, and the file is saved after every request so completed ratings survive an interruption.

## Output and measurement

Results default to `benchmark_results.json` and contain:

- every generated answer and its prompt ID;
- the full prompt suite (including text, category, difficulty, character count, and SHA-256);
- every warm-up and measured answer with UTC/monotonic timestamps;
- input/output token counts, prompt/evaluation throughput, and wall-clock duration;
- Ollama's total, model-load, prompt-evaluation, and generation durations in nanoseconds;
- the original raw verbose metrics so future parsers can recover fields not yet known;
- before/after load averages, memory, child-process resource usage, temperatures, and CPU frequencies where the OS exposes them;
- OS, CPU, Python, Ollama, and full per-model metadata;
- Gemini subscores, explanations, request usage metadata, request latency, and failures;
- distributions (mean, median, min, max, standard deviation, p05, and p95) per model, category, difficulty, and prompt.

Throughput and token counts come from `ollama run --verbose`. The separate wall-clock duration includes command and model-loading overhead; the `seconds` and `tokens_per_second` values describe Ollama's token evaluation. The JSON is atomically checkpointed after every warm-up and measured sample, starts with `status: "running"`, and is marked `completed`, `failed`, or `interrupted`, so a long run retains all finished work if it stops early. System counters are snapshots rather than high-frequency traces, keeping measurement overhead small.

For fair comparisons, keep prompts, Ollama model settings, power mode, clocks, and thermal conditions fixed. On the Jetson, adequate cooling and `tegrastats` in another terminal help identify thermal throttling.

Useful options:

```text
--output another-result-file.json
--model qwen3:4b
--model qwen3.5:2b-q4_K_M --model phi4-mini:3.8b
--difficulty medium
--difficulty hard --difficulty expert
--prompts custom-prompts.json
--reset-every 8
--retries 2
```

Custom prompt files use objects with `id`, `category`, `difficulty`, and `prompt` fields. Difficulty must be `easy`, `medium`, `hard`, or `expert`; category is a free-form non-empty string. For compatibility, missing category and difficulty fields are recorded as `uncategorized` and `unspecified`.
