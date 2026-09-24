"""Command-line interface for benchmark execution, rating, and reporting."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

from .benchmarking.rating import gemini_client, rate_result
from .benchmarking.runner import RunConfig, run_benchmark
from .benchmarking.validation import DEFAULT_MODELS, load_prompts, validate_models
from .reporting.html import render_html
from .reporting.loader import load_result


def _default_result() -> Path:
    return Path("reports") / f"benchmark-{datetime.now().astimezone():%Y%m%d-%H%M%S}.json"


def _rated_path(source: Path) -> Path:
    return source.with_name(f"{source.stem}-rated.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-bench", description="Benchmark local Ollama models")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an Ollama benchmark")
    run.add_argument("--model", action="append", metavar="OLLAMA_TAG")
    run.add_argument("--prompts", type=Path)
    run.add_argument("--difficulty", action="append", choices=("easy", "medium", "hard", "expert"))
    run.add_argument("-o", "--output", type=Path)
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--retries", type=int, default=2)
    run.add_argument("--reset-every", type=int, default=8, metavar="SAMPLES")
    run.add_argument("--gemini", action="store_true")
    run.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    run.add_argument("--gemini-delay", type=float, default=0.0)
    run.add_argument("--gemini-key-file", type=Path, default=Path("/etc/apikeys/geminikey.txt"))
    rate = commands.add_parser("rate", help="add or replace Gemini ratings")
    rate.add_argument("results", type=Path)
    rate.add_argument("--prompts", type=Path)
    rate.add_argument("-o", "--output", type=Path)
    rate.add_argument("--in-place", action="store_true")
    rate.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    rate.add_argument("--gemini-delay", type=float, default=0.0)
    rate.add_argument("--gemini-key-file", type=Path, default=Path("/etc/apikeys/geminikey.txt"))
    report = commands.add_parser("report", help="create a portable offline HTML report")
    report.add_argument("results", type=Path)
    report.add_argument("-o", "--output", type=Path)
    return parser


def _run(args: argparse.Namespace) -> None:
    if not shutil.which("ollama"):
        raise RuntimeError("ollama was not found on PATH")
    output = args.output or _default_result()
    prompts = load_prompts(args.prompts, args.difficulty)
    models = validate_models(args.model or DEFAULT_MODELS)
    client = gemini_client(args.gemini_key_file) if args.gemini else None
    config = RunConfig(models=models, prompts=prompts, output=output, prompts_path=args.prompts,
        repetitions=args.repetitions, warmup=args.warmup, retries=args.retries,
        reset_every=args.reset_every, gemini_model=args.gemini_model if args.gemini else None,
        gemini_delay=args.gemini_delay)
    result = run_benchmark(config, rating_client=client)
    print(f"{len(result['samples'])} samples written to {output}")


def _rate(args: argparse.Namespace) -> None:
    if args.in_place and args.output:
        raise ValueError("--in-place and --output cannot be used together")
    output = args.results if args.in_place else (args.output or _rated_path(args.results))
    result = rate_result(args.results, output, model=args.gemini_model, delay=args.gemini_delay,
                         prompts_path=args.prompts, key_file=args.gemini_key_file)
    print(f"{len(result['samples'])} ratings written to {output}")


def _report(args: argparse.Namespace) -> None:
    output = args.output or args.results.with_suffix(".html")
    result = load_result(args.results)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(result, str(args.results)), encoding="utf-8")
    print(f"Report written to {output}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        {"run": _run, "rate": _rate, "report": _report}[args.command](args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
