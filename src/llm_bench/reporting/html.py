"""Dependency-free, self-contained HTML benchmark report."""

from __future__ import annotations

import html
import json
from typing import Any

from .analysis import analyze


def _h(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "Unavailable"


def _json(value: Any) -> str:
    return _h(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _cards(title: str, values: dict[str, Any], empty: str) -> str:
    def display(value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, default=str)
        return str(value)
    body = "".join(f"<div class='card'><span>{_h(key.replace('_', ' ').title())}</span>"
                   f"<strong>{_h(display(value))}</strong></div>" for key, value in values.items()
                   if value is not None)
    return f"<section><h2>{_h(title)}</h2><div class='cards'>{body or f'<p class=muted>{_h(empty)}</p>'}</div></section>"


def render_html(report: dict[str, Any], source_name: str = "benchmark result") -> str:
    analysis = analyze(report)
    rows = analysis["leaderboard"]
    formula = rows[0]["formula"] if rows else "Unavailable: no model summaries"
    leaderboard = "".join(
        f"<tr><td>{rank}</td><td>{_h(row['model'])}</td><td>{row['overall']:.1f}</td>"
        f"<td>{_fmt(row['speed'])}</td><td>{_fmt(row['latency'])}</td>"
        f"<td>{_fmt(row['quality'])}</td><td>{_fmt(100 * row['consistency_score'], 0)}%</td>"
        f"<td>{_h(row['samples'])}</td></tr>" for rank, row in enumerate(rows, 1))
    if not leaderboard:
        leaderboard = "<tr><td colspan=8 class=muted>No model data available.</td></tr>"
    maximum = max((row["speed"] or 0 for row in rows), default=0)
    bars = "".join(f"<g transform='translate(0 {index * 34})'><text x='0' y='17'>{_h(row['model'])}</text>"
        f"<rect x='180' y='2' width='{(row['speed'] or 0) / maximum * 500 if maximum else 0:.1f}' height='20'/>"
        f"<text x='690' y='17'>{_fmt(row['speed'])} tok/s</text></g>" for index, row in enumerate(rows))
    breakdowns = []
    for grouping, label in (("by_category", "Category"), ("by_difficulty", "Difficulty"),
                            ("by_prompt", "Prompt")):
        entries = []
        for model, summary in sorted(analysis["summaries"].items()):
            if not isinstance(summary, dict):
                continue
            for name, metric in sorted(summary.get(grouping, {}).items()):
                entries.append(f"<tr><td>{_h(model)}</td><td>{_h(name)}</td>"
                    f"<td>{_fmt(metric.get('tokens_per_second_mean'))}</td>"
                    f"<td>{_fmt(metric.get('gemini_overall_mean'))}</td>"
                    f"<td>{_h(metric.get('samples', 0))}</td></tr>")
        breakdowns.append(f"<section><h2>{label} breakdown</h2><table><thead><tr><th>Model</th>"
            f"<th>{label}</th><th>Throughput</th><th>Quality</th><th>Samples</th></tr></thead>"
            f"<tbody>{''.join(entries) or '<tr><td colspan=5 class=muted>Unavailable for this result.</td></tr>'}</tbody></table></section>")
    samples = []
    for sample in sorted(report.get("samples", []), key=lambda item: (str(item.get("model", "")),
                         int(item.get("sample_index", 0)))):
        rating = sample.get("rating", {}) if isinstance(sample.get("rating"), dict) else {}
        search = " ".join(str(sample.get(key, "")) for key in ("model", "category", "difficulty", "prompt_id"))
        samples.append(f"<tr class='sample' data-search='{_h(search.lower())}'><td>{_h(sample.get('model', ''))}</td>"
          f"<td>{_h(sample.get('prompt_id', ''))}</td><td>{_h(sample.get('category', ''))}</td>"
          f"<td>{_h(sample.get('difficulty', ''))}</td><td>{_fmt(sample.get('tokens_per_second'))}</td>"
          f"<td>{_fmt(sample.get('wall_seconds'))}</td><td>{_fmt(rating.get('overall'))}</td>"
          f"<td><details><summary>Answer</summary><pre>{_h(sample.get('answer', ''))}</pre></details></td>"
          f"<td><details><summary>Raw metrics</summary><pre>{_h(sample.get('ollama_metrics_raw', 'Unavailable'))}</pre></details></td></tr>")
    sample_table = "".join(samples) or "<tr><td colspan=9 class=muted>Per-sample data unavailable in this legacy or empty report.</td></tr>"
    prompts = {str(item.get("id")): item.get("prompt", "") for item in report.get("prompts", []) if isinstance(item, dict)}
    prompt_details = "".join(f"<details><summary>{_h(prompt_id)}</summary><pre>{_h(text)}</pre></details>"
                             for prompt_id, text in sorted(prompts.items()))
    diagnostics = "".join(f"<details><summary>{_h(title)} ({len(items)})</summary><pre>{_json(items)}</pre></details>"
        for title, items in (("Resets", report.get("resets", [])), ("Errors", report.get("errors", [])))
        if items) or "<p class=muted>No resets or errors recorded.</p>"
    telemetry = report.get("system", {})
    embedded = json.dumps(report, ensure_ascii=False, default=str).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM benchmark report — {_h(source_name)}</title><style>
:root{{--ink:#182026;--muted:#66737c;--paper:#f6f3eb;--panel:#fff;--accent:#176b62;--line:#d8d4c9}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}
header,main{{max-width:1180px;margin:auto;padding:28px}}header{{padding-bottom:8px}}h1{{font-size:clamp(28px,5vw,52px);margin:.2em 0}}h2{{margin-top:0}}section{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin:18px 0;overflow:auto}}
.eyebrow,.muted{{color:var(--muted)}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}}.card{{padding:12px;background:#f1efe8;border-radius:8px}}.card span{{display:block;color:var(--muted);font-size:12px}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:9px;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-size:12px;text-transform:uppercase;color:var(--muted)}}pre{{white-space:pre-wrap;max-width:760px;overflow-wrap:anywhere}}input{{width:100%;padding:11px;border:1px solid var(--line);border-radius:8px;margin-bottom:12px}}svg{{width:100%;min-width:760px}}rect{{fill:var(--accent)}}details{{margin:.35em 0}}code{{background:#eee9dd;padding:.15em .35em;border-radius:4px}}
</style></head><body><header><div class="eyebrow">Portable offline report</div><h1>Local LLM benchmark</h1><p>{_h(source_name)}</p></header><main>
{_cards('Run status', {'status': report.get('status', 'unknown'), 'schema_version': report.get('schema_version', 'legacy'), 'created_at': report.get('created_at'), 'completed_at': report.get('completed_at')}, 'Status unavailable.')}
{_cards('Configuration', report.get('configuration', report.get('settings', {})), 'Configuration unavailable for this legacy report.')}
<section><h2>Model leaderboard</h2><p>Composite score: <strong>{_h(formula)}</strong>. Speed is relative to the fastest model; consistency is 1 − speed stdev / mean; coverage is relative to the largest sample count.</p><table><thead><tr><th>#</th><th>Model</th><th>Score</th><th>Throughput tok/s</th><th>Latency s</th><th>Quality /10</th><th>Consistency</th><th>Coverage samples</th></tr></thead><tbody>{leaderboard}</tbody></table></section>
<section><h2>Throughput comparison</h2>{f"<svg viewBox='0 0 900 {max(40, len(rows)*34)}' role='img' aria-label='Throughput by model'>{bars}</svg>" if rows else '<p class=muted>Throughput unavailable.</p>'}</section>
<section><h2>Performance, quality, consistency, coverage, and failures</h2><p>Latency uses mean wall-clock duration. Quality reflects available Gemini overall ratings. Failure details appear in Diagnostics.</p></section>
{''.join(breakdowns)}
<section><h2>Prompt text</h2>{prompt_details or '<p class=muted>Prompt text unavailable for this legacy report.</p>'}</section>
<section><h2>Per-sample diagnostics</h2><input id="filter" aria-label="Filter samples" placeholder="Filter model, prompt, category, or difficulty"><table><thead><tr><th>Model</th><th>Prompt</th><th>Category</th><th>Difficulty</th><th>tok/s</th><th>Wall s</th><th>Rating</th><th>Answer</th><th>Ollama metrics</th></tr></thead><tbody>{sample_table}</tbody></table></section>
<section><h2>Environment and model metadata</h2><details open><summary>System and telemetry (temperature, CPU frequency, memory, load)</summary><pre>{_json(telemetry) if telemetry else 'Unavailable for this result.'}</pre></details><details><summary>Model metadata</summary><pre>{_json(report.get('model_info', {}))}</pre></details></section>
<section><h2>Resets and errors</h2>{diagnostics}</section>
</main><script type="application/json" id="benchmark-data">{embedded}</script><script>
const input=document.getElementById('filter');if(input)input.addEventListener('input',()=>{{const q=input.value.toLowerCase();document.querySelectorAll('.sample').forEach(row=>row.hidden=!row.dataset.search.includes(q));}});
</script></body></html>"""
