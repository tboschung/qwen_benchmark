"""Result loading, aggregation, scoring, and HTML output."""

from .analysis import analyze, distribution, score_models
from .html import render_html
from .loader import load_result

__all__ = ["analyze", "distribution", "load_result", "render_html", "score_models"]

