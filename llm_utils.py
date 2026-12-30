"""Helpers for normalizing Ollama client responses.

The client returns pydantic-like objects, but accepting mappings as well keeps
tests and future client versions simple.
"""

from __future__ import annotations

from typing import Any

from models import CallMetrics


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def response_content(response: Any) -> str:
    message = _get(response, "message")
    content = _get(message, "content", "")
    return content if isinstance(content, str) else ""


def _nanoseconds_to_ms(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) / 1_000_000, 3)
    except (TypeError, ValueError):
        return None


def response_metrics(response: Any) -> CallMetrics:
    return CallMetrics(
        total_ms=_nanoseconds_to_ms(_get(response, "total_duration")),
        load_ms=_nanoseconds_to_ms(_get(response, "load_duration")),
        prompt_eval_ms=_nanoseconds_to_ms(_get(response, "prompt_eval_duration")),
        eval_ms=_nanoseconds_to_ms(_get(response, "eval_duration")),
    )
