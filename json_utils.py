"""Small JSON extraction helpers shared by both LLM layers."""

from __future__ import annotations

import json
from typing import Any


class JsonExtractError(ValueError):
    """Raised when a response does not contain a JSON object."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first decodable JSON object found in *text*.

    Tolerates Markdown fences and surrounding prose, but still requires a real
    JSON object; arrays, scalars, and broken JSON are rejected.
    """
    if not isinstance(text, str) or not text.strip():
        raise JsonExtractError("响应为空，未找到 JSON 对象")

    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    raise JsonExtractError("响应中没有可解析的 JSON 对象")
