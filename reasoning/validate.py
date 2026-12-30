"""Validate layer-2 JSON and its citation ids."""

from __future__ import annotations

import math
from typing import Any, Collection

from json_utils import JsonExtractError, extract_json_object
from models import Decision


class DecisionValidationError(ValueError):
    """Reasoning output does not match the required structure."""


class CitationError(DecisionValidationError):
    """Reasoning output cites an entry that was not offered to the model."""


_KEYS = {"action", "text", "cited_entry_ids", "confidence"}
_ACTIONS = {"speak", "silence"}


def _fail(message: str) -> DecisionValidationError:
    return DecisionValidationError(message)


def validate_decision(
    data: Any,
    candidate_ids: Collection[str],
) -> Decision:
    if not isinstance(data, dict):
        raise _fail("顶层必须是 JSON 对象")
    extra = set(data) - _KEYS
    missing = _KEYS - set(data)
    if extra or missing:
        raise _fail(
            f"字段必须且只能是 {sorted(_KEYS)}，"
            f"缺少 {sorted(missing)}，多出 {sorted(extra)}"
        )

    action = data["action"]
    if action not in _ACTIONS:
        raise _fail("action 只能是 speak 或 silence")

    text = data["text"]
    if not isinstance(text, str):
        raise _fail("text 必须是字符串")
    text = text.strip()

    cited = data["cited_entry_ids"]
    if not isinstance(cited, list) or any(
        not isinstance(entry_id, str) for entry_id in cited
    ):
        raise _fail("cited_entry_ids 必须是字符串数组")

    confidence = data["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise _fail("confidence 必须是 0 到 1 之间的数字")
    confidence = float(confidence)
    if not math.isfinite(confidence) or confidence < 0 or confidence > 1:
        raise _fail("confidence 必须在 0 到 1 之间")

    if action == "speak":
        if not text:
            raise _fail("action=speak 时 text 不能为空")
        if not cited:
            raise _fail("action=speak 时 cited_entry_ids 不能为空")
    else:
        if text:
            raise _fail("action=silence 时 text 必须为空")
        if cited:
            raise _fail("action=silence 时 cited_entry_ids 必须为空")

    deduped: list[str] = []
    seen: set[str] = set()
    for entry_id in cited:
        if entry_id not in seen:
            seen.add(entry_id)
            deduped.append(entry_id)

    if action == "speak":
        unknown = [entry_id for entry_id in deduped if entry_id not in candidate_ids]
        if unknown:
            raise CitationError(
                f"引用了未传给模型的条目: {', '.join(unknown)}；"
                f"候选 id: {', '.join(sorted(candidate_ids))}"
            )

    return Decision(
        action=action,
        text=text,
        cited_entry_ids=deduped,
        confidence=confidence,
    )


def parse_decision(text: str, candidate_ids: Collection[str]) -> Decision:
    try:
        data = extract_json_object(text)
    except JsonExtractError as exc:
        raise DecisionValidationError(str(exc)) from exc
    return validate_decision(data, candidate_ids)
