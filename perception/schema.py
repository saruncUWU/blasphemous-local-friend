"""Strict validation for layer-1 VLM output."""

from __future__ import annotations

import math
from typing import Any

from json_utils import JsonExtractError, extract_json_object
from models import ELEMENT_TYPES, PLAYER_STATES, SCENE_TYPES, Observation


class PerceptionSchemaError(ValueError):
    """The VLM response is not a valid observation under the P0 schema."""


_TOP_KEYS = {
    "scene_type",
    "key_elements",
    "notable_change",
    "player_state",
    "cultural_hint",
}
_TOP_REQUIRED = {"scene_type", "key_elements", "notable_change"}
_ELEMENT_KEYS = {"type", "description", "confidence"}
_PLAYER_KEYS = {"status", "context"}
_HINT_KEYS = {"text", "confidence", "uncertain"}


def _fail(field: str, message: str) -> PerceptionSchemaError:
    return PerceptionSchemaError(f"{field}: {message}")


def _confidence(
    value: Any, field: str, maximum: float = 1.0
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(field, "必须是 0 到 1 之间的数字")
    number = float(value)
    if not math.isfinite(number) or number < 0 or number > maximum:
        raise _fail(field, f"必须在 0 到 {maximum} 之间")
    return number


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(field, "必须是非空字符串")
    return value


def validate_observation(data: Any) -> Observation:
    if not isinstance(data, dict):
        raise PerceptionSchemaError("顶层必须是 JSON 对象")

    extra = set(data) - _TOP_KEYS
    if extra:
        raise _fail("顶层", f"出现不允许的字段 {sorted(extra)}")
    missing = _TOP_REQUIRED - set(data)
    if missing:
        raise _fail("顶层", f"缺少必填字段 {sorted(missing)}")

    scene_type = data["scene_type"]
    if scene_type not in SCENE_TYPES:
        raise _fail("scene_type", f"必须是 {list(SCENE_TYPES)} 之一")

    raw_elements = data["key_elements"]
    if not isinstance(raw_elements, list):
        raise _fail("key_elements", "必须是数组")
    if len(raw_elements) > 5:
        raise _fail("key_elements", "最多 5 条")

    key_elements: list[dict[str, Any]] = []
    for index, element in enumerate(raw_elements):
        prefix = f"key_elements[{index}]"
        if not isinstance(element, dict):
            raise _fail(prefix, "必须是对象")
        extra_keys = set(element) - _ELEMENT_KEYS
        missing_keys = _ELEMENT_KEYS - set(element)
        if extra_keys or missing_keys:
            raise _fail(
                prefix,
                f"字段必须且只能是 {sorted(_ELEMENT_KEYS)}，"
                f"缺少 {sorted(missing_keys)}，多出 {sorted(extra_keys)}",
            )
        element_type = element["type"]
        if element_type not in ELEMENT_TYPES:
            raise _fail(f"{prefix}.type", f"必须是 {list(ELEMENT_TYPES)} 之一")
        description = _nonempty_string(
            element["description"], f"{prefix}.description"
        )
        confidence = _confidence(element["confidence"], f"{prefix}.confidence")
        key_elements.append(
            {
                "type": element_type,
                "description": description,
                "confidence": confidence,
            }
        )

    notable_change = data["notable_change"]
    if notable_change is not None:
        notable_change = _nonempty_string(notable_change, "notable_change")

    player_state_raw = data.get("player_state")
    player_state: dict[str, Any] | None = None
    if player_state_raw is not None:
        if not isinstance(player_state_raw, dict):
            raise _fail("player_state", "必须是对象或 null")
        extra_keys = set(player_state_raw) - _PLAYER_KEYS
        if extra_keys:
            raise _fail("player_state", f"出现不允许的字段 {sorted(extra_keys)}")
        if "status" not in player_state_raw:
            raise _fail("player_state.status", "缺少必填字段")
        status = player_state_raw["status"]
        if status not in PLAYER_STATES:
            raise _fail(
                "player_state.status", f"必须是 {list(PLAYER_STATES)} 之一"
            )
        player_state = {"status": status}
        if "context" in player_state_raw:
            player_state["context"] = _nonempty_string(
                player_state_raw["context"], "player_state.context"
            )

    hint_raw = data.get("cultural_hint")
    cultural_hint: dict[str, Any] | None = None
    if hint_raw is not None:
        if not isinstance(hint_raw, dict):
            raise _fail("cultural_hint", "必须是对象或 null")
        extra_keys = set(hint_raw) - _HINT_KEYS
        missing_keys = _HINT_KEYS - set(hint_raw)
        if extra_keys or missing_keys:
            raise _fail(
                "cultural_hint",
                f"字段必须且只能是 {sorted(_HINT_KEYS)}，"
                f"缺少 {sorted(missing_keys)}，多出 {sorted(extra_keys)}",
            )
        hint_text = _nonempty_string(hint_raw["text"], "cultural_hint.text")
        hint_confidence = _confidence(
            hint_raw["confidence"], "cultural_hint.confidence", maximum=0.4
        )
        if hint_raw["uncertain"] is not True:
            raise _fail("cultural_hint.uncertain", "必须为 true（低置信线索）")
        cultural_hint = {
            "text": hint_text,
            "confidence": hint_confidence,
            "uncertain": True,
        }

    return Observation(
        scene_type=scene_type,
        key_elements=key_elements,
        notable_change=notable_change,
        player_state=player_state,
        cultural_hint=cultural_hint,
    )


def parse_observation(text: str) -> Observation:
    """Extract JSON from a model response and validate it strictly."""
    try:
        data = extract_json_object(text)
    except JsonExtractError as exc:
        raise PerceptionSchemaError(str(exc)) from exc
    return validate_observation(data)
