"""Human-readable P0 console output.

Offline mode prints the perception JSON, retrieval candidates, and decision
JSON for inspection. Realtime mode prints only a concise speak/silence line.
"""

from __future__ import annotations

import json
import sys
from typing import Any

_REASON_LABELS = {
    "game_not_foreground": "游戏窗口不在前台，未截图",
    "capture_failed": "截图或读取图片失败",
    "perception_failed": "视觉模型不可用或输出无效",
    "scene_not_allowed": "当前场景不适合解说",
    "no_kb_match": "没有可靠的知识库匹配",
    "ambiguous_match": "匹配到多个相近条目，无法确定",
    "entry_low_confidence": "条目置信度不足",
    "already_spoken": "该地标本次会话已解说过",
    "cooldown": "冷却时间未到",
    "llm_failed": "推理模型调用失败",
    "invalid_llm_output": "推理模型输出格式无效",
    "invalid_citation": "引用校验失败",
    "llm_silence": "推理模型选择沉默",
}


def configure_stdout() -> None:
    """Avoid UnicodeEncodeError on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def reason_label(reason: str | None) -> str:
    if not reason:
        return "未知原因"
    return _REASON_LABELS.get(reason, reason)


def _decision_ms(record: dict[str, Any]) -> float:
    timings = record.get("timings_ms", {})
    total = 0.0
    for key in ("capture", "perception", "retrieval", "reasoning"):
        value = timings.get(key)
        if isinstance(value, (int, float)):
            total += float(value)
    return total


def _short(text: Any, limit: int = 400) -> str:
    value = str(text)
    return value if len(value) <= limit else value[:limit] + "…"


def _present_offline(record: dict[str, Any]) -> None:
    perception = record.get("perception", {})
    print("=== 层 1 感知 JSON ===")
    print(
        json.dumps(
            {
                "schema_version": record.get("schema_version"),
                "ok": perception.get("ok"),
                "attempts": perception.get("attempts"),
                "error": perception.get("error"),
                "observation": perception.get("observation"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("=== KB 检索 ===")
    print(
        json.dumps(
            record.get("retrieval", {}),
            ensure_ascii=False,
            indent=2,
        )
    )

    print("=== 决策 JSON ===")
    print(json.dumps(record.get("decision", {}), ensure_ascii=False, indent=2))

    error = record.get("error")
    if error:
        print(f"错误: {error.get('stage')}: {_short(error.get('message'))}")
    for warning in record.get("warnings", []):
        print(f"警告: {warning}")
    print(
        "决策耗时（不含控制台输出和写日志）: "
        f"{_decision_ms(record):.0f} ms"
    )


def _present_realtime(record: dict[str, Any]) -> None:
    decision = record.get("decision", {})
    elapsed = _decision_ms(record) / 1000
    if decision.get("action") == "speak":
        cited = "、".join(decision.get("cited_entry_ids", [])) or "—"
        print(
            f"[SPEAK] {decision.get('text', '')}\n"
            f"        依据: {cited} | 置信度: "
            f"{float(decision.get('confidence', 0.0)):.2f} | "
            f"决策耗时: {elapsed:.2f}s"
        )
    else:
        reason = decision.get("reason")
        print(
            f"[SILENCE] {reason_label(reason)}（{reason or 'unknown'}；"
            f"决策耗时 {elapsed:.2f}s）"
        )
        error = record.get("error")
        if error:
            print(
                f"        错误: {error.get('stage')}: "
                f"{_short(error.get('message'))}"
            )
    for warning in record.get("warnings", []):
        print(f"        警告: {warning}")


def present(record: dict[str, Any]) -> None:
    if record.get("mode") == "offline":
        _present_offline(record)
    else:
        _present_realtime(record)
