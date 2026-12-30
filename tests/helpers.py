"""Shared fixtures and fakes. Not collected by unittest (name is not test_*)."""

from __future__ import annotations

import copy
import json
import shutil
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import yaml
from PIL import Image

from config import Config, load_config
from models import (
    CallMetrics,
    Decision,
    KBEntry,
    Observation,
    PerceptionResult,
    ReasoningResult,
    Source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CUES = ("金色圣心", "石雕祭坛")
DEFAULT_DESCRIPTIONS = (
    "墙上有一幅金色圣心图案",
    "前方是高大的石雕祭坛",
)


def config_data() -> dict[str, Any]:
    raw = yaml.safe_load(
        (PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(raw, dict)
    return raw


def write_config_file(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    data = copy.deepcopy(config_data())
    data["paths"] = {
        "knowledge_base": str(tmp_path / "knowledge_base"),
        "logs": str(tmp_path / "data" / "logs"),
        "screenshots": str(tmp_path / "data" / "screenshots"),
        "cache": str(tmp_path / "data" / "cache"),
        "reports": str(tmp_path / "data" / "reports"),
        "reviews": str(tmp_path / "data" / "reviews.jsonl"),
    }
    if mutate is not None:
        mutate(data)
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def make_config(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> Config:
    config = load_config(write_config_file(tmp_path, mutate))
    config.paths.knowledge_base.mkdir(parents=True, exist_ok=True)
    config.ensure_directories()
    return config


def make_entry(
    entry_id: str = "entry-a",
    *,
    cues: tuple[str, ...] = DEFAULT_CUES,
    confidence: float = 0.9,
    **overrides: Any,
) -> KBEntry:
    values: dict[str, Any] = {
        "id": entry_id,
        "title": f"测试条目 {entry_id}",
        "area": "测试区域",
        "landmark": "测试地标",
        "visual_cues": cues,
        "game_context": "测试画面中的地标。",
        "cultural_reference": "测试文化参照。",
        "commentary_points": ("这是一个用于测试的解说要点。",),
        "sources": (Source(title="测试来源", locator="p. 1"),),
        "confidence": confidence,
    }
    values.update(overrides)
    return KBEntry(**values)


def make_observation(
    descriptions: tuple[str, ...] | str = DEFAULT_DESCRIPTIONS,
    *,
    scene_type: str = "exploration",
    **overrides: Any,
) -> Observation:
    if isinstance(descriptions, str):
        descriptions = (descriptions,)
    elements = [
        {
            "type": "architecture",
            "description": description,
            "confidence": 0.9,
        }
        for description in descriptions
    ]
    values: dict[str, Any] = {
        "scene_type": scene_type,
        "key_elements": elements,
        "notable_change": None,
        "player_state": None,
        "cultural_hint": None,
    }
    values.update(overrides)
    return Observation(**values)


def write_kb_entry(
    kb_dir: Path,
    entry_id: str = "entry-a",
    *,
    cues: tuple[str, ...] = DEFAULT_CUES,
    confidence: float = 0.9,
    fields: dict[str, Any] | None = None,
    drop: tuple[str, ...] = (),
) -> Path:
    data: dict[str, Any] = {
        "id": entry_id,
        "title": f"测试条目 {entry_id}",
        "area": "测试区域",
        "landmark": "测试地标",
        "visual_cues": list(cues),
        "game_context": "测试画面中的地标。",
        "cultural_reference": "测试文化参照。",
        "commentary_points": ["这是一个用于测试的解说要点。"],
        "sources": [{"title": "测试来源", "locator": "p. 1"}],
        "confidence": confidence,
    }
    if fields:
        data.update(fields)
    for key in drop:
        data.pop(key, None)
    path = kb_dir / f"{entry_id}.md"
    path.write_text(
        "---\n"
        + yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        + "---\n\n# 测试条目\n",
        encoding="utf-8",
    )
    return path


def valid_observation_dict() -> dict[str, Any]:
    return {
        "scene_type": "exploration",
        "key_elements": [
            {
                "type": "architecture",
                "description": "墙上有一幅金色圣心图案",
                "confidence": 0.85,
            },
            {
                "type": "sculpture",
                "description": "前方是高大的石雕祭坛",
                "confidence": 0.8,
            },
        ],
        "notable_change": None,
    }


def perception_result(
    observation: Observation,
    *,
    attempts: int = 1,
    metrics: CallMetrics | None = None,
    raw: str | None = None,
) -> PerceptionResult:
    return PerceptionResult(
        ok=True,
        observation=observation,
        attempts=attempts,
        metrics=metrics,
        raw_output=raw,
    )


def reasoning_speak(
    entry_id: str = "entry-a",
    text: str = "这幅金色圣心图案是测试用的文化解说。",
    *,
    confidence: float = 0.8,
    cited: list[str] | None = None,
) -> ReasoningResult:
    return ReasoningResult(
        ok=True,
        decision=Decision(
            action="speak",
            text=text,
            cited_entry_ids=cited or [entry_id],
            confidence=confidence,
        ),
        attempts=1,
    )


def reasoning_silence() -> ReasoningResult:
    return ReasoningResult(
        ok=True,
        decision=Decision(action="silence"),
        attempts=1,
    )


class FakeOllama:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(
            {
                **kwargs,
                "messages": [
                    dict(message) for message in kwargs.get("messages", [])
                ],
            }
        )
        if not self.responses:
            raise AssertionError("unexpected Ollama call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def chat_response(
    content: str,
    *,
    load_duration: int = 1_000_000_000,
    eval_duration: int = 500_000_000,
    prompt_eval_duration: int = 100_000_000,
) -> Any:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        total_duration=load_duration + eval_duration + prompt_eval_duration,
        load_duration=load_duration,
        prompt_eval_duration=prompt_eval_duration,
        eval_duration=eval_duration,
    )


class FakePerception:
    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.calls: list[Any] = []

    def observe(self, image: Any) -> Any:
        self.calls.append(image)
        if not self.results:
            raise AssertionError("unexpected perception call")
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeReasoning:
    def __init__(self, results: list[Any]) -> None:
        self.results = list(results)
        self.calls: list[tuple[Any, list[Any]]] = []

    def propose(self, observation: Any, candidates: Any) -> Any:
        self.calls.append((observation, list(candidates)))
        if not self.results:
            raise AssertionError("unexpected reasoning call")
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def read_log_records(config: Config) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(config.paths.logs.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def solid_image(
    size: tuple[int, int] = (320, 180),
    color: tuple[int, int, int] = (20, 30, 40),
) -> Image.Image:
    return Image.new("RGB", size, color)


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        # Use a project-local temp root: this works in both a normal IDE run
        # and confined runs where the system temp directory is not writable.
        temp_root = PROJECT_ROOT / ".test-tmp"
        temp_root.mkdir(exist_ok=True)
        self.tmp_path = temp_root / f"case-{uuid.uuid4().hex[:10]}"
        self.tmp_path.mkdir()
        self.addCleanup(self._cleanup_temp, self.tmp_path)

    @staticmethod
    def _cleanup_temp(path: Path) -> None:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
