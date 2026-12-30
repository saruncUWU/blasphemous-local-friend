"""Load and validate config.yaml.

Every path in the config is resolved relative to the config file directory,
never to the current working directory. No drive letter is hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from models import SCENE_TYPES


class ConfigError(ValueError):
    """Raised when config.yaml is missing, malformed, or unsafe."""


@dataclass(frozen=True)
class PathsConfig:
    knowledge_base: Path
    logs: Path
    screenshots: Path
    cache: Path
    reports: Path
    reviews: Path


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    request_timeout_s: float


@dataclass(frozen=True)
class PerceptionConfig:
    model: str
    keep_alive: str
    think: bool | None
    temperature: float
    num_ctx: int
    num_predict: int
    max_attempts: int
    max_image_side: int
    image_format: str
    image_quality: int


@dataclass(frozen=True)
class ReasoningConfig:
    model: str
    keep_alive: str
    think: bool | None
    temperature: float
    num_ctx: int
    num_predict: int
    max_attempts: int


@dataclass(frozen=True)
class KnowledgeConfig:
    top_k: int
    min_score: int
    min_margin: int
    min_entry_confidence: float


@dataclass(frozen=True)
class SpeechConfig:
    allowed_scene_types: tuple[str, ...]
    cooldown_s: float


@dataclass(frozen=True)
class CaptureConfig:
    monitor: int
    region: tuple[int, int, int, int] | None
    save_screenshots: bool
    change_threshold: float
    game_window_title: str


@dataclass(frozen=True)
class TriggerConfig:
    mode: str
    hotkey: str
    console_delay_s: float


@dataclass(frozen=True)
class CacheConfig:
    enabled: bool


@dataclass(frozen=True)
class LoggingConfig:
    save_raw: bool
    raw_max_chars: int


@dataclass(frozen=True)
class Config:
    root: Path
    project_name: str
    schema_version: str
    paths: PathsConfig
    ollama: OllamaConfig
    perception: PerceptionConfig
    reasoning: ReasoningConfig
    knowledge: KnowledgeConfig
    speech: SpeechConfig
    capture: CaptureConfig
    trigger: TriggerConfig
    cache: CacheConfig
    logging: LoggingConfig

    def ensure_directories(self) -> None:
        """Create generated-data directories; never creates or edits KB files."""
        for directory in (
            self.paths.logs,
            self.paths.screenshots,
            self.paths.cache,
            self.paths.reports,
            self.paths.reviews.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TRIGGER_MODES = {"auto", "hotkey", "console"}
_IMAGE_FORMATS = {"jpeg", "png"}


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in data:
        raise ConfigError(f"缺少配置段: {name}")
    value = data[name]
    if not isinstance(value, dict):
        raise ConfigError(f"配置段 {name} 必须是映射（key: value）")
    return value


def _need(section: dict[str, Any], key: str, section_name: str) -> Any:
    if key not in section:
        raise ConfigError(f"缺少配置项: {section_name}.{key}")
    return section[key]


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} 必须是非空字符串")
    return value.strip()


def _bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{field} 必须是 true 或 false")
    return value


def _bool_or_none(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    return _bool(value, field)


def _int(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field} 必须是整数")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{field} 必须 >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{field} 必须 <= {maximum}")
    return value


def _number(
    value: Any,
    field: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} 必须是数字")
    number = float(value)
    if exclusive_minimum is not None and number <= exclusive_minimum:
        raise ConfigError(f"{field} 必须 > {exclusive_minimum}")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{field} 必须 >= {minimum}")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{field} 必须 <= {maximum}")
    return number


def _string_list(
    value: Any, field: str, allowed: set[str] | None = None
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{field} 必须是列表")
    result: list[str] = []
    for index, item in enumerate(value):
        item_field = f"{field}[{index}]"
        text = _text(item, item_field)
        if allowed is not None and text not in allowed:
            raise ConfigError(f"{item_field} 的值 {text!r} 不在允许范围内")
        result.append(text)
    return tuple(result)


def _resolve_path(root: Path, value: Any, field: str) -> Path:
    path = Path(_text(value, field)).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _region(value: Any) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ConfigError("capture.region 必须是 null 或 [x, y, w, h]")
    x, y, w, h = (
        _int(item, f"capture.region[{index}]")
        for index, item in enumerate(value)
    )
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ConfigError("capture.region 需要 x>=0、y>=0、w>0、h>0")
    return x, y, w, h


def load_config(path: str | Path = "config.yaml") -> Config:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"找不到配置文件: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"读取配置失败 {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config.yaml 顶层必须是映射")

    root = config_path.parent

    project = _section(raw, "project")
    project_name = _text(_need(project, "name", "project"), "project.name")
    schema_version = _text(
        _need(project, "schema_version", "project"), "project.schema_version"
    )

    paths = _section(raw, "paths")
    paths_config = PathsConfig(
        knowledge_base=_resolve_path(
            root, _need(paths, "knowledge_base", "paths"), "paths.knowledge_base"
        ),
        logs=_resolve_path(root, _need(paths, "logs", "paths"), "paths.logs"),
        screenshots=_resolve_path(
            root, _need(paths, "screenshots", "paths"), "paths.screenshots"
        ),
        cache=_resolve_path(root, _need(paths, "cache", "paths"), "paths.cache"),
        reports=_resolve_path(
            root, _need(paths, "reports", "paths"), "paths.reports"
        ),
        reviews=_resolve_path(
            root, _need(paths, "reviews", "paths"), "paths.reviews"
        ),
    )

    ollama = _section(raw, "ollama")
    base_url = _text(
        _need(ollama, "base_url", "ollama"), "ollama.base_url"
    ).rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigError("ollama.base_url 必须是 http(s) URL")
    if parsed.hostname.lower() not in _LOOPBACK_HOSTS:
        raise ConfigError(
            "ollama.base_url 必须是本机回环地址（127.0.0.1 / localhost / ::1）；"
            "P0 不连接云端"
        )
    ollama_config = OllamaConfig(
        base_url=base_url,
        request_timeout_s=_number(
            _need(ollama, "request_timeout_s", "ollama"),
            "ollama.request_timeout_s",
            exclusive_minimum=0,
        ),
    )

    perception = _section(raw, "perception")
    image_format = _text(
        _need(perception, "image_format", "perception"), "perception.image_format"
    ).lower()
    if image_format not in _IMAGE_FORMATS:
        raise ConfigError("perception.image_format 只能是 jpeg 或 png")
    perception_config = PerceptionConfig(
        model=_text(
            _need(perception, "model", "perception"), "perception.model"
        ),
        keep_alive=_text(
            _need(perception, "keep_alive", "perception"), "perception.keep_alive"
        ),
        think=_bool_or_none(
            _need(perception, "think", "perception"), "perception.think"
        ),
        temperature=_number(
            _need(perception, "temperature", "perception"),
            "perception.temperature",
            minimum=0,
            maximum=2,
        ),
        num_ctx=_int(
            _need(perception, "num_ctx", "perception"),
            "perception.num_ctx",
            minimum=512,
        ),
        num_predict=_int(
            _need(perception, "num_predict", "perception"),
            "perception.num_predict",
            minimum=1,
        ),
        max_attempts=_int(
            _need(perception, "max_attempts", "perception"),
            "perception.max_attempts",
            minimum=1,
            maximum=5,
        ),
        max_image_side=_int(
            _need(perception, "max_image_side", "perception"),
            "perception.max_image_side",
            minimum=64,
        ),
        image_format=image_format,
        image_quality=_int(
            _need(perception, "image_quality", "perception"),
            "perception.image_quality",
            minimum=1,
            maximum=100,
        ),
    )

    reasoning = _section(raw, "reasoning")
    reasoning_config = ReasoningConfig(
        model=_text(
            _need(reasoning, "model", "reasoning"), "reasoning.model"
        ),
        keep_alive=_text(
            _need(reasoning, "keep_alive", "reasoning"), "reasoning.keep_alive"
        ),
        think=_bool_or_none(
            _need(reasoning, "think", "reasoning"), "reasoning.think"
        ),
        temperature=_number(
            _need(reasoning, "temperature", "reasoning"),
            "reasoning.temperature",
            minimum=0,
            maximum=2,
        ),
        num_ctx=_int(
            _need(reasoning, "num_ctx", "reasoning"),
            "reasoning.num_ctx",
            minimum=512,
        ),
        num_predict=_int(
            _need(reasoning, "num_predict", "reasoning"),
            "reasoning.num_predict",
            minimum=1,
        ),
        max_attempts=_int(
            _need(reasoning, "max_attempts", "reasoning"),
            "reasoning.max_attempts",
            minimum=1,
            maximum=5,
        ),
    )

    knowledge = _section(raw, "knowledge")
    knowledge_config = KnowledgeConfig(
        top_k=_int(
            _need(knowledge, "top_k", "knowledge"),
            "knowledge.top_k",
            minimum=1,
        ),
        min_score=_int(
            _need(knowledge, "min_score", "knowledge"),
            "knowledge.min_score",
            minimum=0,
        ),
        min_margin=_int(
            _need(knowledge, "min_margin", "knowledge"),
            "knowledge.min_margin",
            minimum=0,
        ),
        min_entry_confidence=_number(
            _need(knowledge, "min_entry_confidence", "knowledge"),
            "knowledge.min_entry_confidence",
            minimum=0,
            maximum=1,
        ),
    )

    speech = _section(raw, "speech")
    speech_config = SpeechConfig(
        allowed_scene_types=_string_list(
            _need(speech, "allowed_scene_types", "speech"),
            "speech.allowed_scene_types",
            allowed=set(SCENE_TYPES),
        ),
        cooldown_s=_number(
            _need(speech, "cooldown_s", "speech"),
            "speech.cooldown_s",
            minimum=0,
        ),
    )

    capture = _section(raw, "capture")
    capture_config = CaptureConfig(
        monitor=_int(
            _need(capture, "monitor", "capture"), "capture.monitor", minimum=1
        ),
        region=_region(_need(capture, "region", "capture")),
        save_screenshots=_bool(
            _need(capture, "save_screenshots", "capture"),
            "capture.save_screenshots",
        ),
        change_threshold=_number(
            _need(capture, "change_threshold", "capture"),
            "capture.change_threshold",
            minimum=0,
            maximum=1,
        ),
        game_window_title=_text(
            _need(capture, "game_window_title", "capture"),
            "capture.game_window_title",
        ),
    )

    trigger = _section(raw, "trigger")
    trigger_mode = _text(
        _need(trigger, "mode", "trigger"), "trigger.mode"
    ).lower()
    if trigger_mode not in _TRIGGER_MODES:
        raise ConfigError("trigger.mode 只能是 auto、hotkey 或 console")
    trigger_config = TriggerConfig(
        mode=trigger_mode,
        hotkey=_text(_need(trigger, "hotkey", "trigger"), "trigger.hotkey"),
        console_delay_s=_number(
            _need(trigger, "console_delay_s", "trigger"),
            "trigger.console_delay_s",
            minimum=0,
        ),
    )

    cache = _section(raw, "cache")
    cache_config = CacheConfig(
        enabled=_bool(_need(cache, "enabled", "cache"), "cache.enabled")
    )

    logging = _section(raw, "logging")
    logging_config = LoggingConfig(
        save_raw=_bool(
            _need(logging, "save_raw", "logging"), "logging.save_raw"
        ),
        raw_max_chars=_int(
            _need(logging, "raw_max_chars", "logging"),
            "logging.raw_max_chars",
            minimum=0,
        ),
    )

    return Config(
        root=root,
        project_name=project_name,
        schema_version=schema_version,
        paths=paths_config,
        ollama=ollama_config,
        perception=perception_config,
        reasoning=reasoning_config,
        knowledge=knowledge_config,
        speech=speech_config,
        capture=capture_config,
        trigger=trigger_config,
        cache=cache_config,
        logging=logging_config,
    )
