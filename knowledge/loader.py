"""Load curated Markdown knowledge entries from knowledge_base/."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from models import KBEntry, Source


class KBError(ValueError):
    """A knowledge entry is malformed or a directory cannot be read."""


_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_ENTRY_KEYS = {
    "id",
    "title",
    "area",
    "landmark",
    "visual_cues",
    "game_context",
    "cultural_reference",
    "commentary_points",
    "sources",
    "confidence",
}
_SOURCE_KEYS = {"title", "author", "year", "locator", "url", "accessed"}


def _fail(path: Path, message: str) -> KBError:
    return KBError(f"{path}: {message}")


def _required_text(
    data: dict[str, Any], key: str, path: Path, *, min_length: int = 1
) -> str:
    if key not in data:
        raise _fail(path, f"缺少字段 {key}")
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise _fail(path, f"{key} 必须是非空字符串")
    text = value.strip()
    if len(text) < min_length:
        raise _fail(path, f"{key} 长度不能小于 {min_length}")
    return text


def _string_list(
    data: dict[str, Any],
    key: str,
    path: Path,
    *,
    min_items: int = 1,
    min_item_length: int = 1,
) -> tuple[str, ...]:
    if key not in data:
        raise _fail(path, f"缺少字段 {key}")
    value = data[key]
    if not isinstance(value, list):
        raise _fail(path, f"{key} 必须是列表")
    if len(value) < min_items:
        raise _fail(path, f"{key} 至少需要 {min_items} 条")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise _fail(path, f"{key}[{index}] 必须是非空字符串")
        text = item.strip()
        if len(text) < min_item_length:
            raise _fail(path, f"{key}[{index}] 长度不能小于 {min_item_length}")
        result.append(text)
    return tuple(result)


def _confidence(value: Any, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(path, "confidence 必须是 0 到 1 之间的数字")
    number = float(value)
    if number < 0 or number > 1:
        raise _fail(path, "confidence 必须在 0 到 1 之间")
    return number


def _optional_text(source: dict[str, Any], key: str, path: Path) -> str | None:
    value = source.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(path, f"sources.{key} 必须是非空字符串")
    return value.strip()


def _sources(data: dict[str, Any], path: Path) -> tuple[Source, ...]:
    if "sources" not in data:
        raise _fail(path, "缺少字段 sources")
    raw_sources = data["sources"]
    if not isinstance(raw_sources, list) or not raw_sources:
        raise _fail(path, "sources 必须是非空列表")
    result: list[Source] = []
    for index, raw in enumerate(raw_sources):
        if not isinstance(raw, dict):
            raise _fail(path, f"sources[{index}] 必须是对象")
        extra = set(raw) - _SOURCE_KEYS
        if extra:
            raise _fail(path, f"sources[{index}] 出现不允许的字段 {sorted(extra)}")
        title = _required_text(raw, "title", path)
        locator = _optional_text(raw, "locator", path)
        url = _optional_text(raw, "url", path)
        if locator is None and url is None:
            raise _fail(path, f"sources[{index}] 至少需要 url 或 locator")
        if url is not None and not (
            url.startswith("http://") or url.startswith("https://")
        ):
            raise _fail(path, f"sources[{index}].url 必须是 http(s) 链接")
        author = _optional_text(raw, "author", path)

        year = raw.get("year")
        if year is not None and (
            isinstance(year, bool) or not isinstance(year, (int, str))
        ):
            raise _fail(path, f"sources[{index}].year 必须是年份或字符串")

        accessed_raw = raw.get("accessed")
        accessed: str | None = None
        if accessed_raw is not None:
            if hasattr(accessed_raw, "isoformat"):
                accessed = accessed_raw.isoformat()
            elif isinstance(accessed_raw, str) and accessed_raw.strip():
                accessed = accessed_raw.strip()
            else:
                raise _fail(
                    path, f"sources[{index}].accessed 必须是日期字符串"
                )

        result.append(
            Source(
                title=title,
                locator=locator,
                url=url,
                author=author,
                year=year,
                accessed=accessed,
            )
        )
    return tuple(result)


def _split_front_matter(text: str, path: Path) -> str:
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        raise _fail(path, "文件必须以 YAML front matter 开头（第一行 ---）")
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[1:index])
    raise _fail(path, "front matter 缺少结束行 ---")


def load_entry(path: str | Path) -> KBEntry:
    entry_path = Path(path)
    try:
        text = entry_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise _fail(entry_path, f"读取失败: {exc}") from exc

    front_matter = _split_front_matter(text, entry_path)
    try:
        data = yaml.safe_load(front_matter)
    except yaml.YAMLError as exc:
        raise _fail(entry_path, f"YAML 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise _fail(entry_path, "front matter 必须是 YAML 映射")

    extra = set(data) - _ENTRY_KEYS
    missing = _ENTRY_KEYS - set(data)
    if extra or missing:
        raise _fail(
            entry_path,
            f"字段必须且只能是规定的 10 个，缺少 {sorted(missing)}，多出 {sorted(extra)}",
        )

    entry_id = _required_text(data, "id", entry_path)
    if not _ID_PATTERN.fullmatch(entry_id):
        raise _fail(entry_path, "id 只能使用小写字母、数字和连字符")
    if entry_path.stem != entry_id:
        raise _fail(entry_path, f"文件名主干必须等于 id {entry_id!r}")

    return KBEntry(
        id=entry_id,
        title=_required_text(data, "title", entry_path),
        area=_required_text(data, "area", entry_path),
        landmark=_required_text(data, "landmark", entry_path),
        visual_cues=_string_list(
            data, "visual_cues", entry_path, min_item_length=2
        ),
        game_context=_required_text(data, "game_context", entry_path),
        cultural_reference=_required_text(data, "cultural_reference", entry_path),
        commentary_points=_string_list(data, "commentary_points", entry_path),
        sources=_sources(data, entry_path),
        confidence=_confidence(data["confidence"], entry_path),
    )


def load_knowledge_base(directory: str | Path) -> list[KBEntry]:
    """Load every entry file; README.md and _-prefixed files are documentation."""
    root = Path(directory)
    if not root.is_dir():
        raise KBError(f"知识库目录不存在: {root}")

    entries: list[KBEntry] = []
    seen_ids: dict[str, Path] = {}
    files = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".md"
            and path.name.lower() != "readme.md"
            and not path.name.startswith("_")
        ),
        key=lambda path: path.name.lower(),
    )
    for path in files:
        entry = load_entry(path)
        if entry.id in seen_ids:
            raise _fail(
                path,
                f"id {entry.id!r} 与 {seen_ids[entry.id].name} 重复",
            )
        seen_ids[entry.id] = path
        entries.append(entry)
    return entries
