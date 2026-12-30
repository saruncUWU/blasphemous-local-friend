"""Validated commentary cache interface.

The cache stores only the four-field LLM decision payload. On a hit the
pipeline still checks it against the current candidate ids before using it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

from models import KBEntry, RetrievedEntry


class CacheStore(Protocol):
    def get(self, key: str) -> dict[str, Any] | None: ...

    def put(self, key: str, payload: dict[str, Any]) -> None: ...


def make_cache_key(
    top_entry: KBEntry,
    candidates: Sequence[RetrievedEntry],
    prompt_version: str,
) -> str:
    """Invalidate when the top entry, candidate set, or prompt changes."""
    payload = {
        "top_entry_id": top_entry.id,
        "prompt_version": prompt_version,
        "candidates": [
            {
                "rank": rank,
                "score": item.score,
                "matched_cues": list(item.matched_cues),
                **item.entry.to_dict(),
            }
            for rank, item in enumerate(candidates, start=1)
        ],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_KEY_PATTERN = re.compile(r"^[0-9a-f]{32,64}$")


class JsonFileCache:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        if not isinstance(key, str) or not _KEY_PATTERN.fullmatch(key):
            raise ValueError("invalid cache key")
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        path = self._path(key)
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
