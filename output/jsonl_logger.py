"""Append one JSON object per trigger for later review and evaluation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def new_log_id() -> str:
    return uuid.uuid4().hex[:12]


class JsonlLogger:
    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)

    def write(self, record: dict[str, Any]) -> Path:
        timestamp = record.get("timestamp")
        when: datetime
        if isinstance(timestamp, str) and timestamp:
            try:
                when = datetime.fromisoformat(timestamp)
            except ValueError:
                when = datetime.now().astimezone()
        else:
            when = datetime.now().astimezone()

        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{when.date().isoformat()}.jsonl"
        line = json.dumps(record, ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        return path
