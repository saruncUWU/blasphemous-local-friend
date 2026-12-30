"""Shared data structures for the P0 pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCENE_TYPES = (
    "exploration",
    "boss_fight",
    "cutscene",
    "menu",
    "death",
    "victory",
)

ELEMENT_TYPES = (
    "architecture",
    "sculpture",
    "painting",
    "mural",
    "stained_glass",
    "ritual_object",
    "symbol",
    "inscription",
    "other",
)

PLAYER_STATES = ("alive", "hurt", "dead", "unknown")
ACTIONS = ("speak", "silence")


@dataclass
class Observation:
    scene_type: str
    key_elements: list[dict[str, Any]]
    notable_change: str | None = None
    player_state: dict[str, Any] | None = None
    cultural_hint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_type": self.scene_type,
            "key_elements": self.key_elements,
            "notable_change": self.notable_change,
            "player_state": self.player_state,
            "cultural_hint": self.cultural_hint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Observation":
        return cls(
            scene_type=data["scene_type"],
            key_elements=list(data["key_elements"]),
            notable_change=data.get("notable_change"),
            player_state=data.get("player_state"),
            cultural_hint=data.get("cultural_hint"),
        )


@dataclass(frozen=True)
class CallMetrics:
    total_ms: float | None = None
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None


@dataclass
class PerceptionResult:
    ok: bool
    observation: Observation | None
    attempts: int
    error: str | None = None
    metrics: CallMetrics | None = None
    raw_output: str | None = None


@dataclass(frozen=True)
class Source:
    title: str
    locator: str | None = None
    url: str | None = None
    author: str | None = None
    year: int | str | None = None
    accessed: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"title": self.title}
        for key in ("author", "year", "locator", "url", "accessed"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        return data


@dataclass(frozen=True)
class KBEntry:
    id: str
    title: str
    area: str
    landmark: str
    visual_cues: tuple[str, ...]
    game_context: str
    cultural_reference: str
    commentary_points: tuple[str, ...]
    sources: tuple[Source, ...]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "area": self.area,
            "landmark": self.landmark,
            "visual_cues": list(self.visual_cues),
            "game_context": self.game_context,
            "cultural_reference": self.cultural_reference,
            "commentary_points": list(self.commentary_points),
            "sources": [source.to_dict() for source in self.sources],
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class RetrievedEntry:
    entry: KBEntry
    score: int
    matched_cues: tuple[str, ...]

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "id": self.entry.id,
            "score": self.score,
            "confidence": self.entry.confidence,
            "matched_cues": list(self.matched_cues),
        }


@dataclass(frozen=True)
class GateResult:
    allowed: bool
    reason: str | None = None


@dataclass
class Decision:
    action: str
    text: str = ""
    cited_entry_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reason: str | None = None
    origin: str = "llm"

    def to_llm_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "text": self.text,
            "cited_entry_ids": list(self.cited_entry_ids),
            "confidence": self.confidence,
        }

    def to_log_dict(self) -> dict[str, Any]:
        return {
            **self.to_llm_dict(),
            "reason": self.reason,
            "origin": self.origin,
        }


def silence_decision(reason: str, *, origin: str = "policy") -> Decision:
    return Decision(action="silence", reason=reason, origin=origin)


@dataclass
class ReasoningResult:
    ok: bool
    decision: Decision | None
    attempts: int
    error_code: str | None = None
    error: str | None = None
    metrics: CallMetrics | None = None
    raw_output: str | None = None
