"""P0 keyword retrieval: normalized substring matching on visual_cues only."""

from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence

from models import KBEntry, Observation, RetrievedEntry


def normalize_for_match(text: str) -> str:
    """NFKC + casefold, then drop whitespace for Chinese-friendly matching."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(normalized.split())


def query_parts_from_observation(observation: Observation) -> list[str]:
    """Descriptions only. cultural_hint never enters P0 retrieval."""
    parts: list[str] = []
    for element in observation.key_elements:
        description = element.get("description")
        if isinstance(description, str) and description.strip():
            parts.append(description.strip())
    return parts


def query_text_from_parts(parts: Iterable[str]) -> str:
    return "\n".join(parts)


def _normalized_parts(parts: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        normalized
        for part in parts
        if (normalized := normalize_for_match(part))
    )


def _score_normalized(
    entry: KBEntry, normalized_parts: Sequence[str]
) -> tuple[int, tuple[str, ...]]:
    matched: list[str] = []
    seen: set[str] = set()
    for cue in entry.visual_cues:
        normalized_cue = normalize_for_match(cue)
        if not normalized_cue or normalized_cue in seen:
            continue
        if any(normalized_cue in part for part in normalized_parts):
            seen.add(normalized_cue)
            matched.append(cue)
    return len(matched), tuple(matched)


def score_entry(
    entry: KBEntry, query_parts: Sequence[str]
) -> tuple[int, tuple[str, ...]]:
    return _score_normalized(entry, _normalized_parts(query_parts))


def retrieve(
    entries: Iterable[KBEntry],
    query_parts: Sequence[str],
    *,
    top_k: int = 3,
) -> list[RetrievedEntry]:
    """Return scored entries above zero, sorted by score/confidence/id desc."""
    if top_k <= 0:
        return []
    normalized_parts = _normalized_parts(query_parts)
    if not normalized_parts:
        return []

    scored: list[RetrievedEntry] = []
    for entry in entries:
        score, matched = _score_normalized(entry, normalized_parts)
        if score > 0:
            scored.append(
                RetrievedEntry(
                    entry=entry,
                    score=score,
                    matched_cues=matched,
                )
            )
    scored.sort(key=lambda item: (-item.score, -item.entry.confidence, item.entry.id))
    return scored[:top_k]
