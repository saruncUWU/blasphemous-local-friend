"""Deterministic speak/silence rules. These run before any reasoning call."""

from __future__ import annotations

from typing import Iterable, Sequence

from models import GateResult, RetrievedEntry


def scene_silence_reason(
    scene_type: str, allowed_scene_types: Iterable[str]
) -> str | None:
    if scene_type in set(allowed_scene_types):
        return None
    return "scene_not_allowed"


def evaluate_gate(
    retrieved: Sequence[RetrievedEntry],
    *,
    spoken_entry_ids: set[str],
    last_spoken_at: float | None,
    now: float,
    cooldown_s: float,
    min_score: int,
    min_margin: int,
    min_entry_confidence: float,
) -> GateResult:
    """Checks the top-ranked entry only; an ambiguous tie is silence."""
    if not retrieved:
        return GateResult(False, "no_kb_match")

    top = retrieved[0]
    if top.score < min_score:
        return GateResult(False, "no_kb_match")

    if len(retrieved) > 1 and top.score - retrieved[1].score < min_margin:
        return GateResult(False, "ambiguous_match")

    if top.entry.confidence < min_entry_confidence:
        return GateResult(False, "entry_low_confidence")

    if top.entry.id in spoken_entry_ids:
        return GateResult(False, "already_spoken")

    if last_spoken_at is not None and now - last_spoken_at < cooldown_s:
        return GateResult(False, "cooldown")

    return GateResult(True, None)


def select_llm_candidates(
    retrieved: Sequence[RetrievedEntry],
    *,
    spoken_entry_ids: set[str],
    min_score: int,
    min_entry_confidence: float,
) -> list[RetrievedEntry]:
    """The gate passed, so only strong, unspoken entries reach the LLM."""
    return [
        item
        for item in retrieved
        if item.score >= min_score
        and item.entry.confidence >= min_entry_confidence
        and item.entry.id not in spoken_entry_ids
    ]
