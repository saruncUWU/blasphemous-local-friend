from __future__ import annotations

import unittest

from models import RetrievedEntry
from reasoning.policy import (
    evaluate_gate,
    scene_silence_reason,
    select_llm_candidates,
)
from tests.helpers import make_entry


def _retrieved(
    entry_id: str,
    *,
    score: int = 2,
    confidence: float = 0.9,
) -> RetrievedEntry:
    return RetrievedEntry(
        entry=make_entry(entry_id, confidence=confidence),
        score=score,
        matched_cues=("金色圣心",),
    )


def _gate(
    retrieved: list[RetrievedEntry],
    *,
    spoken: set[str] | None = None,
    last_spoken_at: float | None = None,
    now: float = 100.0,
    cooldown_s: float = 60.0,
    min_score: int = 2,
    min_margin: int = 1,
    min_entry_confidence: float = 0.6,
):
    return evaluate_gate(
        retrieved,
        spoken_entry_ids=spoken or set(),
        last_spoken_at=last_spoken_at,
        now=now,
        cooldown_s=cooldown_s,
        min_score=min_score,
        min_margin=min_margin,
        min_entry_confidence=min_entry_confidence,
    )


class PolicyTests(unittest.TestCase):
    def test_scene_gate(self) -> None:
        self.assertIsNone(scene_silence_reason("exploration", ["exploration"]))
        self.assertEqual(
            scene_silence_reason("cutscene", ["exploration"]),
            "scene_not_allowed",
        )

    def test_empty_or_weak_match_is_silence(self) -> None:
        self.assertEqual(_gate([]).reason, "no_kb_match")
        self.assertEqual(_gate([_retrieved("a", score=1)]).reason, "no_kb_match")
        self.assertTrue(_gate([_retrieved("a", score=2)]).allowed)

    def test_ambiguous_match_requires_margin(self) -> None:
        tied = [_retrieved("a", score=2), _retrieved("b", score=2)]
        self.assertEqual(_gate(tied).reason, "ambiguous_match")
        clear = [_retrieved("a", score=3), _retrieved("b", score=2)]
        self.assertTrue(_gate(clear).allowed)
        self.assertTrue(
            _gate(
                [_retrieved("a", score=3), _retrieved("b", score=2)],
                min_margin=1,
            ).allowed
        )
        self.assertEqual(
            _gate(
                [_retrieved("a", score=3), _retrieved("b", score=2)],
                min_margin=2,
            ).reason,
            "ambiguous_match",
        )

    def test_low_confidence_entry_is_silence(self) -> None:
        gate = _gate([_retrieved("a", confidence=0.59)])
        self.assertEqual(gate.reason, "entry_low_confidence")
        self.assertTrue(_gate([_retrieved("a", confidence=0.6)]).allowed)

    def test_already_spoken(self) -> None:
        gate = _gate([_retrieved("a")], spoken={"a"})
        self.assertEqual(gate.reason, "already_spoken")

    def test_cooldown_boundary(self) -> None:
        gate = _gate(
            [_retrieved("a")],
            last_spoken_at=100.0,
            now=159.9,
            cooldown_s=60.0,
        )
        self.assertEqual(gate.reason, "cooldown")
        self.assertTrue(
            _gate(
                [_retrieved("a")],
                last_spoken_at=100.0,
                now=160.0,
                cooldown_s=60.0,
            ).allowed
        )

    def test_gate_order_prefers_already_spoken_over_cooldown(self) -> None:
        gate = _gate(
            [_retrieved("a")],
            spoken={"a"},
            last_spoken_at=100.0,
            now=100.0,
        )
        self.assertEqual(gate.reason, "already_spoken")

    def test_select_llm_candidates_filters_weak_low_confidence_and_spoken(self) -> None:
        candidates = [
            _retrieved("a", score=3, confidence=0.9),
            _retrieved("b", score=1, confidence=0.9),
            _retrieved("c", score=2, confidence=0.5),
            _retrieved("d", score=2, confidence=0.9),
        ]
        selected = select_llm_candidates(
            candidates,
            spoken_entry_ids={"d"},
            min_score=2,
            min_entry_confidence=0.6,
        )
        self.assertEqual([item.entry.id for item in selected], ["a"])


if __name__ == "__main__":
    unittest.main()
