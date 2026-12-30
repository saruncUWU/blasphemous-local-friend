from __future__ import annotations

import unittest

from models import RetrievedEntry
from reasoning.cache import JsonFileCache, make_cache_key
from tests.helpers import TempDirTestCase, make_entry


def _candidate(entry_id: str = "entry-a", score: int = 2) -> RetrievedEntry:
    return RetrievedEntry(
        entry=make_entry(entry_id),
        score=score,
        matched_cues=("金色圣心",),
    )


class CacheTests(TempDirTestCase):
    def test_key_is_stable_and_changes_with_inputs(self) -> None:
        candidates = [_candidate()]
        top = candidates[0].entry
        key = make_cache_key(top, candidates, "p0.1")
        self.assertEqual(key, make_cache_key(top, candidates, "p0.1"))
        self.assertNotEqual(key, make_cache_key(top, candidates, "p0.2"))

        changed_confidence = [
            RetrievedEntry(
                entry=make_entry(confidence=0.8),
                score=2,
                matched_cues=("金色圣心",),
            )
        ]
        self.assertNotEqual(
            key,
            make_cache_key(
                changed_confidence[0].entry,
                changed_confidence,
                "p0.1",
            ),
        )

        with_second = [_candidate(), _candidate("entry-b", score=1)]
        self.assertNotEqual(key, make_cache_key(top, with_second, "p0.1"))

    def test_round_trip_and_invalid_files(self) -> None:
        cache = JsonFileCache(self.tmp_path / "cache")
        key = "a" * 64
        payload = {
            "action": "speak",
            "text": "测试解说",
            "cited_entry_ids": ["entry-a"],
            "confidence": 0.8,
        }
        self.assertIsNone(cache.get(key))
        cache.put(key, payload)
        self.assertEqual(cache.get(key), payload)

        path = cache.directory / f"{key}.json"
        path.write_text("{broken", encoding="utf-8")
        self.assertIsNone(cache.get(key))
        path.write_text("[]", encoding="utf-8")
        self.assertIsNone(cache.get(key))

    def test_invalid_key_rejected(self) -> None:
        cache = JsonFileCache(self.tmp_path / "cache")
        with self.assertRaises(ValueError):
            cache.get("../escape")


if __name__ == "__main__":
    unittest.main()
