from __future__ import annotations

import unittest
from datetime import date
from pathlib import Path

from knowledge.loader import KBError, load_entry, load_knowledge_base
from knowledge.retriever import (
    normalize_for_match,
    query_parts_from_observation,
    retrieve,
    score_entry,
)
from tests.helpers import (
    TempDirTestCase,
    make_entry,
    make_observation,
    write_kb_entry,
)


class KnowledgeLoaderTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.kb_dir = self.tmp_path / "knowledge_base"
        self.kb_dir.mkdir()

    def test_load_ignores_docs_and_sorts_entries(self) -> None:
        write_kb_entry(self.kb_dir, "entry-b")
        write_kb_entry(self.kb_dir, "entry-a")
        (self.kb_dir / "README.md").write_text("# docs", encoding="utf-8")
        (self.kb_dir / "_template.md").write_text("template", encoding="utf-8")

        entries = load_knowledge_base(self.kb_dir)
        self.assertEqual([entry.id for entry in entries], ["entry-a", "entry-b"])

    def test_valid_entry_fields_round_trip(self) -> None:
        path = write_kb_entry(
            self.kb_dir,
            "entry-a",
            fields={
                "commentary_points": ["要点一", "要点二"],
                "sources": [
                    {
                        "title": "测试来源",
                        "locator": "p. 1",
                        "accessed": date(2026, 12, 25),
                    }
                ],
            },
        )
        entry = load_entry(path)
        self.assertEqual(entry.id, "entry-a")
        self.assertEqual(entry.visual_cues, ("金色圣心", "石雕祭坛"))
        self.assertEqual(entry.commentary_points, ("要点一", "要点二"))
        self.assertEqual(entry.sources[0].accessed, "2026-12-25")
        self.assertAlmostEqual(entry.confidence, 0.9)

    def test_missing_field_is_rejected(self) -> None:
        write_kb_entry(self.kb_dir, "entry-a", drop=("commentary_points",))
        with self.assertRaisesRegex(KBError, "commentary_points"):
            load_knowledge_base(self.kb_dir)

    def test_unknown_field_is_rejected(self) -> None:
        write_kb_entry(self.kb_dir, "entry-a", fields={"unexpected": "x"})
        with self.assertRaisesRegex(KBError, "unexpected"):
            load_knowledge_base(self.kb_dir)

    def test_filename_must_match_id(self) -> None:
        write_kb_entry(self.kb_dir, "entry-a", fields={"id": "other-id"})
        with self.assertRaisesRegex(KBError, "文件名主干"):
            load_knowledge_base(self.kb_dir)

    def test_source_requires_a_locator_or_url(self) -> None:
        write_kb_entry(
            self.kb_dir,
            "entry-a",
            fields={"sources": [{"title": "只有标题"}]},
        )
        with self.assertRaisesRegex(KBError, "url 或 locator"):
            load_knowledge_base(self.kb_dir)

    def test_url_must_be_http(self) -> None:
        write_kb_entry(
            self.kb_dir,
            "entry-a",
            fields={
                "sources": [{"title": "来源", "url": "ftp://example.test/x"}]
            },
        )
        with self.assertRaisesRegex(KBError, "http"):
            load_knowledge_base(self.kb_dir)

    def test_short_visual_cue_is_rejected(self) -> None:
        write_kb_entry(
            self.kb_dir,
            "entry-a",
            fields={"visual_cues": ["短"]},
        )
        with self.assertRaisesRegex(KBError, "visual_cues"):
            load_knowledge_base(self.kb_dir)

    def test_confidence_must_be_in_range(self) -> None:
        write_kb_entry(self.kb_dir, "entry-a", confidence=1.2)
        with self.assertRaisesRegex(KBError, "confidence"):
            load_knowledge_base(self.kb_dir)

    def test_missing_directory_is_rejected(self) -> None:
        with self.assertRaises(KBError):
            load_knowledge_base(self.tmp_path / "missing")


class RetrieverTests(unittest.TestCase):
    def test_scores_distinct_cues_and_ranks_by_score_first(self) -> None:
        first = make_entry(
            "entry-a",
            cues=("金色圣心", "石雕祭坛"),
            confidence=0.65,
        )
        second = make_entry(
            "entry-b",
            cues=("金色圣心", "彩色玻璃窗"),
            confidence=0.99,
        )
        query = [
            "墙上有一幅金色圣心图案",
            "前方是高大的石雕祭坛",
        ]

        results = retrieve([first, second], query, top_k=3)
        self.assertEqual([item.entry.id for item in results], ["entry-a", "entry-b"])
        self.assertEqual(results[0].score, 2)
        self.assertEqual(results[1].score, 1)
        self.assertEqual(
            set(results[0].matched_cues), {"金色圣心", "石雕祭坛"}
        )

    def test_ranking_uses_confidence_then_id(self) -> None:
        a = make_entry("entry-a", cues=("金色圣心",), confidence=0.7)
        b = make_entry("entry-b", cues=("金色圣心",), confidence=0.9)
        c = make_entry("entry-c", cues=("金色圣心",), confidence=0.9)
        results = retrieve([a, c, b], ["金色圣心"], top_k=3)
        self.assertEqual(
            [item.entry.id for item in results],
            ["entry-b", "entry-c", "entry-a"],
        )

    def test_query_normalization_handles_width_case_and_spaces(self) -> None:
        entry = make_entry(
            "entry-a",
            cues=("STAINED GLASS", "金色圣心"),
        )
        results = retrieve(
            [entry],
            ["ＳＴＡＩＮＥＤ　ＧＬＡＳＳ", "金色 圣心"],
            top_k=3,
        )
        self.assertEqual(results[0].score, 2)
        self.assertEqual(normalize_for_match(" Ａ B "), "ab")

    def test_cue_counts_only_once_per_entry(self) -> None:
        entry = make_entry(
            "entry-a",
            cues=("金色圣心", "金色圣心"),
        )
        score, matched = score_entry(entry, ["金色圣心", "金色圣心又出现"])
        self.assertEqual(score, 1)
        self.assertEqual(matched, ("金色圣心",))

    def test_top_k_and_no_match(self) -> None:
        entries = [
            make_entry("entry-a", cues=("金色圣心",)),
            make_entry("entry-b", cues=("金色圣心",)),
            make_entry("entry-c", cues=("金色圣心",)),
        ]
        results = retrieve(entries, ["金色圣心"], top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(retrieve(entries, ["完全无关"], top_k=2), [])
        self.assertEqual(retrieve(entries, [], top_k=2), [])
        self.assertEqual(retrieve(entries, ["金色圣心"], top_k=0), [])

    def test_query_uses_descriptions_only_not_hint(self) -> None:
        observation = make_observation(
            ("一片空荡荡的走廊",),
            cultural_hint={
                "text": "金色圣心",
                "confidence": 0.3,
                "uncertain": True,
            },
        )
        self.assertEqual(query_parts_from_observation(observation), ["一片空荡荡的走廊"])
        entry = make_entry("entry-a", cues=("金色圣心",))
        results = retrieve(
            [entry],
            query_parts_from_observation(observation),
            top_k=3,
        )
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
