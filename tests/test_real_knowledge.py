from __future__ import annotations

import unittest

from config import load_config
from knowledge.loader import load_knowledge_base
from knowledge.retriever import query_parts_from_observation, retrieve
from reasoning.policy import evaluate_gate
from tests.helpers import PROJECT_ROOT, make_observation


class RealKnowledgeBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(PROJECT_ROOT / "config.yaml")
        cls.entries = load_knowledge_base(PROJECT_ROOT / "knowledge_base")
        cls.by_id = {entry.id: entry for entry in cls.entries}

    def test_p0_seed_entries_are_present_and_valid(self) -> None:
        expected = {
            "seville-skyline-giralda",
            "gothic-pointed-arches",
            "cordoba-red-white-arches",
            "caryatid-atlas-altar",
            "capirote-choir-of-thorns",
        }
        self.assertTrue(expected.issubset(self.by_id))
        self.assertGreaterEqual(len(self.entries), 5)
        for entry in self.entries:
            self.assertTrue(entry.visual_cues)
            self.assertTrue(entry.commentary_points)
            self.assertTrue(entry.sources)
            self.assertGreaterEqual(entry.confidence, 0.0)
            self.assertLessEqual(entry.confidence, 1.0)

    def test_five_region_queries_hit_their_entries(self) -> None:
        cases = {
            "seville-skyline-giralda": (
                "远处有多座高耸的塔楼和圆顶建筑，形成城市天际线轮廓。",
            ),
            "gothic-pointed-arches": (
                "高耸的石质塔楼结构，顶部有尖顶和拱形窗洞。",
                "横跨画面的拱形石桥结构，桥间悬着蓝色链条。",
            ),
            "cordoba-red-white-arches": (
                "多排红白相间条纹的半圆形拱门结构，由石柱支撑，形成连续的廊道。",
            ),
            "caryatid-atlas-altar": (
                "中央的装饰性祭坛状建筑，底部由扭曲的人形雕塑支撑。",
            ),
            "capirote-choir-of-thorns": (
                "一座头戴尖顶帽、身披长袍的雕像立在石台上，双手各持发光的剑刃。",
            ),
        }
        for expected_id, descriptions in cases.items():
            with self.subTest(expected_id=expected_id):
                observation = make_observation(descriptions)
                retrieved = retrieve(
                    self.entries,
                    query_parts_from_observation(observation),
                    top_k=self.config.knowledge.top_k,
                )
                self.assertTrue(retrieved)
                self.assertEqual(retrieved[0].entry.id, expected_id)
                gate = evaluate_gate(
                    retrieved,
                    spoken_entry_ids=set(),
                    last_spoken_at=None,
                    now=0.0,
                    cooldown_s=self.config.speech.cooldown_s,
                    min_score=self.config.knowledge.min_score,
                    min_margin=self.config.knowledge.min_margin,
                    min_entry_confidence=self.config.knowledge.min_entry_confidence,
                )
                self.assertTrue(gate.allowed, gate.reason)


if __name__ == "__main__":
    unittest.main()
