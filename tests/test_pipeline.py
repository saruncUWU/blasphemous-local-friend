from __future__ import annotations

import io
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock

from capture.screenshot import CaptureError
from models import (
    CallMetrics,
    PerceptionResult,
    ReasoningResult,
)
from pipeline import Companion
from reasoning.cache import JsonFileCache
from tests.helpers import (
    TempDirTestCase,
    FakePerception,
    FakeReasoning,
    make_config,
    make_entry,
    make_observation,
    perception_result,
    read_log_records,
    reasoning_silence,
    reasoning_speak,
    solid_image,
)


class PipelineTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config = make_config(self.tmp_path)
        self.image_path = self.tmp_path / "shot.png"
        solid_image().save(self.image_path)

    def _companion(
        self,
        perception: FakePerception,
        reasoning: FakeReasoning,
        *,
        entries=None,
        cache=None,
        capture_screen_fn=None,
        get_foreground_title_fn=None,
        clock=time.monotonic,
    ) -> Companion:
        if entries is None:
            entries = [make_entry("entry-a")]
        return Companion(
            self.config,
            entries=entries,
            perception=perception,
            reasoning=reasoning,
            cache=cache,
            capture_screen_fn=capture_screen_fn,
            get_foreground_title_fn=get_foreground_title_fn,
            clock=clock,
        )

    def test_offline_speak_end_to_end(self) -> None:
        observation = make_observation()
        metrics = CallMetrics(
            total_ms=1600.0, load_ms=1000.0, eval_ms=500.0
        )
        perception = FakePerception(
            [perception_result(observation, metrics=metrics)]
        )
        reasoning = FakeReasoning(
            [reasoning_speak("entry-a", "这幅金色圣心图案是测试解说。")]
        )
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()) as output:
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["mode"], "offline")
        self.assertTrue(record["gate"]["allowed"])
        self.assertEqual(record["decision"]["action"], "speak")
        self.assertEqual(record["decision"]["cited_entry_ids"], ["entry-a"])
        self.assertEqual(record["decision"]["origin"], "llm")
        self.assertTrue(record["reasoning"]["called"])
        self.assertEqual(record["reasoning"]["ok"], True)
        candidates = record["retrieval"]["candidates"]
        self.assertEqual(candidates[0]["id"], "entry-a")
        self.assertEqual(candidates[0]["score"], 2)
        self.assertEqual(len(reasoning.calls), 1)
        self.assertEqual(reasoning.calls[0][1][0].entry.id, "entry-a")

        timings = record["timings_ms"]
        self.assertEqual(timings["perception_load"], 1000.0)
        self.assertEqual(timings["perception_infer"], 500.0)
        for key in ("capture", "perception", "retrieval", "reasoning", "output"):
            self.assertIsInstance(timings[key], float)
            self.assertGreaterEqual(timings[key], 0.0)
        self.assertAlmostEqual(
            timings["total"],
            round(
                sum(
                    timings[key]
                    for key in (
                        "capture",
                        "perception",
                        "retrieval",
                        "reasoning",
                        "output",
                    )
                ),
                2,
            ),
            places=2,
        )

        console = output.getvalue()
        self.assertIn("=== 层 1 感知 JSON ===", console)
        self.assertIn("=== KB 检索 ===", console)
        self.assertIn("=== 决策 JSON ===", console)
        self.assertIn('"action": "speak"', console)
        self.assertIn("entry-a", console)

        logged = read_log_records(self.config)
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["log_id"], record["log_id"])
        self.assertEqual(logged[0]["decision"]["action"], "speak")
        self.assertEqual(logged[0]["timings_ms"]["total"], timings["total"])

    def test_same_entry_is_silent_in_same_session(self) -> None:
        observation = make_observation()
        perception = FakePerception(
            [perception_result(observation), perception_result(observation)]
        )
        reasoning = FakeReasoning([reasoning_speak("entry-a")])
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            first = companion.handle_offline(self.image_path)
            second = companion.handle_offline(self.image_path)

        self.assertEqual(first["decision"]["action"], "speak")
        self.assertEqual(second["decision"]["reason"], "already_spoken")
        self.assertEqual(second["decision"]["action"], "silence")
        self.assertFalse(second["gate"]["allowed"])
        self.assertEqual(second["reasoning"]["called"], False)
        self.assertEqual(len(reasoning.calls), 1)

    def test_global_cooldown_silences_a_new_entry(self) -> None:
        entry_a = make_entry("entry-a")
        entry_b = make_entry(
            "entry-b", cues=("骷髅浮雕", "烛台")
        )
        obs_a = make_observation()
        obs_b = make_observation(("墙面布满骷髅浮雕", "旁边立着烛台"))
        perception = FakePerception(
            [perception_result(obs_a), perception_result(obs_b)]
        )
        reasoning = FakeReasoning(
            [reasoning_speak("entry-a"), reasoning_speak("entry-b")]
        )
        companion = self._companion(
            perception,
            reasoning,
            entries=[entry_a, entry_b],
            clock=lambda: 100.0,
        )

        with redirect_stdout(io.StringIO()):
            first = companion.handle_offline(self.image_path)
            second = companion.handle_offline(self.image_path)

        self.assertEqual(first["decision"]["action"], "speak")
        self.assertEqual(second["decision"]["reason"], "cooldown")
        self.assertEqual(len(reasoning.calls), 1)

    def test_perception_failure_becomes_silence_without_reasoning(self) -> None:
        failed = PerceptionResult(
            ok=False,
            observation=None,
            attempts=2,
            error="schema invalid",
        )
        perception = FakePerception([failed])
        reasoning = FakeReasoning([])
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["decision"]["action"], "silence")
        self.assertEqual(record["decision"]["reason"], "perception_failed")
        self.assertEqual(record["error"]["stage"], "perception")
        self.assertEqual(record["perception"]["attempts"], 2)
        self.assertEqual(record["reasoning"]["called"], False)
        self.assertEqual(record["retrieval"]["query"], None)
        self.assertEqual(reasoning.calls, [])

    def test_perception_exception_is_caught(self) -> None:
        perception = FakePerception([RuntimeError("boom")])
        reasoning = FakeReasoning([])
        companion = self._companion(perception, reasoning)
        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)
        self.assertEqual(record["decision"]["reason"], "perception_failed")
        self.assertIn("视觉调用异常", record["error"]["message"])

    def test_scene_gate_skips_retrieval_and_reasoning(self) -> None:
        observation = make_observation(scene_type="cutscene")
        perception = FakePerception([perception_result(observation)])
        reasoning = FakeReasoning([])
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["decision"]["reason"], "scene_not_allowed")
        self.assertEqual(record["retrieval"]["query"], None)
        self.assertEqual(record["retrieval"]["candidates"], [])
        self.assertEqual(record["reasoning"]["called"], False)
        self.assertEqual(record["timings_ms"]["retrieval"], None)
        self.assertEqual(reasoning.calls, [])

    def test_no_kb_match_skips_reasoning(self) -> None:
        observation = make_observation(("一条空荡荡的走廊",))
        perception = FakePerception([perception_result(observation)])
        reasoning = FakeReasoning([])
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["decision"]["reason"], "no_kb_match")
        self.assertEqual(record["retrieval"]["candidates"], [])
        self.assertEqual(record["reasoning"]["called"], False)
        self.assertEqual(reasoning.calls, [])

    def test_llm_silence_does_not_mark_entry_spoken(self) -> None:
        observation = make_observation()
        perception = FakePerception(
            [perception_result(observation), perception_result(observation)]
        )
        reasoning = FakeReasoning(
            [reasoning_silence(), reasoning_speak("entry-a")]
        )
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            first = companion.handle_offline(self.image_path)
            second = companion.handle_offline(self.image_path)

        self.assertEqual(first["decision"]["reason"], "llm_silence")
        self.assertEqual(first["decision"]["origin"], "llm")
        self.assertTrue(first["gate"]["allowed"])
        self.assertEqual(second["decision"]["action"], "speak")
        self.assertEqual(len(reasoning.calls), 2)

    def test_invalid_llm_citation_is_rejected_again_by_pipeline(self) -> None:
        observation = make_observation()
        perception = FakePerception([perception_result(observation)])
        reasoning = FakeReasoning(
            [reasoning_speak("entry-a", cited=["entry-x"])]
        )
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["decision"]["action"], "silence")
        self.assertEqual(record["decision"]["reason"], "invalid_citation")
        self.assertEqual(record["decision"]["origin"], "llm")
        self.assertEqual(record["error"]["stage"], "reasoning")

    def test_reasoning_failure_becomes_silence(self) -> None:
        observation = make_observation()
        perception = FakePerception([perception_result(observation)])
        failure = ReasoningResult(
            ok=False,
            decision=None,
            attempts=1,
            error_code="llm_failed",
            error="connection boom",
        )
        reasoning = FakeReasoning([failure])
        companion = self._companion(perception, reasoning)

        with redirect_stdout(io.StringIO()):
            record = companion.handle_offline(self.image_path)

        self.assertEqual(record["decision"]["reason"], "llm_failed")
        self.assertEqual(record["decision"]["origin"], "llm")
        self.assertEqual(record["error"]["message"], "connection boom")
        self.assertEqual(record["reasoning"]["error_code"], "llm_failed")

    def test_cache_hit_skips_reasoning(self) -> None:
        observation = make_observation()
        cache = JsonFileCache(self.config.paths.cache)
        first_companion = self._companion(
            FakePerception([perception_result(observation)]),
            FakeReasoning([reasoning_speak("entry-a", "缓存里的解说")]),
            cache=cache,
        )
        with redirect_stdout(io.StringIO()):
            first = first_companion.handle_offline(self.image_path)
        self.assertEqual(first["decision"]["origin"], "llm")

        second_reasoning = FakeReasoning([])
        second_companion = self._companion(
            FakePerception([perception_result(observation)]),
            second_reasoning,
            cache=cache,
        )
        with redirect_stdout(io.StringIO()):
            second = second_companion.handle_offline(self.image_path)

        self.assertEqual(second["decision"]["origin"], "cache")
        self.assertEqual(second["decision"]["text"], "缓存里的解说")
        self.assertEqual(second["reasoning"]["called"], False)
        self.assertEqual(second_reasoning.calls, [])

    def test_realtime_foreground_gate_skips_capture(self) -> None:
        capture = Mock(side_effect=AssertionError("must not capture"))
        perception = FakePerception([])
        reasoning = FakeReasoning([])
        companion = self._companion(
            perception,
            reasoning,
            capture_screen_fn=capture,
            get_foreground_title_fn=lambda: "Notepad",
        )

        with redirect_stdout(io.StringIO()):
            record = companion.handle_realtime("hotkey")

        self.assertEqual(record["decision"]["reason"], "game_not_foreground")
        self.assertFalse(record["foreground"]["ok"])
        self.assertEqual(record["foreground"]["title"], "Notepad")
        capture.assert_not_called()
        self.assertEqual(perception.calls, [])
        self.assertEqual(record["perception"]["attempted"], False)
        self.assertEqual(record["image_path"], None)

    def test_realtime_capture_failure_is_logged(self) -> None:
        capture = Mock(side_effect=CaptureError("screen unavailable"))
        perception = FakePerception([])
        reasoning = FakeReasoning([])
        companion = self._companion(
            perception,
            reasoning,
            capture_screen_fn=capture,
            get_foreground_title_fn=lambda: "Blasphemous 2",
        )

        with redirect_stdout(io.StringIO()):
            record = companion.handle_realtime("hotkey")

        self.assertEqual(record["decision"]["reason"], "capture_failed")
        self.assertEqual(record["error"]["stage"], "capture")
        self.assertEqual(perception.calls, [])
        self.assertEqual(len(read_log_records(self.config)), 1)

    def test_realtime_success_saves_screenshot(self) -> None:
        observation = make_observation()
        capture = Mock(return_value=solid_image())
        perception = FakePerception([perception_result(observation)])
        reasoning = FakeReasoning([reasoning_speak("entry-a")])
        companion = self._companion(
            perception,
            reasoning,
            capture_screen_fn=capture,
            get_foreground_title_fn=lambda: "Blasphemous 2",
        )

        with redirect_stdout(io.StringIO()):
            record = companion.handle_realtime("hotkey")

        self.assertEqual(record["decision"]["action"], "speak")
        self.assertEqual(record["mode"], "realtime")
        self.assertTrue(record["foreground"]["ok"])
        self.assertEqual(record["foreground"]["title"], "Blasphemous 2")
        self.assertIsNone(record["frame_change_score"])
        self.assertIsNotNone(record["image_path"])
        self.assertTrue((self.config.root / record["image_path"]).is_file())
        capture.assert_called_once_with(
            self.config.capture.monitor, self.config.capture.region
        )

    def test_offline_missing_image_raises_capture_error(self) -> None:
        perception = FakePerception([])
        reasoning = FakeReasoning([])
        companion = self._companion(perception, reasoning)
        with self.assertRaises(CaptureError):
            companion.handle_offline(self.tmp_path / "missing.png")


if __name__ == "__main__":
    unittest.main()
