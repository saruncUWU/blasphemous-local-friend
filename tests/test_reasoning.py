from __future__ import annotations

import json
import unittest

from models import RetrievedEntry
from reasoning.client import ReasoningClient
from reasoning.prompt import DECISION_JSON_SCHEMA, build_messages
from reasoning.validate import (
    CitationError,
    DecisionValidationError,
    parse_decision,
    validate_decision,
)
from tests.helpers import (
    FakeOllama,
    TempDirTestCase,
    chat_response,
    make_config,
    make_entry,
    make_observation,
)


def _candidate(entry_id: str = "entry-a", score: int = 2) -> RetrievedEntry:
    return RetrievedEntry(
        entry=make_entry(entry_id),
        score=score,
        matched_cues=("金色圣心",),
    )


def _decision_text(**overrides) -> str:
    data = {
        "action": "speak",
        "text": "这幅金色圣心图案是测试用的文化解说。",
        "cited_entry_ids": ["entry-a"],
        "confidence": 0.8,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


class ValidationTests(unittest.TestCase):
    def test_valid_speak(self) -> None:
        decision = validate_decision(
            json.loads(_decision_text()),
            {"entry-a"},
        )
        self.assertEqual(decision.action, "speak")
        self.assertEqual(decision.cited_entry_ids, ["entry-a"])

    def test_citations_are_deduplicated(self) -> None:
        decision = validate_decision(
            json.loads(_decision_text(cited_entry_ids=["entry-a", "entry-a"])),
            {"entry-a"},
        )
        self.assertEqual(decision.cited_entry_ids, ["entry-a"])

    def test_valid_silence(self) -> None:
        decision = validate_decision(
            {
                "action": "silence",
                "text": "",
                "cited_entry_ids": [],
                "confidence": 0.0,
            },
            {"entry-a"},
        )
        self.assertEqual(decision.action, "silence")

    def test_unknown_citation_is_a_citation_error(self) -> None:
        with self.assertRaises(CitationError):
            validate_decision(
                json.loads(_decision_text(cited_entry_ids=["entry-x"])),
                {"entry-a"},
            )

    def test_speak_requires_text_and_citations(self) -> None:
        for overrides in (
            {"text": ""},
            {"cited_entry_ids": []},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(DecisionValidationError):
                    validate_decision(
                        json.loads(_decision_text(**overrides)),
                        {"entry-a"},
                    )

    def test_silence_rejects_text_and_citations(self) -> None:
        for overrides in (
            {"text": "不该说"},
            {"cited_entry_ids": ["entry-a"]},
        ):
            with self.subTest(overrides=overrides):
                data = {
                    "action": "silence",
                    "text": "",
                    "cited_entry_ids": [],
                    "confidence": 0.0,
                }
                data.update(overrides)
                with self.assertRaises(DecisionValidationError):
                    validate_decision(data, {"entry-a"})

    def test_extra_field_rejected(self) -> None:
        data = json.loads(_decision_text())
        data["reasoning"] = "hidden"
        with self.assertRaises(DecisionValidationError):
            validate_decision(data, {"entry-a"})

    def test_confidence_and_types_rejected(self) -> None:
        for overrides in (
            {"confidence": 1.2},
            {"confidence": True},
            {"action": "shout"},
            {"cited_entry_ids": "entry-a"},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(DecisionValidationError):
                    validate_decision(
                        json.loads(_decision_text(**overrides)),
                        {"entry-a"},
                    )

    def test_parse_fenced_json(self) -> None:
        text = "```json\n" + _decision_text() + "\n```"
        decision = parse_decision(text, {"entry-a"})
        self.assertEqual(decision.action, "speak")

    def test_prompt_contains_observation_and_candidate(self) -> None:
        messages = build_messages(
            make_observation(),
            [_candidate()],
        )
        user = messages[1]["content"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("金色圣心", user)
        self.assertIn("entry-a", user)
        self.assertIn("cited_entry_ids", messages[0]["content"])


class ReasoningClientTests(TempDirTestCase):
    def test_success_calls_configured_model_and_schema(self) -> None:
        fake = FakeOllama([chat_response(_decision_text())])
        config = make_config(self.tmp_path)
        client = ReasoningClient(config, client=fake)

        result = client.propose(make_observation(), [_candidate()])

        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.decision.action, "speak")
        call = fake.calls[0]
        self.assertEqual(call["model"], "qwen3.5:4b")
        self.assertEqual(call["format"], DECISION_JSON_SCHEMA)
        self.assertEqual(call["keep_alive"], "2m")
        self.assertIs(call["think"], False)
        self.assertEqual(call["options"]["temperature"], 0.2)
        self.assertEqual(call["options"]["num_predict"], 256)
        self.assertIn("entry-a", call["messages"][1]["content"])

    def test_valid_silence_is_a_successful_result(self) -> None:
        silence = json.dumps(
            {
                "action": "silence",
                "text": "",
                "cited_entry_ids": [],
                "confidence": 0.0,
            },
            ensure_ascii=False,
        )
        fake = FakeOllama([chat_response(silence)])
        config = make_config(self.tmp_path)
        client = ReasoningClient(config, client=fake)
        result = client.propose(make_observation(), [_candidate()])
        self.assertTrue(result.ok)
        self.assertEqual(result.decision.action, "silence")

    def test_invalid_citation_can_retry_when_configured(self) -> None:
        def mutate(data: dict) -> None:
            data["reasoning"]["max_attempts"] = 2

        fake = FakeOllama(
            [
                chat_response(_decision_text(cited_entry_ids=["entry-x"])),
                chat_response(_decision_text()),
            ]
        )
        config = make_config(self.tmp_path, mutate)
        client = ReasoningClient(config, client=fake)

        result = client.propose(make_observation(), [_candidate()])

        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(fake.calls), 2)
        self.assertIn("候选 id", fake.calls[1]["messages"][3]["content"])

    def test_invalid_output_returns_error_code(self) -> None:
        fake = FakeOllama([chat_response("not json")])
        config = make_config(self.tmp_path)
        client = ReasoningClient(config, client=fake)
        result = client.propose(make_observation(), [_candidate()])
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "invalid_llm_output")

    def test_bad_citation_returns_citation_error_code(self) -> None:
        fake = FakeOllama(
            [chat_response(_decision_text(cited_entry_ids=["entry-x"]))]
        )
        config = make_config(self.tmp_path)
        client = ReasoningClient(config, client=fake)
        result = client.propose(make_observation(), [_candidate()])
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "invalid_citation")

    def test_transport_failure_returns_llm_failed(self) -> None:
        fake = FakeOllama([RuntimeError("boom")])
        config = make_config(self.tmp_path)
        client = ReasoningClient(config, client=fake)
        result = client.propose(make_observation(), [_candidate()])
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "llm_failed")
        self.assertEqual(result.attempts, 1)


if __name__ == "__main__":
    unittest.main()
