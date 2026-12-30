from __future__ import annotations

import copy
import json
import unittest

from perception.schema import (
    PerceptionSchemaError,
    parse_observation,
    validate_observation,
)
from tests.helpers import valid_observation_dict


class PerceptionSchemaTests(unittest.TestCase):
    def test_minimal_valid_observation(self) -> None:
        data = valid_observation_dict()
        observation = validate_observation(data)
        self.assertEqual(observation.scene_type, "exploration")
        self.assertEqual(len(observation.key_elements), 2)
        self.assertIsNone(observation.notable_change)
        self.assertIsNone(observation.player_state)
        self.assertIsNone(observation.cultural_hint)

    def test_full_valid_observation(self) -> None:
        data = valid_observation_dict()
        data["notable_change"] = "画面右侧出现一道新的拱门"
        data["player_state"] = {"status": "alive", "context": "角色站立"}
        data["cultural_hint"] = {
            "text": "像天主教的圣心图案",
            "confidence": 0.3,
            "uncertain": True,
        }
        observation = validate_observation(data)
        self.assertEqual(observation.player_state, {"status": "alive", "context": "角色站立"})
        self.assertEqual(observation.cultural_hint["confidence"], 0.3)

    def test_fenced_json_is_extracted(self) -> None:
        data = valid_observation_dict()
        text = (
            "先说明一下：\n```json\n"
            + json.dumps(data, ensure_ascii=False)
            + "\n```\n以上。"
        )
        observation = parse_observation(text)
        self.assertEqual(observation.scene_type, "exploration")

    def test_missing_top_level_field_rejected(self) -> None:
        data = valid_observation_dict()
        del data["key_elements"]
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_extra_top_level_field_rejected(self) -> None:
        data = valid_observation_dict()
        data["artwork_name"] = "蒙娜丽莎"
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_extra_element_field_rejected(self) -> None:
        data = valid_observation_dict()
        data["key_elements"][0]["cultural_claim"] = "这是某教堂"
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_bad_scene_type_rejected(self) -> None:
        data = valid_observation_dict()
        data["scene_type"] = "dialogue"
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_bad_confidence_values_rejected(self) -> None:
        for value in (-0.1, 1.1, True, "0.5"):
            with self.subTest(value=value):
                data = valid_observation_dict()
                data["key_elements"][0]["confidence"] = value
                with self.assertRaises(PerceptionSchemaError):
                    validate_observation(data)

    def test_empty_description_rejected(self) -> None:
        data = valid_observation_dict()
        data["key_elements"][0]["description"] = "   "
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_at_most_five_elements(self) -> None:
        data = valid_observation_dict()
        element = data["key_elements"][0]
        data["key_elements"] = [copy.deepcopy(element) for _ in range(6)]
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_hint_must_be_low_confidence_and_uncertain(self) -> None:
        cases = [
            {"text": "像圣像", "confidence": 0.3, "uncertain": False},
            {"text": "像圣像", "confidence": 0.5, "uncertain": True},
            {"text": "像圣像", "confidence": 0.3, "uncertain": True, "claim": "x"},
        ]
        for hint in cases:
            with self.subTest(hint=hint):
                data = valid_observation_dict()
                data["cultural_hint"] = hint
                with self.assertRaises(PerceptionSchemaError):
                    validate_observation(data)

    def test_player_state_extra_field_rejected(self) -> None:
        data = valid_observation_dict()
        data["player_state"] = {"status": "alive", "unexpected": "x"}
        with self.assertRaises(PerceptionSchemaError):
            validate_observation(data)

    def test_parse_rejects_non_json(self) -> None:
        with self.assertRaises(PerceptionSchemaError):
            parse_observation("not json at all")


if __name__ == "__main__":
    unittest.main()
