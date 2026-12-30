from __future__ import annotations

import base64
import copy
import io
import json
import unittest

from PIL import Image

from perception.client import (
    PerceptionClient,
    encode_image_base64,
)
from perception.prompt import PERCEPTION_JSON_SCHEMA
from tests.helpers import (
    FakeOllama,
    TempDirTestCase,
    chat_response,
    make_config,
    solid_image,
    valid_observation_dict,
)


class PerceptionClientTests(TempDirTestCase):
    def _valid_response(self) -> str:
        return json.dumps(valid_observation_dict(), ensure_ascii=False)

    def test_success_calls_model_with_fixed_schema_and_image(self) -> None:
        fake = FakeOllama([chat_response(self._valid_response())])
        config = make_config(self.tmp_path)
        client = PerceptionClient(config, client=fake)

        result = client.observe(solid_image())

        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.observation.scene_type, "exploration")
        self.assertEqual(result.metrics.load_ms, 1000.0)
        self.assertEqual(result.metrics.eval_ms, 500.0)

        call = fake.calls[0]
        self.assertEqual(call["model"], "qwen3.5:4b")
        self.assertEqual(call["format"], PERCEPTION_JSON_SCHEMA)
        self.assertEqual(call["keep_alive"], "2m")
        self.assertFalse(call["stream"])
        self.assertIs(call["think"], False)
        self.assertEqual(call["options"]["temperature"], 0.1)
        self.assertEqual(call["options"]["num_ctx"], 8192)
        self.assertEqual(call["options"]["num_predict"], 600)

        messages = call["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertNotIn("Blasphemous", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(len(messages[1]["images"]), 1)
        with Image.open(
            io.BytesIO(base64.b64decode(messages[1]["images"][0]))
        ) as decoded:
            self.assertEqual(decoded.size, (320, 180))
            self.assertEqual(decoded.format, "JPEG")

    def test_retry_after_invalid_output_then_valid(self) -> None:
        fake = FakeOllama(
            [
                chat_response("this is not json"),
                chat_response(self._valid_response()),
            ]
        )
        config = make_config(self.tmp_path)
        client = PerceptionClient(config, client=fake)

        result = client.observe(solid_image())

        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(len(fake.calls[0]["messages"]), 2)
        self.assertEqual(len(fake.calls[1]["messages"]), 4)
        self.assertEqual(fake.calls[1]["messages"][2]["role"], "assistant")
        self.assertIn("未通过校验", fake.calls[1]["messages"][3]["content"])

    def test_all_invalid_outputs_degrade_to_empty_observation(self) -> None:
        fake = FakeOllama(
            [
                chat_response("not json"),
                chat_response("still not json"),
            ]
        )
        config = make_config(self.tmp_path)
        client = PerceptionClient(config, client=fake)

        result = client.observe(solid_image())

        self.assertFalse(result.ok)
        self.assertIsNone(result.observation)
        self.assertEqual(result.attempts, 2)
        self.assertTrue(result.error)
        self.assertEqual(result.raw_output, "still not json")

    def test_transport_error_is_not_retried(self) -> None:
        fake = FakeOllama([RuntimeError("connection boom")])
        config = make_config(self.tmp_path)
        client = PerceptionClient(config, client=fake)

        result = client.observe(solid_image())

        self.assertFalse(result.ok)
        self.assertIsNone(result.observation)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("connection boom", result.error)

    def test_think_null_omits_argument(self) -> None:
        def mutate(data: dict) -> None:
            data["perception"]["think"] = None

        fake = FakeOllama([chat_response(self._valid_response())])
        config = make_config(self.tmp_path, mutate)
        client = PerceptionClient(config, client=fake)
        result = client.observe(solid_image())

        self.assertTrue(result.ok)
        self.assertNotIn("think", fake.calls[0])

    def test_image_encoding_resizes_and_uses_configured_format(self) -> None:
        encoded = encode_image_base64(
            solid_image((200, 100)),
            max_side=100,
            image_format="jpeg",
            image_quality=85,
        )
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
            self.assertEqual(decoded.size, (100, 50))
            self.assertEqual(decoded.format, "JPEG")

        png = encode_image_base64(
            solid_image((80, 40)),
            max_side=500,
            image_format="png",
            image_quality=85,
        )
        with Image.open(io.BytesIO(base64.b64decode(png))) as decoded:
            self.assertEqual(decoded.size, (80, 40))
            self.assertEqual(decoded.format, "PNG")


if __name__ == "__main__":
    unittest.main()
