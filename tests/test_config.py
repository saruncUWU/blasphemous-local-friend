from __future__ import annotations

import unittest
from pathlib import Path

from config import ConfigError, load_config
from tests.helpers import (
    PROJECT_ROOT,
    TempDirTestCase,
    make_config,
    write_config_file,
)


class ConfigTests(TempDirTestCase):
    def test_repo_config_loads_with_expected_defaults(self) -> None:
        config = load_config(PROJECT_ROOT / "config.yaml")
        self.assertEqual(config.perception.model, "qwen3.5:4b")
        self.assertEqual(config.reasoning.model, "qwen3.5:4b")
        self.assertEqual(config.knowledge.top_k, 3)
        self.assertEqual(config.speech.allowed_scene_types, ("exploration",))
        self.assertFalse(config.cache.enabled)
        self.assertEqual(
            config.paths.knowledge_base, PROJECT_ROOT / "knowledge_base"
        )
        self.assertEqual(config.ollama.base_url, "http://127.0.0.1:11434")

    def test_relative_paths_resolve_from_config_directory(self) -> None:
        def mutate(data: dict) -> None:
            data["paths"] = {
                "knowledge_base": "kb",
                "logs": "generated/logs",
                "screenshots": "generated/screenshots",
                "cache": "generated/cache",
                "reports": "generated/reports",
                "reviews": "generated/reviews.jsonl",
            }

        config = make_config(self.tmp_path, mutate)
        self.assertEqual(config.paths.knowledge_base, self.tmp_path / "kb")
        self.assertEqual(
            config.paths.logs, self.tmp_path / "generated" / "logs"
        )
        self.assertTrue(config.paths.logs.is_dir())
        self.assertTrue(config.paths.reports.is_dir())

    def test_think_may_be_null(self) -> None:
        def mutate(data: dict) -> None:
            data["perception"]["think"] = None
            data["reasoning"]["think"] = None

        config = make_config(self.tmp_path, mutate)
        self.assertIsNone(config.perception.think)
        self.assertIsNone(config.reasoning.think)

    def test_missing_section_is_rejected(self) -> None:
        def mutate(data: dict) -> None:
            del data["reasoning"]

        path = write_config_file(self.tmp_path, mutate)
        with self.assertRaisesRegex(ConfigError, "缺少配置段: reasoning"):
            load_config(path)

    def test_non_local_ollama_url_is_rejected(self) -> None:
        def mutate(data: dict) -> None:
            data["ollama"]["base_url"] = "https://example.com:11434"

        path = write_config_file(self.tmp_path, mutate)
        with self.assertRaisesRegex(ConfigError, "本机回环地址"):
            load_config(path)

    def test_localhost_ollama_url_is_allowed(self) -> None:
        def mutate(data: dict) -> None:
            data["ollama"]["base_url"] = "http://localhost:11434/"

        path = write_config_file(self.tmp_path, mutate)
        config = load_config(path)
        self.assertEqual(config.ollama.base_url, "http://localhost:11434")

    def test_invalid_values_are_rejected_with_field_names(self) -> None:
        cases = [
            ("speech.cooldown_s", lambda d: d["speech"].__setitem__("cooldown_s", -1)),
            ("knowledge.top_k", lambda d: d["knowledge"].__setitem__("top_k", 0)),
            (
                "knowledge.min_entry_confidence",
                lambda d: d["knowledge"].__setitem__("min_entry_confidence", 1.1),
            ),
            (
                "capture.region",
                lambda d: d["capture"].__setitem__("region", [0, 0, 0, 10]),
            ),
            (
                "speech.allowed_scene_types",
                lambda d: d["speech"].__setitem__("allowed_scene_types", ["dialogue"]),
            ),
            ("trigger.mode", lambda d: d["trigger"].__setitem__("mode", "telepathy")),
            (
                "perception.image_format",
                lambda d: d["perception"].__setitem__("image_format", "webp"),
            ),
            (
                "perception.think",
                lambda d: d["perception"].__setitem__("think", "yes"),
            ),
            (
                "paths.knowledge_base",
                lambda d: d["paths"].__setitem__("knowledge_base", "   "),
            ),
        ]
        for field, mutate in cases:
            with self.subTest(field=field):
                path = write_config_file(self.tmp_path, mutate)
                with self.assertRaisesRegex(ConfigError, field.replace(".", r"\.")):
                    load_config(path)

    def test_missing_file_is_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "找不到配置文件"):
            load_config(self.tmp_path / "missing.yaml")


if __name__ == "__main__":
    unittest.main()
