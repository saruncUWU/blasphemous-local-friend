from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import main as main_module
from tests.helpers import TempDirTestCase, make_config


class MainParserTests(unittest.TestCase):
    def test_image_mode_parses(self) -> None:
        args = main_module.build_parser().parse_args(
            ["--image", "shot.png"]
        )
        self.assertEqual(args.image, "shot.png")
        self.assertIsNone(args.duration)

    def test_duration_mode_parses(self) -> None:
        args = main_module.build_parser().parse_args(
            ["--duration", "600", "--trigger", "console"]
        )
        self.assertEqual(args.duration, 600)
        self.assertEqual(args.trigger, "console")

    def test_one_mode_is_required(self) -> None:
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                main_module.build_parser().parse_args([])
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                main_module.build_parser().parse_args(
                    ["--image", "a.png", "--duration", "1"]
                )

    def test_invalid_trigger_choice_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                main_module.build_parser().parse_args(
                    ["--duration", "1", "--trigger", "magic"]
                )


class RealtimeTriggerTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config = make_config(self.tmp_path)
        self.companion = SimpleNamespace(handle_realtime=Mock())

    def test_auto_falls_back_to_console(self) -> None:
        def fake_console_loop(events) -> None:
            events.put("eof")

        with patch.object(
            main_module,
            "_register_hotkey",
            side_effect=main_module.TriggerUnavailable("hotkey blocked"),
        ), patch.object(
            main_module, "_console_input_loop", side_effect=fake_console_loop
        ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(
            io.StringIO()
        ) as stderr:
            code = main_module.run_realtime(
                self.companion, self.config, "auto", 1.0
            )

        self.assertEqual(code, 0)
        self.assertIn("自动回退到控制台触发", stderr.getvalue())
        self.assertIn("[触发]", stdout.getvalue())
        self.companion.handle_realtime.assert_not_called()

    def test_explicit_hotkey_failure_returns_error(self) -> None:
        with patch.object(
            main_module,
            "_register_hotkey",
            side_effect=main_module.TriggerUnavailable("hotkey blocked"),
        ), redirect_stdout(io.StringIO()), redirect_stderr(
            io.StringIO()
        ) as stderr:
            code = main_module.run_realtime(
                self.companion, self.config, "hotkey", 1.0
            )

        self.assertEqual(code, 2)
        self.assertIn("hotkey blocked", stderr.getvalue())

    def test_successful_hotkey_removes_hook_at_end(self) -> None:
        cleanup = Mock()
        with patch.object(
            main_module, "_register_hotkey", return_value=cleanup
        ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(
            io.StringIO()
        ):
            code = main_module.run_realtime(
                self.companion, self.config, "hotkey", 0.01
            )

        self.assertEqual(code, 0)
        cleanup.assert_called_once()
        self.assertIn("[实时]", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
