from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import evaluate
from tests.helpers import TempDirTestCase, make_config


def _record(
    log_id: str,
    action: str,
    *,
    reason: str | None = None,
    cited: list[str] | None = None,
    timings: dict | None = None,
    timestamp: str = "2026-12-25T10:00:00+08:00",
    text: str = "测试解说",
) -> dict:
    return {
        "log_id": log_id,
        "timestamp": timestamp,
        "decision": {
            "action": action,
            "text": text,
            "cited_entry_ids": cited or [],
            "confidence": 0.8,
            "reason": reason,
            "origin": "llm",
        },
        "timings_ms": timings or {},
    }


def _write_lines(path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class EvaluateTests(TempDirTestCase):
    def test_read_jsonl_skips_blank_bad_and_non_object_lines(self) -> None:
        path = self.tmp_path / "log.jsonl"
        valid = _record("id-1", "speak", cited=["entry-a"])
        _write_lines(
            path,
            [
                json.dumps(valid, ensure_ascii=False),
                "",
                "{broken",
                "[1, 2]",
            ],
        )
        records, warnings = evaluate.read_jsonl_file(path)
        self.assertEqual(records, [valid])
        self.assertEqual(len(warnings), 2)

    def test_collect_records_filters_actions_and_sorts(self) -> None:
        log_dir = self.tmp_path / "logs"
        early = _record(
            "id-2",
            "speak",
            timestamp="2026-12-25T10:00:00+08:00",
        )
        late = _record(
            "id-1",
            "silence",
            reason="no_kb_match",
            timestamp="2026-12-25T10:05:00+08:00",
        )
        bad = {"log_id": "bad", "decision": {"action": "shout"}}
        _write_lines(
            log_dir / "2026-12-25.jsonl",
            [
                json.dumps(early, ensure_ascii=False),
                json.dumps(bad, ensure_ascii=False),
                json.dumps(late, ensure_ascii=False),
            ],
        )

        records, warnings, files = evaluate.collect_records(
            log_dir, date_str="2026-12-25"
        )

        self.assertEqual([record["log_id"] for record in records], ["id-2", "id-1"])
        self.assertEqual([path.name for path in files], ["2026-12-25.jsonl"])
        self.assertTrue(any("decision.action" in warning for warning in warnings))

    def test_collect_records_all_merges_files(self) -> None:
        log_dir = self.tmp_path / "logs"
        _write_lines(
            log_dir / "2026-12-24.jsonl",
            [json.dumps(_record("old", "speak"), ensure_ascii=False)],
        )
        _write_lines(
            log_dir / "2026-12-25.jsonl",
            [json.dumps(_record("new", "speak"), ensure_ascii=False)],
        )

        records, warnings, files = evaluate.collect_records(
            log_dir, include_all=True
        )

        self.assertEqual({record["log_id"] for record in records}, {"old", "new"})
        self.assertEqual(len(files), 2)
        self.assertEqual(warnings, [])

    def test_load_reviews(self) -> None:
        path = self.tmp_path / "reviews.jsonl"
        _write_lines(
            path,
            [
                json.dumps(
                    {"log_id": "id-1", "verdict": "correct", "note": "好"},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {"log_id": "id-2", "verdict": "maybe"},
                    ensure_ascii=False,
                ),
                json.dumps({"log_id": "", "verdict": "wrong"}),
            ],
        )

        reviews, warnings = evaluate.load_reviews(path)

        self.assertEqual(
            reviews,
            {"id-1": {"verdict": "correct", "note": "好"}},
        )
        self.assertEqual(len(warnings), 2)

    def test_percentile_nearest_rank(self) -> None:
        self.assertEqual(evaluate.percentile(list(range(1, 101)), 95), 95)
        self.assertEqual(evaluate.percentile([1, 2], 95), 2)
        self.assertEqual(evaluate.percentile([5], 0), 5)
        self.assertIsNone(evaluate.percentile([], 95))
        with self.assertRaises(ValueError):
            evaluate.percentile([1, 2], 101)

    def test_summarize_counts_latency_citations_and_reviews(self) -> None:
        speak_one = _record(
            "log-1",
            "speak",
            cited=["entry-a", "entry-b"],
            timings={
                "capture": 10,
                "perception": 50,
                "perception_load": 40,
                "retrieval": 1,
                "reasoning": 35,
                "reasoning_load": 30,
                "output": 4,
                "total": 100,
            },
        )
        silence_one = _record(
            "log-2",
            "silence",
            reason="no_kb_match",
            timings={
                "capture": 5,
                "perception": 30,
                "retrieval": 0.2,
                "output": 1,
                "total": 40,
            },
        )
        speak_two = _record(
            "log-3",
            "speak",
            cited=["entry-a"],
            timings={
                "capture": 20,
                "perception": 60,
                "retrieval": 2,
                "reasoning": 70,
                "output": 8,
                "total": 160,
            },
        )
        reviews = {
            "log-1": {"verdict": "correct", "note": ""},
            "log-2": {"verdict": "wrong", "note": "不该说"},
        }

        stats = evaluate.summarize(
            [speak_one, silence_one, speak_two], reviews
        )

        self.assertEqual(stats["trigger_count"], 3)
        self.assertEqual(stats["speak_count"], 2)
        self.assertEqual(stats["silence_count"], 1)
        self.assertEqual(stats["silence_reasons"], [("no_kb_match", 1)])
        self.assertEqual(
            stats["citations"],
            [("entry-a", 2), ("entry-b", 1)],
        )
        self.assertEqual(stats["latency"]["total"]["n"], 3)
        self.assertEqual(stats["latency"]["total"]["avg_ms"], 100.0)
        self.assertEqual(stats["latency"]["total"]["p95_ms"], 160.0)
        self.assertEqual(stats["latency"]["perception"]["avg_ms"], 46.67)
        self.assertEqual(stats["latency"]["reasoning"]["n"], 2)
        self.assertEqual(stats["latency"]["reasoning"]["avg_ms"], 52.5)
        self.assertEqual(stats["latency"]["reasoning"]["p95_ms"], 70.0)
        self.assertEqual(stats["latency"]["retrieval"]["n"], 3)
        self.assertEqual(
            stats["review"],
            {
                "reviewed": 2,
                "correct": 1,
                "wrong": 1,
                "unsure": 0,
                "unreviewed": 1,
            },
        )

    def test_render_report_has_counts_latency_and_review_columns(self) -> None:
        records = [
            _record("log-1", "speak", cited=["entry-a"]),
            _record("log-2", "silence", reason="no_kb_match"),
        ]
        reviews = {
            "log-1": {"verdict": "correct", "note": "含|竖线"}
        }
        stats = evaluate.summarize(records, reviews)

        report = evaluate.render_report(
            scope_label="2026-12-25",
            records=records,
            stats=stats,
            reviews=reviews,
            warnings=["bad line"],
        )

        self.assertIn("# 游玩日志评估报告", report)
        self.assertIn("没有可靠的知识库匹配（no_kb_match）", report)
        self.assertIn("## 延迟", report)
        self.assertIn("P95 使用最近秩法", report)
        self.assertIn("已标注：1 / 2", report)
        self.assertIn("未标注：1", report)
        self.assertIn("正确", report)
        self.assertIn("待标注", report)
        self.assertIn("含\\|竖线", report)
        self.assertIn("entry-a", report)
        self.assertIn("bad line", report)
        self.assertIn("reviews.jsonl", report)

    def test_cli_generates_markdown_report(self) -> None:
        config = make_config(self.tmp_path)
        _write_lines(
            config.paths.logs / "2026-12-25.jsonl",
            [
                json.dumps(
                    _record(
                        "log-1",
                        "speak",
                        cited=["entry-a"],
                        timings={"total": 123.4},
                    ),
                    ensure_ascii=False,
                )
            ],
        )
        review_path = config.paths.reviews
        _write_lines(
            review_path,
            [json.dumps({"log_id": "log-1", "verdict": "correct"})],
        )
        out_path = self.tmp_path / "report.md"

        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(
            io.StringIO()
        ) as stderr:
            code = evaluate.main(
                [
                    "--config",
                    str(self.tmp_path / "config.yaml"),
                    "--date",
                    "2026-12-25",
                    "--out",
                    str(out_path),
                ]
            )

        self.assertEqual(code, 0)
        self.assertIn("报告已生成", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        report = out_path.read_text(encoding="utf-8")
        self.assertIn("触发次数：1", report)
        self.assertIn("解说（speak）：1", report)
        self.assertIn("正确", report)
        self.assertIn("entry-a", report)


if __name__ == "__main__":
    unittest.main()
