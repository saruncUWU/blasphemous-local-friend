"""Summarize local JSONL logs into a Markdown review report."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from config import ConfigError, load_config
from output.console import configure_stdout, reason_label

VALID_ACTIONS = {"speak", "silence"}
VALID_VERDICTS = {"correct", "wrong", "unsure"}

_LATENCY_KEYS = (
    "capture",
    "perception",
    "perception_load",
    "perception_infer",
    "retrieval",
    "reasoning",
    "reasoning_load",
    "reasoning_infer",
    "output",
    "total",
)
_LATENCY_LABELS = {
    "capture": "截图",
    "perception": "视觉阶段总计",
    "perception_load": "视觉模型加载",
    "perception_infer": "视觉模型生成",
    "retrieval": "关键词检索",
    "reasoning": "推理阶段总计",
    "reasoning_load": "推理模型加载",
    "reasoning_infer": "推理模型生成",
    "output": "控制台输出",
    "total": "触发到输出总计",
}
_VERDICT_LABELS = {
    "correct": "正确",
    "wrong": "错误",
    "unsure": "不确定",
}


def read_jsonl_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    if not path.is_file():
        warnings.append(f"日志文件不存在: {path}")
        return records, warnings
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        warnings.append(f"读取日志失败 {path}: {exc}")
        return records, warnings
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            warnings.append(
                f"{path.name}:{line_number} JSON 解析失败: {exc.msg}"
            )
            continue
        if not isinstance(value, dict):
            warnings.append(f"{path.name}:{line_number} 不是 JSON 对象")
            continue
        records.append(value)
    return records, warnings


def collect_records(
    log_dir: Path,
    *,
    date_str: str | None = None,
    include_all: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[Path]]:
    """Read one day, today, or all logs; skip records without a valid action."""
    log_dir = Path(log_dir)
    warnings: list[str] = []
    if include_all:
        files = sorted(
            (path for path in log_dir.glob("*.jsonl") if path.is_file()),
            key=lambda path: path.name,
        )
        if not files:
            warnings.append(f"日志目录里没有 .jsonl 文件: {log_dir}")
    else:
        target_date = date_str or date.today().isoformat()
        files = [log_dir / f"{target_date}.jsonl"]

    raw_records: list[dict[str, Any]] = []
    for path in files:
        records, file_warnings = read_jsonl_file(path)
        raw_records.extend(records)
        warnings.extend(file_warnings)

    valid_records: list[dict[str, Any]] = []
    for record in raw_records:
        decision = record.get("decision")
        if not isinstance(decision, dict) or decision.get("action") not in VALID_ACTIONS:
            warnings.append(
                "跳过缺少合法 decision.action 的记录: "
                f"log_id={record.get('log_id')!r}"
            )
            continue
        valid_records.append(record)

    valid_records.sort(
        key=lambda record: (
            str(record.get("timestamp") or ""),
            str(record.get("log_id") or ""),
        )
    )
    return valid_records, warnings, files


def parse_reviews(
    records: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    reviews: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    for record in records:
        log_id = record.get("log_id")
        verdict = record.get("verdict")
        if not isinstance(log_id, str) or not log_id.strip():
            warnings.append("人工标注缺少有效 log_id，已跳过")
            continue
        if verdict not in VALID_VERDICTS:
            warnings.append(
                f"人工标注 {log_id!r} 的 verdict 无效: {verdict!r}"
            )
            continue
        note = record.get("note", "")
        if not isinstance(note, str):
            note = str(note)
        reviews[log_id] = {"verdict": verdict, "note": note}
    return reviews, warnings


def load_reviews(
    path: Path,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    if not path.is_file():
        return {}, []
    records, warnings = read_jsonl_file(path)
    parsed, parse_warnings = parse_reviews(records)
    return parsed, warnings + parse_warnings


def percentile(values: Sequence[float], percentile_value: float) -> float | None:
    """Nearest-rank percentile (ceil(p/100 * n)-th smallest)."""
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    rank = max(1, math.ceil(percentile_value / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(
    records: Sequence[dict[str, Any]],
    reviews: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    reviews = reviews or {}
    speak_count = 0
    silence_count = 0
    silence_reasons: Counter[str] = Counter()
    citations: Counter[str] = Counter()
    latency_values: dict[str, list[float]] = {
        key: [] for key in _LATENCY_KEYS
    }
    reviewed = correct = wrong = unsure = 0

    for record in records:
        decision = record.get("decision") or {}
        action = decision.get("action")
        if action == "speak":
            speak_count += 1
            for entry_id in decision.get("cited_entry_ids") or []:
                citations[str(entry_id)] += 1
        elif action == "silence":
            silence_count += 1
            silence_reasons[str(decision.get("reason") or "unknown")] += 1
        else:
            continue

        timings = record.get("timings_ms") or {}
        for key in _LATENCY_KEYS:
            value = timings.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                latency_values[key].append(float(value))

        review = reviews.get(str(record.get("log_id") or ""))
        if review is not None:
            reviewed += 1
            verdict = review.get("verdict")
            if verdict == "correct":
                correct += 1
            elif verdict == "wrong":
                wrong += 1
            elif verdict == "unsure":
                unsure += 1

    trigger_count = speak_count + silence_count
    latency = {}
    for key in _LATENCY_KEYS:
        values = latency_values[key]
        latency[key] = {
            "n": len(values),
            "avg_ms": round(sum(values) / len(values), 2) if values else None,
            "p95_ms": percentile(values, 95),
        }

    return {
        "trigger_count": trigger_count,
        "speak_count": speak_count,
        "silence_count": silence_count,
        "silence_reasons": sorted(
            silence_reasons.items(), key=lambda item: (-item[1], item[0])
        ),
        "citations": sorted(
            citations.items(), key=lambda item: (-item[1], item[0])
        ),
        "latency": latency,
        "review": {
            "reviewed": reviewed,
            "correct": correct,
            "wrong": wrong,
            "unsure": unsure,
            "unreviewed": trigger_count - reviewed,
        },
    }


def _cell(value: Any) -> str:
    if value is None or value == "":
        return "—"
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text


def _fmt_ms(value: float | None) -> str:
    return "—" if value is None else f"{float(value):.1f}"


def _reason_text(reason: str) -> str:
    label = reason_label(reason)
    if label == reason:
        return reason
    return f"{label}（{reason}）"


def render_report(
    *,
    scope_label: str,
    records: Sequence[dict[str, Any]],
    stats: dict[str, Any],
    reviews: dict[str, dict[str, str]],
    warnings: Sequence[str] = (),
) -> str:
    ordered_records = sorted(
        records,
        key=lambda record: (
            str(record.get("timestamp") or ""),
            str(record.get("log_id") or ""),
        ),
    )
    review_stats = stats["review"]
    lines = [
        "# 游玩日志评估报告",
        "",
        f"- 范围：{scope_label}",
        f"- 触发次数：{stats['trigger_count']}",
        f"- 解说（speak）：{stats['speak_count']}",
        f"- 沉默（silence）：{stats['silence_count']}",
        "",
        "## 沉默原因",
        "",
    ]
    if stats["silence_reasons"]:
        lines += ["| 原因 | 次数 |", "|---|---:|"]
        for reason, count in stats["silence_reasons"]:
            lines.append(f"| {_cell(_reason_text(reason))} | {count} |")
    else:
        lines.append("暂无沉默记录。")
    lines += ["", "## 引用条目", ""]
    if stats["citations"]:
        lines += ["| entry id | 次数 |", "|---|---:|"]
        for entry_id, count in stats["citations"]:
            lines.append(f"| {_cell(entry_id)} | {count} |")
    else:
        lines.append("暂无解说引用。")

    lines += [
        "",
        "## 延迟",
        "",
        "P95 使用最近秩法；各阶段的样本数可能不同（未运行的阶段不计入）。",
        "",
        "| 阶段 | 样本数 | 平均 ms | P95 ms |",
        "|---|---:|---:|---:|",
    ]
    for key in _LATENCY_KEYS:
        entry = stats["latency"][key]
        lines.append(
            f"| {_LATENCY_LABELS[key]} | {entry['n']} | "
            f"{_fmt_ms(entry['avg_ms'])} | {_fmt_ms(entry['p95_ms'])} |"
        )

    lines += [
        "",
        "## 人工标注",
        "",
        f"- 已标注：{review_stats['reviewed']} / {stats['trigger_count']}",
        f"- 正确：{review_stats['correct']}",
        f"- 错误：{review_stats['wrong']}",
        f"- 不确定：{review_stats['unsure']}",
        f"- 未标注：{review_stats['unreviewed']}",
        "",
        "逐次记录：",
        "",
        "| 时间 | log_id | 结果 | 原因 | 引用 | 总耗时 ms | 人工标注 | 备注 |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for record in ordered_records:
        decision = record.get("decision") or {}
        review = reviews.get(str(record.get("log_id") or ""))
        if decision.get("action") == "speak":
            result_label = "解说"
            reason_value = "—"
        else:
            result_label = "沉默"
            reason_value = _reason_text(str(decision.get("reason") or "unknown"))
        cited = ", ".join(decision.get("cited_entry_ids") or [])
        total_ms = (record.get("timings_ms") or {}).get("total")
        review_label = (
            _VERDICT_LABELS.get(review.get("verdict"), "待标注")
            if review is not None
            else "待标注"
        )
        note = review.get("note", "") if review is not None else ""
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(record.get("timestamp")),
                    _cell(record.get("log_id")),
                    result_label,
                    _cell(reason_value),
                    _cell(cited),
                    _fmt_ms(total_ms) if isinstance(total_ms, (int, float)) else "—",
                    review_label,
                    _cell(note),
                ]
            )
            + " |"
        )
    if not ordered_records:
        lines.append("| — | — | — | — | — | — | — | — |")

    if warnings:
        lines += ["", "## 解析警告", ""]
        lines += [f"- {_cell(warning)}" for warning in warnings]

    lines += [
        "",
        "> 人工标注可按 `log_id` 写入 reviews.jsonl："
        '`{"log_id": "...", "verdict": "correct|wrong|unsure", "note": "..."}`。',
        "",
    ]
    return "\n".join(lines)


def _valid_date(value: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("日期必须是 YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise argparse.ArgumentTypeError("日期必须是 YYYY-MM-DD")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="汇总本地 JSONL 日志，生成 Markdown 评估报告"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="配置文件路径（默认 config.yaml）",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--date",
        type=_valid_date,
        help="只读取 YYYY-MM-DD 的日志；不填时默认今天",
    )
    scope.add_argument(
        "--all",
        action="store_true",
        help="读取日志目录下全部 .jsonl",
    )
    parser.add_argument("--logs", help="覆盖日志目录")
    parser.add_argument("--reviews", help="覆盖人工标注 JSONL 路径")
    parser.add_argument("--out", help="Markdown 报告输出路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2

    log_dir = (
        Path(args.logs).expanduser().resolve()
        if args.logs
        else config.paths.logs
    )
    if args.all:
        date_str = None
        scope_label = "全部日志"
        file_stem = "all"
    else:
        date_str = args.date or date.today().isoformat()
        scope_label = date_str
        file_stem = date_str

    records, warnings, _ = collect_records(
        log_dir,
        date_str=date_str,
        include_all=args.all,
    )
    reviews_path = (
        Path(args.reviews).expanduser().resolve()
        if args.reviews
        else config.paths.reviews
    )
    reviews, review_warnings = load_reviews(reviews_path)
    warnings.extend(review_warnings)

    stats = summarize(records, reviews)
    report = render_report(
        scope_label=scope_label,
        records=records,
        stats=stats,
        reviews=reviews,
        warnings=warnings,
    )
    output_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else config.paths.reports / f"{file_stem}.md"
    )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    except OSError as exc:
        print(f"写报告失败: {exc}", file=sys.stderr)
        return 2

    print(f"报告已生成: {output_path}")
    print(
        f"触发 {stats['trigger_count']} 次，"
        f"speak {stats['speak_count']}，"
        f"silence {stats['silence_count']}。"
    )
    for warning in warnings:
        print(f"[警告] {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
