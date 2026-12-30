"""Orchestrate capture → perception → retrieval → gate → reasoning → output."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from capture.change import frame_change_score
from capture.foreground import get_foreground_window_title, title_matches
from capture.screenshot import CaptureError, capture_screen, load_image, save_image
from config import Config
from knowledge.loader import load_knowledge_base
from knowledge.retriever import (
    query_parts_from_observation,
    query_text_from_parts,
    retrieve,
)
from models import (
    Decision,
    KBEntry,
    PerceptionResult,
    ReasoningResult,
    silence_decision,
)
from output.console import present
from output.jsonl_logger import JsonlLogger, new_log_id
from perception.client import PerceptionClient
from reasoning.cache import JsonFileCache, make_cache_key
from reasoning.client import ReasoningClient
from reasoning.policy import (
    evaluate_gate,
    scene_silence_reason,
    select_llm_candidates,
)
from reasoning.prompt import REASONING_PROMPT_VERSION
from reasoning.validate import (
    CitationError,
    DecisionValidationError,
    validate_decision,
)

_TIMING_KEYS = (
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
_TOTAL_STAGES = ("capture", "perception", "retrieval", "reasoning", "output")


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _empty_timings() -> dict[str, float | None]:
    return {key: None for key in _TIMING_KEYS}


def _total_ms(timings: dict[str, float | None]) -> float:
    total = 0.0
    for key in _TOTAL_STAGES:
        value = timings.get(key)
        if isinstance(value, (int, float)):
            total += float(value)
    return round(total, 2)


class Companion:
    def __init__(
        self,
        config: Config,
        *,
        entries: list[KBEntry] | None = None,
        perception: Any | None = None,
        reasoning: Any | None = None,
        logger: Any | None = None,
        cache: Any | None = None,
        capture_screen_fn: Callable[..., Image.Image] | None = None,
        load_image_fn: Callable[[str | Path], Image.Image] | None = None,
        get_foreground_title_fn: Callable[[], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.entries = (
            entries
            if entries is not None
            else load_knowledge_base(config.paths.knowledge_base)
        )
        self.perception = (
            perception if perception is not None else PerceptionClient(config)
        )
        self.reasoning = (
            reasoning if reasoning is not None else ReasoningClient(config)
        )
        self.logger = logger if logger is not None else JsonlLogger(config.paths.logs)
        if cache is not None:
            self.cache = cache
        elif config.cache.enabled:
            self.cache = JsonFileCache(config.paths.cache)
        else:
            self.cache = None
        self._capture_screen = capture_screen_fn or capture_screen
        self._load_image = load_image_fn or load_image
        self._get_foreground_title = (
            get_foreground_title_fn or get_foreground_window_title
        )
        self._clock = clock

        self._spoken_entry_ids: set[str] = set()
        self._last_spoken_at: float | None = None
        self._previous_frame: Image.Image | None = None

    # ------------------------------------------------------------------ input
    def handle_offline(self, image_path: str | Path) -> dict[str, Any]:
        path = Path(image_path)
        log_id = new_log_id()
        timestamp = datetime.now().astimezone()
        start = time.perf_counter()
        image = self._load_image(path)
        capture_ms = _elapsed_ms(start)
        return self._run(
            image,
            log_id=log_id,
            timestamp=timestamp,
            mode="offline",
            trigger="image",
            capture_ms=capture_ms,
            image_path=self._display_path(path),
            foreground={"checked": False, "ok": None, "title": None},
            frame_change_score=None,
        )

    def handle_realtime(self, trigger: str = "hotkey") -> dict[str, Any]:
        log_id = new_log_id()
        timestamp = datetime.now().astimezone()
        start = time.perf_counter()
        warnings: list[str] = []

        try:
            foreground_title = self._get_foreground_title()
        except Exception as exc:
            return self._finish_early_silence(
                log_id=log_id,
                timestamp=timestamp,
                trigger=trigger,
                capture_ms=_elapsed_ms(start),
                foreground={"checked": True, "ok": False, "title": None},
                reason="game_not_foreground",
                warnings=[f"读取前台窗口失败: {exc}"],
            )

        if not title_matches(
            foreground_title, self.config.capture.game_window_title
        ):
            return self._finish_early_silence(
                log_id=log_id,
                timestamp=timestamp,
                trigger=trigger,
                capture_ms=_elapsed_ms(start),
                foreground={
                    "checked": True,
                    "ok": False,
                    "title": foreground_title,
                },
                reason="game_not_foreground",
            )

        try:
            image = self._capture_screen(
                self.config.capture.monitor, self.config.capture.region
            )
        except CaptureError as exc:
            return self._finish_early_silence(
                log_id=log_id,
                timestamp=timestamp,
                trigger=trigger,
                capture_ms=_elapsed_ms(start),
                foreground={
                    "checked": True,
                    "ok": True,
                    "title": foreground_title,
                },
                reason="capture_failed",
                error={"stage": "capture", "message": str(exc)},
            )

        change_score: float | None = None
        if self._previous_frame is not None:
            try:
                change_score = frame_change_score(self._previous_frame, image)
            except Exception as exc:
                warnings.append(f"变化检测失败: {exc}")
        self._previous_frame = image

        image_path: str | None = None
        if self.config.capture.save_screenshots:
            filename = (
                f"{timestamp.strftime('%Y%m%d-%H%M%S')}-{log_id}.png"
            )
            try:
                saved = save_image(image, self.config.paths.screenshots / filename)
            except CaptureError as exc:
                warnings.append(str(exc))
            else:
                image_path = self._display_path(saved)

        return self._run(
            image,
            log_id=log_id,
            timestamp=timestamp,
            mode="realtime",
            trigger=trigger,
            capture_ms=_elapsed_ms(start),
            image_path=image_path,
            foreground={
                "checked": True,
                "ok": True,
                "title": foreground_title,
            },
            frame_change_score=change_score,
            warnings=warnings,
        )

    # --------------------------------------------------------------- pipeline
    def _run(
        self,
        image: Image.Image,
        *,
        log_id: str,
        timestamp: datetime,
        mode: str,
        trigger: str,
        capture_ms: float,
        image_path: str | None,
        foreground: dict[str, Any],
        frame_change_score: float | None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        record = self._base_record(
            log_id=log_id,
            timestamp=timestamp,
            mode=mode,
            trigger=trigger,
            capture_ms=capture_ms,
            image_path=image_path,
            foreground=foreground,
            frame_change_score=frame_change_score,
        )
        record["warnings"].extend(warnings or [])

        perception_start = time.perf_counter()
        try:
            perception = self.perception.observe(image)
        except Exception as exc:
            perception = PerceptionResult(
                ok=False,
                observation=None,
                attempts=0,
                error=f"视觉调用异常: {exc}",
            )
        record["timings_ms"]["perception"] = _elapsed_ms(perception_start)

        observation = perception.observation if perception.ok else None
        record["perception"] = {
            "attempted": True,
            "ok": bool(perception.ok),
            "error": perception.error,
            "attempts": int(perception.attempts),
            "observation": (
                observation.to_dict() if observation is not None else None
            ),
            "raw": self._raw_for_log(perception.raw_output),
        }
        if perception.metrics is not None:
            record["timings_ms"]["perception_load"] = perception.metrics.load_ms
            record["timings_ms"]["perception_infer"] = perception.metrics.eval_ms

        if not perception.ok or observation is None:
            record["gate"] = {"allowed": False, "reason": "perception_failed"}
            record["error"] = {
                "stage": "perception",
                "message": perception.error or "感知结果为空",
            }
            return self._finish_record(
                record, silence_decision("perception_failed")
            )

        scene_reason = scene_silence_reason(
            observation.scene_type, self.config.speech.allowed_scene_types
        )
        if scene_reason is not None:
            record["gate"] = {"allowed": False, "reason": scene_reason}
            return self._finish_record(
                record, silence_decision(scene_reason)
            )

        query_parts = query_parts_from_observation(observation)
        retrieval_start = time.perf_counter()
        retrieved = retrieve(
            self.entries,
            query_parts,
            top_k=self.config.knowledge.top_k,
        )
        gate = evaluate_gate(
            retrieved,
            spoken_entry_ids=self._spoken_entry_ids,
            last_spoken_at=self._last_spoken_at,
            now=self._clock(),
            cooldown_s=self.config.speech.cooldown_s,
            min_score=self.config.knowledge.min_score,
            min_margin=self.config.knowledge.min_margin,
            min_entry_confidence=self.config.knowledge.min_entry_confidence,
        )
        record["timings_ms"]["retrieval"] = _elapsed_ms(retrieval_start)
        record["retrieval"] = {
            "query": query_text_from_parts(query_parts),
            "candidates": [item.to_log_dict() for item in retrieved],
        }
        record["gate"] = {"allowed": gate.allowed, "reason": gate.reason}

        if not gate.allowed:
            return self._finish_record(
                record, silence_decision(gate.reason or "no_kb_match")
            )

        candidates = select_llm_candidates(
            retrieved,
            spoken_entry_ids=self._spoken_entry_ids,
            min_score=self.config.knowledge.min_score,
            min_entry_confidence=self.config.knowledge.min_entry_confidence,
        )
        if not candidates:
            record["gate"] = {"allowed": False, "reason": "no_kb_match"}
            return self._finish_record(
                record, silence_decision("no_kb_match")
            )

        candidate_ids = {item.entry.id for item in candidates}
        cache_key: str | None = None
        decision: Decision | None = None

        if self.cache is not None:
            cache_key = make_cache_key(
                candidates[0].entry,
                candidates,
                REASONING_PROMPT_VERSION,
            )
            try:
                cached = self.cache.get(cache_key)
            except Exception as exc:
                record["warnings"].append(f"缓存读取失败: {exc}")
                cached = None
            if cached is not None:
                try:
                    cached_decision = validate_decision(cached, candidate_ids)
                except DecisionValidationError as exc:
                    record["warnings"].append(f"缓存内容无效，已忽略: {exc}")
                else:
                    if cached_decision.action == "speak":
                        cached_decision.origin = "cache"
                        cached_decision.reason = None
                        decision = cached_decision

        if decision is None:
            reasoning_start = time.perf_counter()
            try:
                reasoning_result = self.reasoning.propose(
                    observation, candidates
                )
            except Exception as exc:
                reasoning_result = ReasoningResult(
                    ok=False,
                    decision=None,
                    attempts=0,
                    error_code="llm_failed",
                    error=f"推理调用异常: {exc}",
                )
            record["timings_ms"]["reasoning"] = _elapsed_ms(reasoning_start)
            record["reasoning"] = {
                "called": True,
                "ok": bool(reasoning_result.ok),
                "error_code": reasoning_result.error_code,
                "error": reasoning_result.error,
                "attempts": int(reasoning_result.attempts),
                "raw": self._raw_for_log(reasoning_result.raw_output),
            }
            if reasoning_result.metrics is not None:
                record["timings_ms"]["reasoning_load"] = (
                    reasoning_result.metrics.load_ms
                )
                record["timings_ms"]["reasoning_infer"] = (
                    reasoning_result.metrics.eval_ms
                )

            if not reasoning_result.ok or reasoning_result.decision is None:
                reason = reasoning_result.error_code or "invalid_llm_output"
                record["error"] = {
                    "stage": "reasoning",
                    "message": reasoning_result.error or reason,
                }
                decision = silence_decision(reason, origin="llm")
            else:
                try:
                    decision = validate_decision(
                        reasoning_result.decision.to_llm_dict(),
                        candidate_ids,
                    )
                except DecisionValidationError as exc:
                    reason = (
                        "invalid_citation"
                        if isinstance(exc, CitationError)
                        else "invalid_llm_output"
                    )
                    record["error"] = {
                        "stage": "reasoning",
                        "message": str(exc),
                    }
                    decision = silence_decision(reason, origin="llm")
                else:
                    decision.origin = "llm"
                    decision.reason = (
                        "llm_silence"
                        if decision.action == "silence"
                        else None
                    )

        if decision.action == "speak":
            self._spoken_entry_ids.update(decision.cited_entry_ids)
            self._last_spoken_at = self._clock()
            if (
                self.cache is not None
                and cache_key is not None
                and decision.origin == "llm"
            ):
                try:
                    self.cache.put(cache_key, decision.to_llm_dict())
                except Exception as exc:
                    record["warnings"].append(f"缓存写入失败: {exc}")

        return self._finish_record(record, decision)

    # ---------------------------------------------------------------- helpers
    def _base_record(
        self,
        *,
        log_id: str,
        timestamp: datetime,
        mode: str,
        trigger: str,
        capture_ms: float,
        image_path: str | None,
        foreground: dict[str, Any],
        frame_change_score: float | None,
    ) -> dict[str, Any]:
        timings = _empty_timings()
        timings["capture"] = round(capture_ms, 2)
        return {
            "schema_version": self.config.schema_version,
            "log_id": log_id,
            "timestamp": timestamp.isoformat(timespec="seconds"),
            "mode": mode,
            "trigger": trigger,
            "models": {
                "perception": self.config.perception.model,
                "reasoning": self.config.reasoning.model,
            },
            "image_path": image_path,
            "foreground": foreground,
            "frame_change_score": (
                round(frame_change_score, 4)
                if frame_change_score is not None
                else None
            ),
            "perception": {
                "attempted": False,
                "ok": None,
                "error": None,
                "attempts": 0,
                "observation": None,
                "raw": None,
            },
            "retrieval": {"query": None, "candidates": []},
            "gate": {"allowed": False, "reason": None},
            "reasoning": {
                "called": False,
                "ok": None,
                "error_code": None,
                "error": None,
                "attempts": 0,
                "raw": None,
            },
            "decision": {
                "action": "silence",
                "text": "",
                "cited_entry_ids": [],
                "confidence": 0.0,
                "reason": None,
                "origin": "policy",
            },
            "timings_ms": timings,
            "warnings": [],
            "error": None,
        }

    def _finish_early_silence(
        self,
        *,
        log_id: str,
        timestamp: datetime,
        trigger: str,
        capture_ms: float,
        foreground: dict[str, Any],
        reason: str,
        error: dict[str, str] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        record = self._base_record(
            log_id=log_id,
            timestamp=timestamp,
            mode="realtime",
            trigger=trigger,
            capture_ms=capture_ms,
            image_path=None,
            foreground=foreground,
            frame_change_score=None,
        )
        record["gate"] = {"allowed": False, "reason": reason}
        record["warnings"].extend(warnings or [])
        record["error"] = error
        return self._finish_record(record, silence_decision(reason))

    def _raw_for_log(self, text: str | None) -> str | None:
        if not self.config.logging.save_raw or text is None:
            return None
        limit = self.config.logging.raw_max_chars
        if limit <= 0:
            return None
        if len(text) <= limit:
            return text
        return text[:limit] + "\n...[truncated]"

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.config.root).as_posix()
        except ValueError:
            return str(path)

    def _finish_record(
        self,
        record: dict[str, Any],
        decision: Decision,
    ) -> dict[str, Any]:
        record["decision"] = decision.to_log_dict()
        output_start = time.perf_counter()
        try:
            present(record)
        except Exception as exc:
            print(f"[warn] 控制台输出失败: {exc}", file=sys.stderr)
        record["timings_ms"]["output"] = _elapsed_ms(output_start)
        record["timings_ms"]["total"] = _total_ms(record["timings_ms"])
        try:
            self.logger.write(record)
        except Exception as exc:
            print(f"[warn] 写日志失败: {exc}", file=sys.stderr)
        return record
