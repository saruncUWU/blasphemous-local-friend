"""Layer 2: call the local reasoning model only after the gate allows it."""

from __future__ import annotations

import json
from typing import Any, Sequence

import ollama

from config import Config
from llm_utils import response_content, response_metrics
from models import (
    Observation,
    ReasoningResult,
    RetrievedEntry,
)
from reasoning.prompt import (
    DECISION_JSON_SCHEMA,
    build_messages,
)
from reasoning.validate import (
    CitationError,
    DecisionValidationError,
    parse_decision,
)


class ReasoningClient:
    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client or ollama.Client(
            host=config.ollama.base_url,
            timeout=config.ollama.request_timeout_s,
        )

    def _chat(self, messages: list[dict[str, str]]) -> Any:
        settings = self.config.reasoning
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "stream": False,
            "format": DECISION_JSON_SCHEMA,
            "keep_alive": settings.keep_alive,
            "options": {
                "temperature": settings.temperature,
                "num_ctx": settings.num_ctx,
                "num_predict": settings.num_predict,
            },
        }
        if settings.think is not None:
            kwargs["think"] = settings.think
        return self._client.chat(**kwargs)

    def propose(
        self,
        observation: Observation,
        candidates: Sequence[RetrievedEntry],
    ) -> ReasoningResult:
        settings = self.config.reasoning
        candidate_ids = {item.entry.id for item in candidates}
        messages: list[dict[str, str]] = build_messages(observation, candidates)

        last_error_code = "invalid_llm_output"
        last_error = ""
        last_raw: str | None = None
        metrics = None
        attempts = 0

        for attempt in range(1, settings.max_attempts + 1):
            attempts = attempt
            try:
                response = self._chat(messages)
            except Exception as exc:  # transport errors are not retried
                return ReasoningResult(
                    ok=False,
                    decision=None,
                    attempts=attempt,
                    error_code="llm_failed",
                    error=f"Ollama 推理调用失败: {exc}",
                    metrics=metrics,
                    raw_output=last_raw,
                )

            last_raw = response_content(response)
            metrics = response_metrics(response)
            try:
                decision = parse_decision(last_raw, candidate_ids)
            except CitationError as exc:
                last_error_code = "invalid_citation"
                last_error = str(exc)
            except DecisionValidationError as exc:
                last_error_code = "invalid_llm_output"
                last_error = str(exc)
            else:
                return ReasoningResult(
                    ok=True,
                    decision=decision,
                    attempts=attempt,
                    metrics=metrics,
                    raw_output=last_raw,
                )

            if attempt >= settings.max_attempts:
                break
            if last_raw:
                messages.append({"role": "assistant", "content": last_raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一次输出未通过校验：{last_error}\n"
                        "请只返回合法的 JSON 对象，并严格使用候选 id。"
                        f"候选 id：{', '.join(sorted(candidate_ids))}。"
                    ),
                }
            )

        return ReasoningResult(
            ok=False,
            decision=None,
            attempts=attempts,
            error_code=last_error_code,
            error=last_error or "推理输出未通过校验",
            metrics=metrics,
            raw_output=last_raw,
        )
