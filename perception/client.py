"""Layer 1: call the local VLM and degrade to an empty observation on failure."""

from __future__ import annotations

import base64
import io
from typing import Any

import ollama
from PIL import Image

from capture.screenshot import resize_to_max_side
from config import Config
from llm_utils import response_content, response_metrics
from models import Observation, PerceptionResult
from perception.prompt import (
    PERCEPTION_JSON_SCHEMA,
    PERCEPTION_SYSTEM_PROMPT,
    PERCEPTION_USER_PROMPT,
)
from perception.schema import (
    PerceptionSchemaError,
    parse_observation,
)


def encode_image_base64(
    image: Image.Image,
    *,
    max_side: int,
    image_format: str,
    image_quality: int,
) -> str:
    """Resize and encode a frame for the Ollama chat API."""
    prepared = resize_to_max_side(image.convert("RGB"), max_side)
    buffer = io.BytesIO()
    if image_format == "png":
        prepared.save(buffer, format="PNG")
    else:
        prepared.save(buffer, format="JPEG", quality=image_quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class PerceptionClient:
    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client or ollama.Client(
            host=config.ollama.base_url,
            timeout=config.ollama.request_timeout_s,
        )

    def _chat(self, messages: list[dict[str, Any]]) -> Any:
        settings = self.config.perception
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "stream": False,
            "format": PERCEPTION_JSON_SCHEMA,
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

    def observe(self, image: Image.Image) -> PerceptionResult:
        settings = self.config.perception
        encoded = encode_image_base64(
            image,
            max_side=settings.max_image_side,
            image_format=settings.image_format,
            image_quality=settings.image_quality,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PERCEPTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": PERCEPTION_USER_PROMPT,
                "images": [encoded],
            },
        ]

        last_error = ""
        last_raw: str | None = None
        metrics = None
        attempts = 0

        for attempt in range(1, settings.max_attempts + 1):
            attempts = attempt
            try:
                response = self._chat(messages)
            except Exception as exc:  # transport errors are not retried
                return PerceptionResult(
                    ok=False,
                    observation=None,
                    attempts=attempt,
                    error=f"Ollama 视觉调用失败: {exc}",
                    metrics=metrics,
                    raw_output=last_raw,
                )

            last_raw = response_content(response)
            metrics = response_metrics(response)
            try:
                observation: Observation = parse_observation(last_raw)
            except PerceptionSchemaError as exc:
                last_error = str(exc)
                if attempt >= settings.max_attempts:
                    break
                if last_raw:
                    messages.append({"role": "assistant", "content": last_raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"上一次输出未通过校验：{last_error}\n"
                            "请只返回符合 JSON Schema 的 JSON 对象，不要添加解释。"
                        ),
                    }
                )
                continue
            return PerceptionResult(
                ok=True,
                observation=observation,
                attempts=attempt,
                metrics=metrics,
                raw_output=last_raw,
            )

        return PerceptionResult(
            ok=False,
            observation=None,
            attempts=attempts,
            error=last_error or "感知输出未通过校验",
            metrics=metrics,
            raw_output=last_raw,
        )
