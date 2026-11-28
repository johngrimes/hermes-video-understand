"""OpenRouter Responses API (`input_video`): request body and response parsing."""

from __future__ import annotations

import json
from dataclasses import dataclass

ENDPOINT = "https://openrouter.ai/api/v1/responses"
DEFAULT_MODEL = "~google/gemini-flash-latest"
PROCESSING_MODES = ("agentic", "static")

# YouTube URLs only work on Google AI Studio; unpinned, routing may pick Vertex and fail.
_YOUTUBE_PROVIDER = {"order": ["Google AI Studio"], "allow_fallbacks": False}
_RAW_EXCERPT = 500


class OpenRouterError(Exception):
    """OpenRouter rejected the request or returned no usable answer."""


@dataclass(frozen=True)
class Analysis:
    text: str
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


def build_request(*, model: str, prompt: str, video_url: str, youtube: bool, processing: str | None = None) -> dict:
    video = {"type": "input_video", "video_url": video_url}
    if processing:
        video["processing"] = processing
    body = {"model": model}
    if youtube:
        body["provider"] = _YOUTUBE_PROVIDER
    body["input"] = [{"role": "user", "content": [{"type": "input_text", "text": prompt}, video]}]
    return body


def parse_response(status: int, raw: str) -> Analysis:
    excerpt = raw[:_RAW_EXCERPT]
    try:
        result = json.loads(raw)
    except ValueError:
        raise OpenRouterError(f"OpenRouter HTTP {status}: {excerpt}") from None
    if not isinstance(result, dict):
        result = {}
    error = result.get("error")
    if not 200 <= status < 300 or error:
        message = error.get("message") if isinstance(error, dict) else None
        raise OpenRouterError(f"OpenRouter HTTP {status}: {message or excerpt}")

    text = "\n".join(
        part["text"]
        for item in result.get("output") or []
        for part in item.get("content") or []
        if part.get("type") == "output_text" and part.get("text")
    )
    if not text:
        raise OpenRouterError(f"Model returned no text: {excerpt}")
    usage = result.get("usage") or {}
    return Analysis(
        text=text,
        model=result.get("model"),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        cost_usd=usage.get("cost"),
    )
