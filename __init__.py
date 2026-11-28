"""video-understand: ask a video-capable model (Gemini by default, via OpenRouter) about a video.

- YouTube links (watch, shorts, youtu.be, live, embed) are passed by URL and pinned to
  Google AI Studio, the only Gemini provider that accepts YouTube URLs.
- Local files and direct http(s) video links are sent as base64 data URLs, which every
  video-capable provider accepts.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from . import openrouter, source

logger = logging.getLogger(__name__)

TOOL_NAME = "video_understand"

# Responses arrive only once the model has watched the video, and OpenRouter keeps the connection
# alive with whitespace meanwhile, so httpx's per-read timeout never fires. Bound the whole call
# instead, just under Hermes's default tool deadline (420 s), so a slow call is cancelled here
# with a clear error instead of running on, and spending credit, after Hermes gives up.
_OPENROUTER_DEADLINE_S = 400.0
_OPENROUTER_TIMEOUT = httpx.Timeout(_OPENROUTER_DEADLINE_S, connect=30.0)
_DOWNLOAD_TIMEOUT = httpx.Timeout(60.0, connect=15.0)

SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "Ask a video-capable model (Gemini by default, via OpenRouter) a question about a video: "
        "what happens, on-screen text, which game or product it shows, where something happens.\n"
        "`source`: YouTube URL (watch, shorts, youtu.be), direct http(s) video file URL, or local path "
        "(mp4, mpeg, mov, webm). Prefer this tool for YouTube links.\n"
        "Other web pages (TikTok, X, Instagram…) are not video files: download them first (e.g. yt-dlp) "
        "and pass the path.\n"
        "`prompt`: the question; ask for timestamps or on-screen text when needed.\n"
        "`processing`: Gemini only; `agentic` navigates long videos for targeted questions, `static` "
        "samples frames in one pass (faster on short clips).\n"
        "Each call costs OpenRouter credit; the result reports tokens and cost."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": (
                    "YouTube URL, direct video file URL, or local file path (relative to the working directory)"
                ),
            },
            "prompt": {"type": "string", "description": "Question or instruction about the video"},
            "model": {
                "type": "string",
                "description": (
                    "OpenRouter model id with video input (default: the plugin's configured default model, "
                    f"{openrouter.DEFAULT_MODEL} unless changed)"
                ),
            },
            "processing": {
                "type": "string",
                "enum": list(openrouter.PROCESSING_MODES),
                "description": "Gemini video processing mode",
            },
        },
        "required": ["source", "prompt"],
    },
}


def _openrouter_pool_entry(*, select: bool):
    """The OpenRouter credential pool's next entry (``select``) or whether it has any; never raises."""
    try:
        from agent.credential_pool import load_pool

        pool = load_pool("openrouter")
        if not pool.has_credentials():
            return None
        return pool.select() if select else True
    except Exception:
        logger.debug("video-understand: OpenRouter credential pool unavailable", exc_info=True)
        return None


def _env_api_key() -> str:
    from agent.secret_scope import get_secret

    return (get_secret("OPENROUTER_API_KEY") or "").strip()


def resolve_api_key() -> str | None:
    """OpenRouter key the way Hermes's own OpenRouter client finds it: credential pool, then OPENROUTER_API_KEY."""
    entry = _openrouter_pool_entry(select=True)
    key = (entry.runtime_api_key or "").strip() if entry else ""
    return key or _env_api_key() or None


def has_openrouter_credential() -> bool:
    try:
        return bool(_openrouter_pool_entry(select=False) or _env_api_key())
    except Exception:
        logger.debug("video-understand: credential check failed", exc_info=True)
        return False


def _openrouter_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=_OPENROUTER_TIMEOUT)


async def _load_video(src: str) -> str:
    """Data URL for a direct video URL or local file, under Hermes's network and file policies."""
    if source.is_http_url(src):
        from tools.url_safety import create_ssrf_safe_async_client

        async with create_ssrf_safe_async_client(follow_redirects=True, timeout=_DOWNLOAD_TIMEOUT) as client:
            return await source.download_video(src, client)

    from agent.file_safety import raise_if_read_blocked
    from agent.runtime_cwd import resolve_agent_cwd

    path = source.resolve_local_path(src, resolve_agent_cwd())
    raise_if_read_blocked(str(path))
    return await asyncio.to_thread(source.read_local_video, path)


async def _analyse(args: dict, default_model: str) -> dict:
    src = str(args.get("source") or "").strip()
    prompt = str(args.get("prompt") or "").strip()
    processing = args.get("processing") or None
    if not src:
        raise ValueError("`source` is required")
    if not prompt:
        raise ValueError("`prompt` is required")
    if processing is not None and processing not in openrouter.PROCESSING_MODES:
        raise ValueError(f"`processing` must be one of {', '.join(openrouter.PROCESSING_MODES)}")
    model = str(args.get("model") or "").strip() or default_model

    api_key = resolve_api_key()
    if not api_key:
        raise ValueError(
            "No OpenRouter credential configured in Hermes: run `hermes auth add openrouter` or set OPENROUTER_API_KEY"
        )

    youtube = source.youtube_watch_url(src)
    video_url = youtube or await _load_video(src)
    body = openrouter.build_request(
        model=model, prompt=prompt, video_url=video_url, youtube=youtube is not None, processing=processing
    )

    from hermes_cli.version_info import hermes_user_agent

    headers = {"Authorization": f"Bearer {api_key}", "User-Agent": hermes_user_agent()}
    async with _openrouter_client() as client:
        try:
            async with asyncio.timeout(_OPENROUTER_DEADLINE_S):
                response = await client.post(openrouter.ENDPOINT, json=body, headers=headers)
        except (TimeoutError, httpx.ReadTimeout):
            raise TimeoutError(
                f"OpenRouter did not answer within {_OPENROUTER_DEADLINE_S:g} s; "
                "try a shorter clip or a more targeted prompt"
            ) from None
    analysis = openrouter.parse_response(response.status_code, response.text)

    result = {"analysis": analysis.text, "model": analysis.model or model, "source": youtube or src}
    usage = {
        "input_tokens": analysis.input_tokens,
        "output_tokens": analysis.output_tokens,
        "cost_usd": analysis.cost_usd,
    }
    result.update((key, value) for key, value in usage.items() if value is not None)
    return result


async def video_understand(args: dict, *, default_model: str) -> str:
    """Tool handler body: JSON result on success, ``{"error": ...}`` on any failure."""
    from tools.registry import tool_error, tool_result

    try:
        return tool_result(await _analyse(args, default_model))
    except Exception as exc:
        logger.debug("video-understand: call failed", exc_info=True)
        return tool_error(str(exc) or type(exc).__name__)


def register(ctx) -> None:
    async def handle(args: dict, **_context) -> str:
        default_model = str(ctx.get_config("default_model") or "").strip() or openrouter.DEFAULT_MODEL
        return await video_understand(args, default_model=default_model)

    ctx.register_tool(
        name=TOOL_NAME,
        toolset=TOOL_NAME,
        schema=SCHEMA,
        handler=handle,
        check_fn=has_openrouter_credential,
        is_async=True,
        emoji="🎞️",
    )
