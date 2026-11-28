"""Classify and load video sources: YouTube links, direct video URLs and local files.

Pure apart from file and network I/O; Hermes policy (agent cwd, read guard, SSRF-safe
client) is applied by the caller.
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# Video MIME types OpenRouter accepts, keyed by lower-case file extension.
MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/mov",
    ".webm": "video/webm",
}

_YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{6,}")
_YOUTUBE_PATH_KINDS = ("shorts", "live", "embed", "v")


class VideoSourceError(Exception):
    """A source that cannot be turned into video input."""


def is_http_url(source: str) -> bool:
    return re.match(r"https?://", source, re.IGNORECASE) is not None


def youtube_watch_url(source: str) -> str | None:
    """Canonical ``watch?v=`` URL for any YouTube link form, else None."""
    try:
        url = urlsplit(source)
        host = url.hostname
    except ValueError:
        return None
    if url.scheme.lower() not in ("http", "https") or not host:
        return None
    host = re.sub(r"^(www|m|music)\.", "", host)
    segments = url.path.split("/")
    video_id = None
    if host == "youtu.be":
        video_id = segments[1] if len(segments) > 1 else None
    elif host in ("youtube.com", "youtube-nocookie.com") and len(segments) > 1:
        kind = segments[1]
        if kind == "watch":
            video_id = (parse_qs(url.query).get("v") or [None])[0]
        elif kind in _YOUTUBE_PATH_KINDS and len(segments) > 2:
            video_id = segments[2]
    if video_id and _YOUTUBE_ID.fullmatch(video_id):
        return f"https://www.youtube.com/watch?v={video_id}"
    return None


def resolve_local_path(source: str, cwd: Path) -> Path:
    """Absolute, normalised path for ``source``: ``~`` expanded, relative paths joined to ``cwd``."""
    return Path(os.path.normpath(os.path.join(cwd, os.path.expanduser(source))))


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def read_local_video(path: Path) -> str:
    """Base64 data URL for a local video file, typed by its extension."""
    mime = MIME_BY_EXT.get(path.suffix.lower())
    if mime is None:
        raise VideoSourceError(f"Unsupported video extension for {path}; use one of {', '.join(MIME_BY_EXT)}")
    if not path.is_file():
        raise VideoSourceError(f"File not found: {path}")
    return _data_url(path.read_bytes(), mime)


async def download_video(url: str, client) -> str:
    """Download a direct video URL with ``client`` (an ``httpx.AsyncClient``) as a base64 data URL.

    The type comes from a ``video/*`` content type, else the URL's file extension. Anything
    else (a web page that embeds video) is rejected before its body is read.
    """
    async with client.stream("GET", url) as response:
        if not response.is_success:
            raise VideoSourceError(f"Downloading {url} failed: HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower() or None
        if content_type and content_type.startswith("video/"):
            mime = "video/mov" if content_type == "video/quicktime" else content_type
        else:
            mime = MIME_BY_EXT.get(os.path.splitext(urlsplit(url).path)[1].lower())
        if mime is None:
            raise VideoSourceError(
                f"{url} is not a direct video file (content-type {content_type or 'unknown'}). "
                "Only YouTube links are accepted by URL; download other pages' videos first "
                "(e.g. yt-dlp) and pass the file path."
            )
        return _data_url(await response.aread(), mime)
