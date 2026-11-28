import asyncio
import os
from pathlib import Path

import httpx
import pytest
from video_understand.source import (
    VideoSourceError,
    download_video,
    read_local_video,
    resolve_local_path,
    youtube_watch_url,
)

WATCH = "https://www.youtube.com/watch?v=eaWC48jjTFY"


@pytest.mark.parametrize(
    "url",
    [
        "https://youtube.com/shorts/eaWC48jjTFY?si=9JMTEYLm8tnBoy_i",
        "https://www.youtube.com/watch?v=eaWC48jjTFY&t=42s",
        "https://m.youtube.com/watch?v=eaWC48jjTFY",
        "https://music.youtube.com/watch?v=eaWC48jjTFY",
        "https://youtu.be/eaWC48jjTFY?si=abc",
        "https://www.youtube.com/live/eaWC48jjTFY",
        "https://www.youtube.com/embed/eaWC48jjTFY",
        "https://www.youtube-nocookie.com/embed/eaWC48jjTFY",
        "https://WWW.YouTube.com/watch?v=eaWC48jjTFY",
    ],
)
def test_youtube_links_normalize_to_watch_url(url):
    assert youtube_watch_url(url) == WATCH


@pytest.mark.parametrize(
    "source",
    [
        "https://www.youtube.com/@somechannel",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=abc",
        "https://www.youtube.com/watch?v=eaWC48jjTFY%C3%A9",
        "https://notyoutube.com/watch?v=eaWC48jjTFY",
        "https://example.com/clip.mp4",
        "youtube.com/watch?v=eaWC48jjTFY",
        "./clip.mp4",
        "http://[::1",
    ],
)
def test_non_youtube_sources_are_rejected(source):
    assert youtube_watch_url(source) is None


def test_relative_paths_resolve_from_cwd(tmp_path):
    assert resolve_local_path("videos/../clip.mp4", tmp_path) == tmp_path / "clip.mp4"


def test_absolute_paths_ignore_cwd(tmp_path):
    assert resolve_local_path("/srv/clip.mp4", tmp_path) == Path("/srv/clip.mp4")


def test_home_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_local_path("~/clip.mp4", Path("/elsewhere")) == tmp_path / "clip.mp4"


def test_local_file_is_encoded_with_its_extension_mime_type(tmp_path):
    video = tmp_path / "clip.MOV"
    video.write_bytes(b"abc")
    assert read_local_video(video) == "data:video/mov;base64,YWJj"


def test_unsupported_extension_is_rejected(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"abc")
    with pytest.raises(VideoSourceError, match="Unsupported video extension"):
        read_local_video(notes)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(VideoSourceError, match="File not found"):
        read_local_video(tmp_path / "missing.mp4")


def test_directory_is_not_a_video_file(tmp_path):
    folder = tmp_path / "folder.mp4"
    folder.mkdir()
    with pytest.raises(VideoSourceError, match="File not found"):
        read_local_video(folder)


def _download(url, handler):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await download_video(url, client)

    return asyncio.run(run())


def test_download_uses_video_content_type():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "video/webm; charset=binary"}, content=b"abc")

    assert _download("https://cdn.example/clip", handler) == "data:video/webm;base64,YWJj"


def test_download_maps_quicktime_to_mov():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "video/quicktime"}, content=b"abc")

    assert _download("https://cdn.example/clip", handler) == "data:video/mov;base64,YWJj"


def test_download_falls_back_to_url_extension():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "application/octet-stream"}, content=b"abc")

    assert _download("https://cdn.example/path/clip.MP4?sig=1", handler) == "data:video/mp4;base64,YWJj"


def test_download_rejects_web_pages():
    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html></html>")

    with pytest.raises(VideoSourceError, match=r"not a direct video file \(content-type text/html\).*yt-dlp"):
        _download("https://www.tiktok.com/@user/video/123", handler)


def test_download_reports_http_errors():
    def handler(request):
        return httpx.Response(404, headers={"content-type": "video/mp4"})

    with pytest.raises(VideoSourceError, match="failed: HTTP 404"):
        _download("https://cdn.example/clip.mp4", handler)


def test_download_does_not_read_body_of_non_video():
    consumed = []

    class TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            consumed.append(True)
            yield b"<html></html>"

    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/html"}, stream=TrackingStream())

    with pytest.raises(VideoSourceError):
        _download("https://example.com/page", handler)
    assert consumed == []


def test_home_expansion_only_touches_leading_tilde(tmp_path):
    assert resolve_local_path("a~/clip.mp4", tmp_path) == tmp_path / "a~" / "clip.mp4"
    assert os.path.isabs(resolve_local_path("clip.mp4", tmp_path))
