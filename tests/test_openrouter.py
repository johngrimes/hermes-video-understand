import json

import pytest
from video_understand.openrouter import OpenRouterError, build_request, parse_response


def test_youtube_request_is_pinned_to_ai_studio():
    body = build_request(
        model="~google/gemini-flash-latest",
        prompt="Which game is this?",
        video_url="https://www.youtube.com/watch?v=eaWC48jjTFY",
        youtube=True,
    )
    assert body == {
        "model": "~google/gemini-flash-latest",
        "provider": {"order": ["Google AI Studio"], "allow_fallbacks": False},
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Which game is this?"},
                    {"type": "input_video", "video_url": "https://www.youtube.com/watch?v=eaWC48jjTFY"},
                ],
            }
        ],
    }


def test_base64_request_is_not_pinned_and_carries_processing_mode():
    body = build_request(
        model="google/gemini-2.5-pro",
        prompt="Summarise",
        video_url="data:video/mp4;base64,YWJj",
        youtube=False,
        processing="agentic",
    )
    assert "provider" not in body
    assert body["input"][0]["content"][1] == {
        "type": "input_video",
        "video_url": "data:video/mp4;base64,YWJj",
        "processing": "agentic",
    }


def _ok(payload):
    return parse_response(200, json.dumps(payload))


def test_output_text_parts_are_joined_and_usage_reported():
    result = _ok(
        {
            "model": "google/gemini-3-flash-preview",
            "output": [
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "First."},
                        {"type": "refusal", "refusal": "no"},
                        {"type": "output_text", "text": ""},
                    ],
                },
                {"type": "message", "content": [{"type": "output_text", "text": "Second."}]},
            ],
            "usage": {"input_tokens": 1200, "output_tokens": 34, "cost": 0.0021},
        }
    )
    assert result.text == "First.\nSecond."
    assert result.model == "google/gemini-3-flash-preview"
    assert (result.input_tokens, result.output_tokens, result.cost_usd) == (1200, 34, 0.0021)


def test_missing_usage_is_none():
    result = _ok({"output": [{"content": [{"type": "output_text", "text": "Hi"}]}]})
    assert (result.model, result.input_tokens, result.output_tokens, result.cost_usd) == (None, None, None, None)


def test_non_json_body_reports_status_and_body():
    with pytest.raises(OpenRouterError, match="OpenRouter HTTP 502: <html>Bad gateway"):
        parse_response(502, "<html>Bad gateway</html>")


def test_error_object_message_is_surfaced():
    raw = json.dumps({"error": {"message": "No endpoints found that support video input", "code": 404}})
    with pytest.raises(OpenRouterError, match="OpenRouter HTTP 404: No endpoints found that support video input"):
        parse_response(404, raw)


def test_error_in_successful_response_is_surfaced():
    with pytest.raises(OpenRouterError, match="OpenRouter HTTP 200: Provider returned error"):
        _ok({"error": {"message": "Provider returned error"}})


def test_http_error_without_message_shows_raw_body():
    with pytest.raises(OpenRouterError, match=r'OpenRouter HTTP 401: \{"detail": "nope"\}'):
        parse_response(401, json.dumps({"detail": "nope"}))


def test_raw_body_is_truncated_in_errors():
    with pytest.raises(OpenRouterError) as excinfo:
        parse_response(500, "x" * 2000)
    assert str(excinfo.value) == "OpenRouter HTTP 500: " + "x" * 500


def test_empty_text_is_an_error():
    with pytest.raises(OpenRouterError, match="Model returned no text"):
        _ok({"output": [{"content": [{"type": "output_text", "text": ""}]}]})


def test_non_object_json_is_an_error():
    with pytest.raises(OpenRouterError, match="Model returned no text"):
        _ok(["unexpected"])
