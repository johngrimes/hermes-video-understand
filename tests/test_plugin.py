"""Tool handler and registration, run against an installed Hermes (skipped without one)."""

import asyncio
import json
import os

import httpx
import pytest

if os.environ.get("REQUIRE_HERMES"):
    import tools.registry  # noqa: F401 -- the Hermes CI job must not silently skip these tests
else:
    pytest.importorskip("tools.registry", reason="needs Hermes Agent installed")

import video_understand as plugin  # noqa: E402

YOUTUBE = "https://youtu.be/eaWC48jjTFY"
REPLY = {
    "model": "google/gemini-3-flash-preview",
    "output": [{"type": "message", "content": [{"type": "output_text", "text": "It is Balatro."}]}],
    "usage": {"input_tokens": 5000, "output_tokens": 12, "cost": 0.0042},
}


@pytest.fixture(autouse=True)
def isolated_hermes(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(workdir))
    return workdir


@pytest.fixture
def openrouter(monkeypatch):
    """Fake OpenRouter: records requests and answers with `reply` (status, payload)."""
    calls = []
    reply = {"status": 200, "body": REPLY}

    def handler(request):
        calls.append(request)
        body = reply["body"]
        return httpx.Response(reply["status"], text=body if isinstance(body, str) else json.dumps(body))

    monkeypatch.setattr(plugin, "_openrouter_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return calls, reply


def call(args, default_model="~google/gemini-flash-latest"):
    return json.loads(asyncio.run(plugin.video_understand(args, default_model=default_model)))


def test_youtube_link_is_sent_by_url_and_result_reports_usage(openrouter):
    calls, _ = openrouter
    result = call({"source": YOUTUBE, "prompt": "Which game is this?", "processing": "static"})

    assert result == {
        "analysis": "It is Balatro.",
        "model": "google/gemini-3-flash-preview",
        "source": "https://www.youtube.com/watch?v=eaWC48jjTFY",
        "input_tokens": 5000,
        "output_tokens": 12,
        "cost_usd": 0.0042,
    }
    (request,) = calls
    assert str(request.url) == "https://openrouter.ai/api/v1/responses"
    assert request.headers["authorization"] == "Bearer sk-or-test"
    body = json.loads(request.content)
    assert body["model"] == "~google/gemini-flash-latest"
    assert body["provider"] == {"order": ["Google AI Studio"], "allow_fallbacks": False}
    assert body["input"][0]["content"][1] == {
        "type": "input_video",
        "video_url": "https://www.youtube.com/watch?v=eaWC48jjTFY",
        "processing": "static",
    }


def test_explicit_model_beats_default(openrouter):
    calls, _ = openrouter
    call({"source": YOUTUBE, "prompt": "?", "model": "google/gemini-2.5-pro"}, default_model="other/model")
    assert json.loads(calls[0].content)["model"] == "google/gemini-2.5-pro"


def test_relative_local_path_resolves_from_agent_cwd(openrouter, isolated_hermes):
    calls, _ = openrouter
    (isolated_hermes / "clip.webm").write_bytes(b"abc")
    result = call({"source": "clip.webm", "prompt": "Describe"})

    assert result["source"] == "clip.webm"
    body = json.loads(calls[0].content)
    assert "provider" not in body
    assert body["input"][0]["content"][1]["video_url"] == "data:video/webm;base64,YWJj"


@pytest.mark.parametrize("source", [".env", "/dev/zero"])
def test_hermes_read_guard_applies_to_local_paths(openrouter, isolated_hermes, source):
    calls, _ = openrouter
    (isolated_hermes / ".env").write_text("OPENROUTER_API_KEY=sk-or-secret\n")
    result = call({"source": source, "prompt": "Describe"})

    assert result["error"].startswith("Access denied")
    assert calls == []


def test_private_network_urls_are_blocked(openrouter):
    calls, _ = openrouter
    result = call({"source": "http://127.0.0.1:9/clip.mp4", "prompt": "Describe"})

    assert "error" in result
    assert calls == []


def test_openrouter_errors_become_tool_errors(openrouter):
    calls, reply = openrouter
    reply.update(status=400, body={"error": {"message": "Invalid model"}})
    assert call({"source": YOUTUBE, "prompt": "?"}) == {"error": "OpenRouter HTTP 400: Invalid model"}


def test_missing_credential_is_explained(openrouter, monkeypatch):
    calls, _ = openrouter
    monkeypatch.delenv("OPENROUTER_API_KEY")
    result = call({"source": YOUTUBE, "prompt": "?"})

    assert "hermes auth add openrouter" in result["error"]
    assert calls == []
    assert plugin.has_openrouter_credential() is False


def test_credential_pool_key_is_used_without_environment_key(openrouter, monkeypatch):
    # Hermes ingests OPENROUTER_API_KEY into the pool itself, so ordering between the two is
    # the pool's business; what the plugin must do is find a key that lives only in the pool.
    from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential, load_pool

    calls, _ = openrouter
    monkeypatch.delenv("OPENROUTER_API_KEY")
    load_pool("openrouter").add_entry(
        PooledCredential(
            provider="openrouter",
            id="pool1",
            label="pool",
            auth_type=AUTH_TYPE_API_KEY,
            priority=0,
            source="manual",
            access_token="sk-or-pool",
        )
    )
    assert plugin.has_openrouter_credential() is True
    call({"source": YOUTUBE, "prompt": "?"})
    assert calls[0].headers["authorization"] == "Bearer sk-or-pool"


def test_slow_openrouter_answer_times_out_despite_keepalive(monkeypatch):
    class KeepAlive(httpx.AsyncByteStream):
        """OpenRouter's behaviour while the model works: 200 headers, then whitespace forever."""

        async def __aiter__(self):
            while True:
                yield b"\n"
                await asyncio.sleep(0.02)

    async def handler(request):
        return httpx.Response(200, stream=KeepAlive())

    monkeypatch.setattr(plugin, "_OPENROUTER_DEADLINE_S", 0.2)
    monkeypatch.setattr(plugin, "_openrouter_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert call({"source": YOUTUBE, "prompt": "?"}) == {
        "error": "OpenRouter did not answer within 0.2 s; try a shorter clip or a more targeted prompt"
    }


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"prompt": "?"}, "`source` is required"),
        ({"source": YOUTUBE, "prompt": "  "}, "`prompt` is required"),
        ({"source": YOUTUBE, "prompt": "?", "processing": "fast"}, "`processing` must be"),
    ],
)
def test_invalid_arguments_are_rejected(openrouter, args, message):
    calls, _ = openrouter
    assert message in call(args)["error"]
    assert calls == []


class FakeContext:
    def __init__(self, settings):
        self.settings = settings
        self.tools = {}

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def register_tool(self, **kwargs):
        self.tools[kwargs["name"]] = kwargs


@pytest.mark.parametrize(
    ("settings", "expected"),
    [({"default_model": "google/gemini-2.5-pro"}, "google/gemini-2.5-pro"), ({}, "~google/gemini-flash-latest")],
)
def test_registered_tool_uses_configured_default_model(openrouter, settings, expected):
    calls, _ = openrouter
    ctx = FakeContext(settings)
    plugin.register(ctx)
    tool = ctx.tools["video_understand"]

    assert tool["is_async"] is True
    assert tool["check_fn"]() is True
    asyncio.run(tool["handler"]({"source": YOUTUBE, "prompt": "?"}, task_id="t1"))
    assert json.loads(calls[0].content)["model"] == expected
