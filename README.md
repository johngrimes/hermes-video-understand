# hermes-video-understand

A video understanding tool for [Hermes Agent](https://github.com/NousResearch/hermes-agent).
It lets the agent ask a video-capable model questions about a video: what happens in it,
what text appears on screen, which game or product it shows, where something happens
(with timestamps), and so on.

A port of [omp-video-understand](https://github.com/johngrimes/omp-video-understand).
Requests go through [OpenRouter's video input
API](https://openrouter.ai/docs/guides/overview/multimodal/videos), using Gemini by default.

- **YouTube links** in any form (`watch`, `shorts`, `youtu.be`, `live`, `embed`) are
  sent by URL. The request is pinned to Google AI Studio, the only Gemini provider that
  accepts YouTube URLs.
- **Local files** and **direct links to video files** (mp4, mpeg, mov, webm) are sent as
  base64, which every video-capable model on OpenRouter accepts.
- Uses the OpenRouter credential you have already set up in Hermes.

### How it differs from the built-in `video_analyze`

Hermes ships an opt-in `video_analyze` tool, which sends a downloaded or local file to
your auxiliary vision model. This plugin adds a separate `video_understand` tool next to
it. `video_understand` handles YouTube links, lets the agent choose any OpenRouter video
model and Gemini's processing mode per call, and reports token use and cost.

## Requirements

- Hermes Agent
- An OpenRouter API key, either in the Hermes credential pool (`hermes auth add openrouter`)
  or set as `OPENROUTER_API_KEY`. The pool is tried first, as for Hermes's own OpenRouter
  calls. The tool is hidden from the agent until one of them is set.

## Installation

```sh
hermes plugins install johngrimes/hermes-video-understand --enable
```

New sessions then have a `video_understand` tool in the `video_understand` toolset.

## Usage

Ask the agent about a video, for example:

> Which game is this? https://youtube.com/shorts/eaWC48jjTFY

> Summarise ~/Videos/standup.mp4 with timestamps for each topic.

The tool takes these parameters:

| Parameter    | Required | Description                                                                                                             |
| ------------ | -------- | ----------------------------------------------------------------------------------------------------------------------- |
| `source`     | yes      | YouTube URL, direct video file URL, or local file path (relative paths resolve from the agent's working directory).    |
| `prompt`     | yes      | The question or instruction about the video.                                                                            |
| `model`      | no       | Any OpenRouter model with video input. Defaults to the configured default model (below).                               |
| `processing` | no       | Gemini only. `agentic` lets the model navigate long videos for targeted questions; `static` samples frames in one pass. |

The result is JSON with the model's answer (`analysis`), the model that answered, the
source, and the `input_tokens`, `output_tokens` and `cost_usd` OpenRouter reported. Failures
come back as `{"error": "..."}`.

To find other models that accept video, filter by video input on
[OpenRouter's models page](https://openrouter.ai/models?input_modalities=video).

## Configuration

| Setting         | Default                      | Description                                                    |
| --------------- | ---------------------------- | -------------------------------------------------------------- |
| `default_model` | `~google/gemini-flash-latest` | OpenRouter model used when the agent doesn't name one.         |

Change it with `hermes plugins config video-understand`, in the Desktop app under
Settings → Plugins, or directly:

```sh
hermes config set plugins.entries.video-understand.settings.default_model google/gemini-2.5-pro
```

## What it accesses

- **Network:** OpenRouter (`openrouter.ai`) for every call, and the host of any direct video
  URL you pass. Direct URLs are downloaded through Hermes's SSRF-safe client, so
  private-network, loopback and cloud metadata addresses are refused.
- **Files:** only the local video files the agent passes as `source`, read from the machine
  Hermes runs on. Hermes's file read guard applies, so credential stores, `.env` files and
  device files are refused.
- **Credentials:** the OpenRouter key from Hermes (see Requirements). Nothing is stored.

## Limitations

- Pages that embed video, such as TikTok, X or Instagram, are not video files. Download the
  video first (for example with [yt-dlp](https://github.com/yt-dlp/yt-dlp)) and pass the file
  path.
- Local files are read from the Hermes host. With a remote terminal backend (Docker, SSH,
  and so on), copy the video to the host first.
- Local and downloaded videos are read into memory and sent as base64, which makes the
  upload about a third larger than the file. Very large videos may be rejected by OpenRouter
  or the provider; trim or compress them first.
- Each call costs OpenRouter credit. The cost and token counts are in the tool result.
- A call gives up after 400 seconds without an answer, just inside Hermes's default
  per-call tool deadline (`timeouts.tools.sequential_call`, 420 seconds). Very long videos
  may need trimming or a more targeted prompt.

## Development

```sh
python -m venv .venv
.venv/bin/pip install pytest httpx ruff
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest            # run from the repository root
```

Tests in `tests/test_plugin.py` exercise the tool handler against Hermes itself and are
skipped unless Hermes Agent is installed in the same environment. To check the plugin the
way the catalog does:

```sh
hermes plugins validate .
hermes plugins doctor . --ci
```

To try a local checkout, copy or symlink it to `~/.hermes/plugins/video-understand` and run
`hermes plugins enable video-understand`.

## License

[MIT](LICENSE)
