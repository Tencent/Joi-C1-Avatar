# Joi Avatar DSH Voice Digital Human Assistant

**English** · [简体中文](README.md)

A lightweight **CPU-only** voice-driven digital human assistant plugin and local bridge server for **DeepSeek Harness (DSH Desktop / CLI Web)** — an AI coding/workspace harness — with an optional standalone browser entry at `/avatar` (so you can also use it without DSH).

- **Floating mini window (aspect-ratio adaptive & pre-start pin)**: click the bottom-right avatar button in DSH to open an always-on-top window (Document Picture-in-Picture / standalone popup / draggable overlay) that automatically adapts its dimensions to landscape, square, or portrait media and can be pinned even before starting.
- **Streaming first-clause TTS & explicit actions**: foreground chat streams JSON so the opening clause enters DeepSeek TTS immediately; explicit motion cues from the model are forwarded straight to H3, while idle moments trigger subtle micro-motions.
- **Low-latency flow control**: automatically clamps `window_s` to the server's `max_window_s` and paces silence padding using `required_until_sample` for responsive turn-taking.
- **Zero-GPU audio-only mode (works without an H3 server)**: when `H3_WS_URL` is left blank (or `avatar_mode` is set to `audio`), only a DeepSeek API key is needed — 24 kHz TTS audio plays directly via Web Audio with live RMS waveform visuals (over your portrait or an animated voice orb), keeping VAD, local SenseVoice ASR, Mem0, screen vision, desktop computer use, and pinned PiP fully available, plus a one-click audio-only fallback if H3 fails to connect.
- **First-frame-adapted H3 prompts**: upload or drag-and-drop any portrait image to automatically generate a structured H3 prompt (`<Subject 1>`, `<Subject 2>`, outfit, background, and action updates).
- **Local Mem0 long-term memory**: powered by `mem0ai` + local FastEmbed ONNX (`BAAI/bge-small-zh-v1.5`) + embedded Qdrant (zero external services, zero OpenAI key), with a built-in memory management tab.
- **Desktop screen vision & computer use (inspired by [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive))**:
  - Built-in `sherpa-onnx` **SenseVoice-Small int8** local CPU ASR (~30 ms, auto-downloaded on first run with automatic fallback to remote DeepSeek ASR);
  - Top-bar **Screen Vision** toggle and voice-switchable **3-way execution mode (`auto / gui / agent`)** coordinating foreground chat, desktop GUI control, and background DSH Agent tasks;
  - Pure keyboard+mouse dual-mode **macOS & Windows** controller aligned with **[MiG-NJU/MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)**: `[MODE: FAST_ACTION]` (no thinking, strict 1-action-per-step) + `[MODE: LOW_THINK_REFLECT]` (JSON visual verification & cycle detection) sharing an **Append-Only Prefix Cache** history, pixel-coordinate red-crosshair landing calibration, native Quartz (macOS) & DPI-aware Win32 `SendInput` / `KEYEVENTF_UNICODE` (Windows) injection, push-to-steer voice correction (muted by default during GUI runs), and instant physical `Esc` stop.
- **End-to-end diagnostics**: `assistant/.joi-data/avatar.log` records transcripts, replies, motion cues, initial prompts, `prompt_updates`, `input.ready`, and `prompt.applied`.

> This directory is a pure-CPU client/bridge layer and does **not** require PyTorch or CUDA locally. It connects over WebSocket to a running Joi Avatar / H3 real-time video service (`ws://<host>:<port>/v1/realtime/video`).

---

## 1. One-click install

Prerequisites: **Python 3.10+** (and optionally **DSH Desktop** or **DSH CLI** if installing as a DSH plugin). Run from the repository root:

### macOS / Linux

```bash
bash assistant/install.sh
```

### Windows (PowerShell / CMD)

```bat
assistant\install.bat
```

### AI assistant setup skill (`$setup-joi-avatar-dsh`)

You can also invoke [`skills/setup-joi-avatar-dsh/SKILL.md`](../skills/setup-joi-avatar-dsh/SKILL.md) directly:

```bash
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install --h3-url ws://127.0.0.1:8834/v1/realtime/video
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

### What the installer does

1. Creates an isolated CPU virtualenv at `assistant/.venv` and installs `requirements/dsh.txt`.
2. Downloads the local Silero VAD ONNX model (`assistant/models/silero_vad.onnx`, with `hf-mirror.com` fallback).
3. Creates `assistant/.env` from [`.env.example`](.env.example) if absent (without overwriting an existing `.env`).
4. Runs a backend import self-check.
5. Registers `assistant/plugin` automatically if the `dsh` CLI is present, or prints/copies the absolute path to `assistant/plugin` for **DSH Desktop → Plugins → Add Plugin**.

### Common install options

```bash
# Configure the local Turbo WebSocket endpoint during install
# (You can also enter the DeepSeek API Key inside the mini window UI instead of passing it on the CLI)
bash assistant/install.sh \
  --h3-url "ws://127.0.0.1:8834/v1/realtime/video"

# Register into DSH CLI web profile instead of desktop
bash assistant/install.sh --profile web

# Pre-download the local Mem0 embedding model (~95 MB) during install
bash assistant/install.sh --prewarm-mem0

# Optional custom PyPI index
bash assistant/install.sh --pip-index <pypi-index-url>
```

---

## 2. Using the plugin in DSH Desktop

1. Open **DSH Desktop** → **Plugins** → **Add Plugin**.
2. Paste the absolute path `<repo>/assistant/plugin` (must be the `plugin` directory containing `package.json`).
3. Enable `joi-avatar-dsh` and click the bottom-right avatar button to open the mini window.
4. On first launch inside the mini window:
   - Upload or drag-and-drop a PNG / JPG / WebP portrait (optional in audio-only mode; a sample portrait is included at [`examples/default_avatar.webp`](examples/default_avatar.webp)).
   - Enter your DeepSeek API Key (stored locally at `assistant/.joi-data/deepseek.key` with mode `0600`).
   - Enter the H3 real-time WebSocket URL (for a local Turbo server, `ws://127.0.0.1:8834/v1/realtime/video`).
   - All settings **auto-save** (instant on toggles/selects; on blur/Enter/Back for inputs). You can also expand **Default Idle Motions** in Settings to customize the idle motion list, interval, and duration. Then return to the main view and click **Start**.

---

## 3. Standalone browser mode (without DSH)

You can also run the voice avatar bridge directly in any modern browser:

```bash
cd assistant
.venv/bin/python -m uvicorn avatar_lite.app:create_app --factory --host 127.0.0.1 --port 8765 --ws-max-size 65536
# Open http://127.0.0.1:8765/avatar
```

---

## 4. Environment variables

Configure in `assistant/.env` (see [`.env.example`](.env.example)) or via host environment variables:

| Variable | Description |
| --- | --- |
| `H3_WS_URL` | Optional; Joi Avatar / H3 real-time WebSocket URL (e.g. `ws://127.0.0.1:8834/v1/realtime/video`; leave blank to run in zero-GPU audio-only TTS mode). |
| `AVATAR_MODE` | Presentation mode: `auto` (default: video when H3 is ready, else audio-only) / `video` / `audio` (audio-only TTS, no GPU required). |
| `DEEPSEEK_API_KEY` | DeepSeek API key; recommended to enter directly in the mini window (saved with `0600` permissions in `.joi-data/deepseek.key`) or place in a `chmod 600` file pointed to by `DEEPSEEK_API_KEY_FILE` (default `~/.deepseek_api_key`). |
| `H3_FIRST_FRAME` / `H3_PROMPT_FILE` | Optional static first-frame portrait and opening prompt file path. |
| `H3_MODEL_CONFIG` / `H3_TOKEN` | Optional explicit JSON model config or Bearer token when connecting to an authenticated H3 server. |
| `SILERO_ONNX_PATH` | Optional custom path to `silero_vad.onnx` (defaults to `assistant/models/silero_vad.onnx`). |
| `DEEPSEEK_MODEL` / `DEEPSEEK_VOICE` | Defaults to `deepseek-flash` / `stella` (`tide` also supported). |
| `AVATAR_PERSONA` | Optional foreground assistant persona and tone. |
| `H3_WINDOW_S` / `VAD_SILENCE_MS` | Latency pacing settings, defaulting to `1.2` s / `512` ms (auto-clamped to server `max_window_s`). |
| `H3_IDLE_MOTION_INTERVAL_S` / `H3_SPEECH_MOTION_DURATION_S` | Default idle-motion interval (`18.0` s, `0` disables) and explicit motion duration (`3.5` s, range `1.0–6.0`); also editable under Settings → **Default Idle Motions**. |
| `MEM0_ENABLED` / `MEM0_EMBED_MODEL` | Mem0 toggle (default `1`) and local FastEmbed model (default `BAAI/bge-small-zh-v1.5`). |
| `ASR_MODE` / `LOCAL_ASR_MODEL_DIR` | ASR mode (`auto` prefers local SenseVoice / `local` / `remote`) and local model directory (default `assistant/models/sensevoice`). |
| `AVATAR_EXEC_MODE` | Default execution mode: `auto` (smart routing, default) / `gui` (desktop GUI) / `agent` (DSH background agent), switchable via top bar or voice. |
| `SKYDIVE_SCREEN_VISION` / `SKYDIVE_MAX_STEPS` | Default screen-vision toggle (`0`) and max steps per GUI task (`30`). |
| `SKYDIVE_ALLOW_SLOW_BASH` | Whether slow reflection may invoke `run_bash` (default `0`, keeping GUI mode pure keyboard+mouse). |
| `AVATAR_DATA_DIR` | Local state, log, and memory storage directory (default `assistant/.joi-data`). |

---

## 5. Development tests

```bash
cd assistant
.venv/bin/python -m unittest discover -s tests
node --check plugin/client.js && node --check plugin/index.js && node --check web/avatar.js
```

## Acknowledgements

- **[MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)** (MiG-NJU): reference architecture for the desktop computer-use engine (`avatar_lite/computer_use.py`), including the dual-mode loop (`FAST_ACTION` 1-action-per-step + `LOW_THINK_REFLECT` JSON verification), Append-Only Prefix Cache memory, pixel-coordinate red-crosshair calibration, and cycle detection.
- **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) / SenseVoice**: low-latency local CPU speech recognition.
- **[Mem0](https://github.com/mem0ai/mem0)** & **[Silero VAD](https://github.com/snakers4/silero-vad)**: local long-term memory and voice activity detection.
