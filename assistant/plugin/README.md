# Joi Avatar DSH Plugin (`joi-avatar-dsh`)

DeepSeek Harness (DSH Desktop / CLI Web) plugin that adds an independent floating voice digital human and desktop-control assistant — supporting both Joi Avatar real-time video and zero-GPU TTS audio-only mode, local SenseVoice ASR, DeepSeek LLM/TTS, Mem0 long-term memory, screen vision, and MiniSkydive-aligned macOS/Windows GUI control.

## Quick Install

From the repository root, run the one-click installer first:

```bash
# macOS / Linux
bash assistant/install.sh

# Windows
assistant\install.bat
```

Then in **DSH Desktop → Plugins → Add Plugin**, paste the absolute path to this `plugin` directory (the folder containing `package.json`) and enable `joi-avatar-dsh`.

For DSH CLI Web:

```bash
dsh plugin --profile web add "link:$PWD/assistant/plugin"
dsh web
```

## Features

- **Adaptive floating mini window & pinned PiP**: opens via Document Picture-in-Picture (or standalone popup / draggable fallback) that automatically adapts to landscape, square, or portrait media and can be pinned even before starting.
- **Zero-GPU audio-only TTS mode & one-click fallback**: works out of the box with only a DeepSeek API Key (playing 24 kHz TTS via Web Audio with live waveform/orb visuals), or connects to any Joi Avatar real-time video WebSocket (`ws://127.0.0.1:8834/v1/realtime/video`), with one-click audio-only fallback if the video server fails.
- **Instant auto-saving in-app setup**: configure DeepSeek API Key (`chmod 600` under `.joi-data/deepseek.key`), presentation mode, Joi Avatar WebSocket URL, voice (`stella`/`tide`), ASR mode, and persona inside the mini window — every change saves automatically.
- **First-frame auto-adapted prompt (sample included)**: upload any portrait image (or try [`../examples/default_avatar.webp`](../examples/default_avatar.webp)) to automatically adapt the structured Joi Avatar prompt (`<Subject 1>`, `<Subject 2>`, clothing, scene, and explicit/idle action cues).
- **Mem0 long-term memory**: automatic recall and background extraction, plus a **Settings → Long-term Memory** tab to inspect, add, or delete memories.
- **Screen vision & pure keyboard+mouse desktop control (inspired by [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive))**: local ~30 ms SenseVoice ASR, one-click screen vision, voice-switchable 3-way execution modes (`auto / gui / agent`), dual-mode `FAST_ACTION` + `LOW_THINK_REFLECT` loop with Append-Only Prefix Cache memory, pixel-coordinate red-crosshair calibration, native click-through virtual AI cursor, push-to-steer voice correction, and instant physical `Esc` stop.
- **Clean session lifecycle**: clicking **End** or closing the mini window sends `session.stop` and waits for graceful release so the single-session Joi Avatar server can be reused immediately.

## Notes

- The plugin automatically launches the Python bridge from `../.venv` (`assistant/.venv`) on a local loopback port and stops it when unloaded.
- If this `plugin/` folder is copied outside `assistant/`, set `serviceDir` (and optionally `python`) on the `joi-avatar` entry in your DSH profile's `cordis.patch.yml`.
- See [`../README_en.md`](../README_en.md) (English) or [`../README.md`](../README.md) (简体中文) for the full guide and environment variable reference.
