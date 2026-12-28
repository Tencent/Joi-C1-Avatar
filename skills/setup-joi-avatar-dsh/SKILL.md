---
name: setup-joi-avatar-dsh
description: Install, configure, or diagnose the Joi Avatar DSH Desktop/Web voice assistant plugin (assistant/). Use to create the isolated CPU Python environment, download Silero VAD, link the plugin into DSH, verify H3 WebSocket connectivity, or inspect avatar.log errors.
---

# Joi Avatar DSH Plugin Setup

Work in the `joi-avatar` repository checkout (the plugin and its local CPU bridge live under `assistant/`). If this skill is invoked outside the checkout, pass `--root PATH_TO_CHECKOUT` to `scripts/bootstrap.py`.

This plugin is **CPU-only** (no PyTorch or CUDA needed locally). It connects to a Joi Avatar / H3 real-time WebSocket service — either the local Turbo service started via `python run.py serve` (`ws://127.0.0.1:8834/v1/realtime/video`, or `ws://<lan-ip>:8834/v1/realtime/video` when launched with `--host 0.0.0.0`) or a remote H3 deployment (`ws://<host>:<port>/v1/realtime/video` / `wss://<domain>/v1/realtime/video`).

## Security rules

- Never ask the user to paste a DeepSeek API Key in chat, and never print secret values from `.env`, `.joi-data/deepseek.key`, or `~/.deepseek_api_key` (`DEEPSEEK_API_KEY_FILE`).
- If a credential is accidentally pasted into chat or logs, treat it as exposed: advise revoking/rotating it and never repeat it in responses.
- Recommend entering the DeepSeek API Key directly inside the plugin's independent mini window (it is saved locally under `assistant/.joi-data/deepseek.key` with mode `0600`).

## 1. Check Python and the environment (read-only)

First locate a real Python `>= 3.10` executable (do not assume `python3` vs `python` across platforms):

- **Linux / macOS**: `command -v python3 || command -v python`
- **Windows**: `py -0p` or `where.exe python` — **reject** Windows Store `WindowsApps\python*.exe` stubs and reuse the real executable path (`<PYTHON>`) for every step below.

Run `plan` to inspect `python_executable`, `python_ok`, `windowsapps_stub`, `.venv`, Silero VAD, `.env`, `hf_mirror_fallback`, Mem0 cache, DSH CLI, and current configuration status (secrets are masked/boolean only):

```sh
<PYTHON> skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
```

## 2. Install the plugin and CPU bridge

```sh
<PYTHON> skills/setup-joi-avatar-dsh/scripts/bootstrap.py install
```

Useful optional flags passed straight through to `assistant/install.py`:

- `--h3-url ws://127.0.0.1:8834/v1/realtime/video` — write the H3 WebSocket URL into `assistant/.env` (printed by `setup-joi-avatar-turbo` `serve` / `health`, or point to a remote `ws://<host>:<port>/v1/realtime/video`)
- `--profile web` — register into DSH CLI `web` profile instead of `desktop`
- `--prewarm-mem0` — pre-download the local Mem0 Chinese embedding model (`BAAI/bge-small-zh-v1.5`, ~95 MB; falls back to `https://hf-mirror.com` automatically if official Hugging Face fails, or set `HF_ENDPOINT=https://hf-mirror.com` directly)
- `--pip-index <pypi-index-url>` — optionally specify a custom PyPI index URL
- `--skip-vad` / `--skip-dsh` — skip VAD download or automatic `dsh` CLI registration

Note: Silero VAD download also includes `https://hf-mirror.com` in its fallback source list.

If `dsh` CLI is not available (common for **DSH Desktop**), the installer prints and copies the absolute path to `assistant/plugin`. Instruct the user to:

1. Open **DSH Desktop → 插件 → 添加插件**.
2. Paste `<repo>/assistant/plugin` (**must be the `plugin/` directory containing `package.json`**).
3. Enable `joi-avatar-dsh` and click the bottom-right avatar button to open the independent mini window.
4. On first use inside the mini window: upload a first-frame portrait (auto-generates the structured Chinese H3 prompt once the key is ready), enter the DeepSeek API Key, and confirm the H3 WebSocket URL.

## 3. Diagnose issues

```sh
<PYTHON> skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose
```

Optional `--probe-url` checks `<http_base>/healthz` for the configured `H3_WS_URL`. Common checks:

- **H3 window error (`请求窗口超过服务端允许的上限`)**: ensure the checkout includes `h3_session.py` auto-clamping `window_s` to `max_window_s`, and reload the plugin in DSH Desktop.
- **Cannot connect to H3**: verify `H3_WS_URL` points to `/v1/realtime/video` (for example `ws://127.0.0.1:8834/v1/realtime/video`, not a plain HTTP URL) and check network reachability to `/healthz`.
- **Mem0 status loading**: first boot downloads the ~95 MB ONNX embedding model in the background without blocking voice chat; use `--prewarm-mem0` to prefetch it.
- **Runtime errors**: inspect the tail of `assistant/.joi-data/avatar.log` (printed by `diagnose`).
