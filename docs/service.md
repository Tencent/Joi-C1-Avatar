# Joi Avatar local API

Start with `python run.py serve --port 8834` from an activated environment. On **RTX 4090 / 4090 D (24 GB)** this defaults to `--profile recavsr720` (**square-only 720×720** using the `5090d` schedule + W4A8 H3 + P0 low-VRAM optimizations + ReCaVSR-5B INT8-ConvRot + Wavelet-EMA + auto `h264_nvenc` with `libx264` fallback; any non-square portrait is short-edge resized to `352` and center-cropped to `352×352` → `720×720`). If rectangular (`16:9` / `9:16`) output is needed on RTX 4090, pass `--profile sr528` (540p via 352p → QuickSRNet 1.5×); for a lightweight native **`448×448`** square output without super-resolution on **RTX 4090 or RTX 50-series 16 GB**, pass `--profile h3only448` / `--realtime 448`. On **RTX 5090 / 5090 D (32 GB)** pass `--profile recavsr720` / `--realtime 720` for full-aspect real-time 720p (`1280×720` / `720×1280` / `720×720`); on **RTX 50-series ≤ 16 GB** the default is `--profile sr528` (540p) with optional `--profile h3only448` (native `448×448`, no SR) and `--profile h3only352` (native 352p). See the complete per-GPU matrix and environment overrides in [weights & GPU configuration guide](weights.md). The same port serves both HTTP (`http://127.0.0.1:8834`) and real-time WebSocket (`ws://127.0.0.1:8834/v1/realtime/video`). By default the server binds to loopback, checks Host/Origin, and has no remote authentication. Pass `--host 0.0.0.0` only on a trusted LAN when connecting from a remote DSH Desktop client; startup prints both loopback and LAN WebSocket URLs.

The [setup skill](../skills/setup-joi-avatar-turbo/SKILL.md) can start the studio with `bootstrap.py serve` and check it from another terminal with `bootstrap.py health`. The health probe checks the service identity, readiness and both web pages. Use `bootstrap.py smoke --scope upload --image portrait.png --audio speech.wav` for a separate end-to-end inference test.

## Generate an MP4

A cached demo needs a separately obtained sample. For the default Joi C1-Avatar Turbo package, [prepare the upstream components](weights.md) and use the custom portrait example below. The following Python example uses only the standard library.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8834"

def call(route, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(base + route, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as r:
        return json.load(r)

print(call("/healthz"))
result = call("/v1/generate", {"case": "04", "profile": "sr528", "cycles": 1})
print(base + result["path"], base + result["report"])
```

For a custom portrait, prepare the `upload` scope first. Reuse the helper above with files you are authorized to use.

```python
import base64

def encode(name):
    return base64.b64encode(Path(name).read_bytes()).decode("ascii")

media = {
    "image": encode("portrait.png"),
    "audio": encode("speech.wav"),
    "prompt": "The speaker looks toward the camera.",
}
prepared = call("/v1/prepare", media)
result = call("/v1/generate", {
    "sample": prepared["sample"],
    "cache_dir": prepared["cache_dir"],
    "profile": "sr528",
})
print(base + result["path"])
```

The server accepts base64 without a data URL prefix. Keep the combined raw files under 70 MiB. Without audio, `duration` sets the silent clip length in seconds and defaults to 5. Optional `segments` entries contain `start` in seconds and `prompt`. Use ascending times and start at zero. Conditioning is cached under `outputs/prepare/`. Use the exact sample name and directory returned by the server.

A finite run warms up once and emits one to three clips. `per_loop_fps` includes encoder drain and MP4 close. It excludes warmup and disk writes. In the JSON report, `peak_mib` is the worker's peak PyTorch allocation and `gpu_peak_mib` is a sampled whole-board metric that may include other workloads.

## Continuous session

Open [the live player](http://127.0.0.1:8834/live) in a browser supporting Media Source Extensions, H.264 and AAC. A session repeats a fixed timeline. An audio patch replaces both conditioning and audible PCM at `audio_start` seconds within the loop. Audio beyond the loop is truncated. Prompt encoding runs on the CPU (only one edit is encoded at a time, without blocking GPU video generation). On high-RAM hosts (total RAM ≥ 90 GiB and available RAM ≥ 60 GiB, respecting Linux cgroups), `JOI_QWEN_RESIDENT=auto` automatically keeps the 50-layer BF16 Qwen encoder resident in RAM with fused QKV/GateUp projections and up to 32 threads (`qwen_cpu` in `/healthz`), reducing live prompt updates to ~0.5–1.5 s; smaller-RAM hosts stream one layer at a time by default (override via `JOI_QWEN_RESIDENT=1|0`, `JOI_QWEN_THREADS`, or `JOI_QWEN_NUMA_NODE`).

| Request | Purpose |
| --- | --- |
| `POST /v1/session/start` | Send the same media fields as `/v1/prepare` plus an optional `profile`. Keep the returned `session` ID. |
| `GET /api/session/{id}/status` | Read `running`, `phase`, `ready`, `codec`, `first_fragment`, `join_fragment`, `fragments`, `chunks` and recent `appends`. |
| `GET /api/session/{id}/init` | Fetch the fMP4 initialization segment when ready. |
| `GET /api/session/{id}/{index}` | Fetch zero-based media fragments in order. HTTP 204 means pending. HTTP 410 returns the first available index after eviction. The service retains the latest 96 fragments. |
| `POST /v1/session/append` | Send `session` and `prompt` or base64 `audio` with optional `audio_start`. A queued response acknowledges submission. Check status for completion. |
| `POST /v1/session/stop` | Send `session` to stop the worker. Stop in a finally block when writing clients. |
| `WS /v1/realtime/video` | Real-time bidirectional H3 WebSocket stream (`session.start`, binary `audio.append`, `session.flow.update`, `prompt.update`, `audio.end`, `session.stop`, with 5-frame CPU DIS splice & automatic sequential fallback). Directly compatible with the DSH plugin (`ws://127.0.0.1:8834/v1/realtime/video`, or pass `--host 0.0.0.0` for LAN access). |
| `GET /healthz` and `GET /readyz` | Inspect current work, advertised `websocket_url`, or test whether the GPU slot is free. HTTP 503 indicates a busy slot. |
| `GET /api/assets` | List missing files and modules without loading CUDA. |
| `POST /v1/assets` | Send `action` as `prepare` or `verify`, `scope` as `demo` or `upload`, optional `profile` (`recavsr720` / `sr528` / `h3only448` / `h3only352`), and an optional demo `case`. Only preparation can download files. |

## Real-time WebSocket (`/v1/realtime/video`)

The same `python run.py serve` process exposes a bidirectional H3 real-time WebSocket endpoint at `ws://<host>:<port>/v1/realtime/video` (printed on startup as `WebSocket URL` and `DSH Plugin H3_WS_URL`, and advertised in `GET /healthz` as `websocket_url`). It shares the single-GPU lock with HTTP endpoints and is directly compatible with the [`assistant/`](../assistant/README.md) DSH plugin:

- Connect and send `session.start` with `image_data` (base64), `prompt`, optional `profile` (`recavsr720` default square 720×720 on RTX 4090 and full-aspect 720p on RTX 5090 / 5090 D; `sr528` for 540p rectangular 16:9 / 9:16 on RTX 4090 and default on ≤ 16 GB 50-series; `h3only448` for native 448×448 square without SR on 4090 & 50-series 16 GB; `h3only352` for native 352p), `audio_input` (`mode: "pcm_stream"`, `sample_rate: 24000|32000`, `channels: 1|2`, `format: "s16le"|"f32le"`), and optional `supports_splice: true`, `splice_interp_frames: 5`.
- Receive `video.start` (`flow_control.version = 1`, `initial_window_s = max_window_s = 2.25`), `input.ready` / `input.credit` (with `required_until_sample` demand pacing), `video.init` + binary init segment, and `video.fragment` + binary fMP4 fragments.
- Stream ≤100 ms PCM packets as binary `audio.append` frames (4-byte little-endian header length + JSON header + raw PCM, optionally carrying `prompt_updates`, `silence`, and `rewind_epoch`), report playback progress via `session.flow.update`, update live prompts via `prompt.update`, and close cleanly via `audio.end` or `session.stop`.
- When `supports_splice: true`, speech/prompt updates roll back and splice ahead of live playback using 5-frame CPU OpenCV DIS interpolation, automatically falling back to sequential playback if DIS times out or the cut deadline passes.

Use `Ctrl+C` in the service terminal to shut down. Local caches and outputs may contain sensitive media, prompts or voice data. Delete them when no longer needed. See [the H3 agreement](../licenses/MiniMax-H3.txt) before any deployment.
