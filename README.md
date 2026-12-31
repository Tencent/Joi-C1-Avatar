<p align="center"><a href="https://joi.qq.com/"><img src="docs/gallery/joi-avatar.webp" width="100%" alt="Joi C1-Avatar — digital human and voice waveform"></a></p>
<h1 align="center">Joi C1-Avatar: Real-Time Streaming Avatars on a Single Consumer GPU</h1>

<p align="center">
  <b>English</b> · <a href="README_zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/Tencent/Joi-C1-Avatar/stargazers"><img src="https://img.shields.io/github/stars/Tencent/Joi-C1-Avatar?style=flat&amp;logo=github&amp;label=Stars&amp;color=1F2328" height="20" alt="GitHub stars"></a>
  <a href="https://joi.qq.com/"><img src="https://img.shields.io/badge/Project-joi.qq.com-1478E8?style=flat" height="20" alt="Joi project page"></a>
  <a href="https://arxiv.org/abs/2612.35768"><img src="https://img.shields.io/badge/Technical%20Report-arXiv-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" height="20" alt="arXiv paper"></a>
  <a href="https://huggingface.co/tencent/Joi-C1-Avatar"><img src="https://img.shields.io/badge/Model-Hugging%20Face-F3B61F?style=flat&amp;logo=huggingface&amp;logoColor=white" height="20" alt="Hugging Face weights"></a>
  <a href="https://joi.qq.com/#demos"><img src="https://img.shields.io/badge/Watch-Video%20Gallery-7954D1?style=flat&amp;logo=youtube&amp;logoColor=white" height="20" alt="Project videos"></a>
  <a href="LICENSE_Code.txt"><img src="https://img.shields.io/badge/Joi%20Code-Apache%202.0-187C70?style=flat" height="20" alt="Joi code · Apache License 2.0"></a>
  <a href="LICENSE-Model.txt"><img src="https://img.shields.io/badge/Model-MiniMax%20H3-495C82?style=flat" height="20" alt="Model · MiniMax H3 Community License"></a>
</p>

<p align="center">
  <a href="#key-features">Key Features</a> · <a href="#demos">Demos</a> · <a href="#performance">Performance</a> · <a href="#architecture">Architecture</a> · <a href="#prompting">Prompting</a> · <a href="#quick-start">Quick Start</a> · <a href="#ai-assistant-setup">AI Setup</a>
</p>

<p align="justify"><strong>Joi C1-Avatar</strong> is a real-time causal streaming digital human generation model built on <strong>MiniMax H3</strong>. Starting from a single portrait and streaming audio, it generates continuous, lip-synced video one chunk at a time — supporting live speech replacement, on-the-fly motion prompting, and sustained long-horizon performance on a <strong>single consumer GPU</strong>.</p>

<a id="key-features"></a>
## ✨ Key Features

- **⚡ Single-GPU Real-Time Streaming.** **Joi C1-Avatar Turbo** delivers real-time streaming on a **single consumer GPU** — enabling low-latency startup and responsive mid-stream speech and motion updates without multi-GPU clusters. See the [Live Interactive Demo](#live-demo) and [Performance Table](#performance).
- **♾️ Long-Horizon Stability Without Drift.** Designed for continuous, unbounded live streaming rather than isolated short clips. Causal KV-cache anchoring with periodic clean-KV refresh keeps facial identity, gaze, lighting, and clothing coherent across minutes-long sessions and repeated prompt switches. See [Long-Horizon Stability](#long-horizon-stability).
- **🎬 Expressive Lip-Sync & Multi-Style Fidelity.** Tight audio-visual lip synchronization for speech and singing, lively facial micro-expressions and hand gestures, and broad generalization across photorealistic portraits, 3D/anime avatars, and stylized pets. See the [Visual Quality Showcase](#visual-quality).

## 📣 Latest News

- **[2026-12]** Added **per-GPU real-time JSON presets & bundled test examples** (see [**`docs/configs.md`**](docs/configs.md)). Upgraded **CPU text-encoder (Qwen3-VL-32B) acceleration & multi-layer conditioning cache**
- **[2026-12]** Open-sourced **Joi C1-Avatar Turbo** inference runtime and weights ([`tencent/Joi-C1-Avatar`](https://huggingface.co/tencent/Joi-C1-Avatar)), together with the local Studio / Live WebSocket service, CPU-only **DSH Desktop Voice Avatar Companion** (`assistant/`), and one-click AI setup skills (`$setup-joi-avatar-turbo`, `$setup-joi-avatar-dsh`).
- **[2026-12]** Published our technical report: *Joi C1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence* ([arXiv:2612.35768](https://arxiv.org/abs/2612.35768)).

<a id="demos"></a>
## 🎬 Demo & Visual Showcase

<a id="live-demo"></a>
### 1. Live Interactive Streaming & Real-Time Response

<table>
<tbody>
<tr>
<td align="center" valign="top" width="58%">

https://github.com/user-attachments/assets/8dbb48f3-696b-4a50-9479-30a8c52bd0dd

</td>
<td align="left" valign="middle" width="42%">
<p>End-to-end continuous session powered by <strong>Joi C1-Avatar</strong> and the <a href="assistant/README_en.md"><code>assistant/</code></a> voice companion — keeping steady real-time lip sync and natural gestures across voice chat, live web lookup, and autonomous desktop control.</p>
<ul>
<li><b>Real-time speed:</b> 29 fps on 1 × RTX 4090 / 50-series (≥ 16 GB)</li>
<li><b>Live interactivity:</b> On-the-fly speech replacement, dynamic motion prompts, and zero-restart continuous streaming</li>
<li><b>Try it:</b> <a href="#ai-assistant-setup"><code>$setup-joi-avatar-dsh</code></a> · <a href="assistant/README_en.md">Assistant Guide</a></li>
</ul>
</td>
</tr>
</tbody>
</table>

<a id="long-horizon-stability"></a>
### 2. Long-Horizon Stability · Zero-Drift Streaming

Set the portrait once at the start of a session and keep streaming continuously. Causal sink anchoring and periodic clean-KV refresh prevent color drift, facial degradation, and motion collapse even across **minutes-long continuous takes and dozens of consecutive prompt changes**.

<!-- Optional: upload a multi-timestamp long-stream clip (e.g., 00:05 · 00:45 · 01:30 · 02:00+) and paste its GitHub user-attachments URL here -->

- **Continuous identity & lighting lock** — Preserves fine facial structure, eye gaze, hair/clothing texture, and lighting across long sessions without re-anchoring artifacts.
- **Smooth live transitions** — Seamlessly switches between idle breathing, conversational speech, singing, and expressive hand gestures within a single continuous stream.
- **Full long-stream recordings** — [▶ Watch 130 s multi-prompt zero-drift long streams on joi.qq.com/#demos ↗](https://joi.qq.com/#demos)

<a id="visual-quality"></a>
### 3. Multi-Style & Multi-Tier Visual Quality

From stylized 3D/anime characters and cartoon pets to photorealistic stage singing and cinematic close-ups — consistent identity, crisp facial texture, and accurate lip-sync across aspect ratios (`1:1`, `16:9`, `9:16`).

<!-- Optional: 3-column inline MP4 wall (uncomment after uploading 3 short clips to GitHub user-attachments)
<table>
<thead>
<tr>
<th align="center" width="33%">Live Stage Singing</th>
<th align="center" width="33%">3D / Stylized Character</th>
<th align="center" width="33%">Expressive Dialogue & Gestures</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="top" width="33%">URL_1</td>
<td align="center" valign="top" width="33%">URL_2</td>
<td align="center" valign="top" width="33%">URL_3</td>
</tr>
</tbody>
</table>
-->

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_stylized.webp" width="90%" alt="Pro (1080p) · Standard (1080p) · 5090 Turbo (720p) · 4090 Turbo (720p) — Stylized avatar comparison"></a>
</p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_realistic.webp" width="90%" alt="Pro (1080p) · Standard (1080p) · 4090 Turbo (540p) — Live stage singing comparison"></a>
</p>

<p align="center"><a href="https://joi.qq.com/#tiers"><b>▶ Explore more side-by-side visual results (joi.qq.com/#tiers) ↗</b></a></p>

<details>
<summary><b>Direct links to 6 curated multi-tier clips (1:1 &amp; 16:9)</b></summary>

| Clip | Aspect | Pro (1080p) | Standard (1080p) | 4090 Turbo (720p 1:1 / 540p 16:9) |
| --- | :---: | :---: | :---: | :---: |
| Star Eyes · Surprised Hanfu | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_4090.mp4) |
| Imp Horns · Bat Wings Catgirl | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_4090.mp4) |
| Wink & Paw Wave · Puppy | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_4090.mp4) |
| Live Stage Singing | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_singing_06_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_singing_06_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_singing_06_4090.mp4) |
| Expressive Close-Up | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_emotion_01_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_emotion_01_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_emotion_01_4090.mp4) |
| Cinematic Dialogue | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_open_film_06_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_open_film_06_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_open_film_06_4090.mp4) |

</details>

<a id="performance"></a>
## ⚡ Real-Time Inference Performance

This repository open-sources **Joi C1-Avatar Turbo** for consumer GPUs, alongside our upcoming **Standard** and **Pro** tiers:

| Model | GPU configuration | Resolution | Generation speed | Availability |
| --- | --- | --- | --- | --- |
| **Joi C1-Avatar Turbo** | 1 × RTX 4090 / 50-series (≥ 16 GB) | **360p → 720p** | Real-time (**24–29 fps**) | Open-source (this repo) |
| **Joi C1-Avatar** (Standard) | 1 × H800 / H100 / H200 | **360p → 720p** (requires Joi-Refiner) | Real-time (**25 fps**) | Coming soon |
| **Joi C1-Avatar Pro** | Cloud service | High-definition | Real-time | Coming soon |

See [**`docs/configs.md`**](docs/configs.md) for the complete per-GPU real-time preset guide (**RTX 4090 / 4090 D**, **RTX 50-series 16 GB**, **RTX 5090 D**, and **RTX 5090**), standalone JSON configs, and bundled test examples (or run `python run.py presets` to auto-detect your GPU).

<!-- BEGIN:PRESET_MATRIX -->
<details>
<summary><b>Per-GPU real-time preset quick table (RTX 4090 / 50-series 16 GB / 5090 D / 5090) &amp; test commands</b></summary>

Only real-time (≥ 24 FPS) presets are listed below. See [**`docs/configs.md`**](docs/configs.md) for full JSON parameters, VRAM notes, and all bundled examples, or run `python run.py presets` to auto-detect your GPU.

| GPU Tier | Default Real-Time Preset | Output & Speed | Same-GPU Real-Time Alternatives | Quick Test Command |
| --- | --- | --- | --- | --- |
| **RTX 4090 / 4090 D (24 GB, SM89)** | [`rtx4090_720p_square`](configs/presets/rtx4090_720p_square.json) | 720×720 · 24–27 FPS | [`rtx4090_540p_rect`](configs/presets/rtx4090_540p_rect.json) (Need 16:9 landscape or 9:16 portrait output, or higher FPS (~29 FPS)); [`native_448p_square`](configs/presets/native_448p_square.json) (Lightweight native square without SR (skips 10 GiB ReCaVSR weights, lower VRAM)) | `python run.py infer --preset rtx4090_720p_square --example hanfu_star_eyes` |
| **RTX 50-series 16 GB (RTX 5080 / 5070 Ti, SM120)** | [`rtx50_16g_540p`](configs/presets/rtx50_16g_540p.json) | 960×528 / 528×960 / 528×528 · 26–29 FPS | [`native_448p_square`](configs/presets/native_448p_square.json) (Prefer native 448x448 square without SR (even lower VRAM and latency)); [`native_352p`](configs/presets/native_352p.json) (Minimum VRAM / lowest-latency native 352p without SR) | `python run.py infer --preset rtx50_16g_540p --example stage_singing_16x9` |
| **RTX 5090 D (32 GB, SM120, 2375 TOPS)** | [`rtx5090d_720p`](configs/presets/rtx5090d_720p.json) | 1280×720 / 720×1280 / 720×720 · 27.1 FPS steady (640.2 ms median chunk) | [`native_448p_square`](configs/presets/native_448p_square.json) (Skip ReCaVSR-5B weights with ultra-fast native 448x448 square (no SR, 29+ FPS)); [`native_352p`](configs/presets/native_352p.json) (Skip ReCaVSR-5B weights with lowest-latency full-aspect native 352p (no SR, 29+ FPS)) | `python run.py infer --preset rtx5090d_720p --example hanfu_star_eyes` |
| **RTX 5090 (32 GB, SM120, 3352 TOPS)** | [`rtx5090_720p_full`](configs/presets/rtx5090_720p_full.json) | 1280×720 / 720×1280 / 720×720 · 25–27 FPS steady (Full-44L) | [`rtx5090d_720p`](configs/presets/rtx5090d_720p.json) (Higher FPS headroom and lower latency (full-aspect 720p, 5090 D schedule + NVENC, 27+ FPS)); [`native_448p_square`](configs/presets/native_448p_square.json) (Skip ReCaVSR-5B weights with ultra-fast native 448x448 square (no SR, 29+ FPS)); [`native_352p`](configs/presets/native_352p.json) (Skip ReCaVSR-5B weights with lowest-latency full-aspect native 352p (no SR, 29+ FPS)) | `python run.py infer --preset rtx5090_720p_full --example hanfu_star_eyes` |

</details>
<!-- END:PRESET_MATRIX -->

<a id="architecture"></a>
## 🧩 Architecture & Components

Joi C1-Avatar uses a unified **causal chunk-by-chunk streaming architecture**: a reference portrait and multimodal prompt anchor the subject's identity and scene, a few-step causal H3 LipSync backbone synthesizes consecutive 17-frame audio-conditioned chunks with anchored sliding KV caches and periodic clean-KV refresh, and a streaming video decoder paired with super-resolution / refinement delivers real-time video frames with minimal latency.

<!-- Optional: add docs/gallery/architecture.png diagram here -->

| Component | Role |
| --- | --- |
| **Inference Engine** ([`run.py`](run.py), [`scripts/`](scripts/), [`configs/`](docs/configs.md)) | Single-GPU causal streaming runtime (W4A8 / on-the-fly NVFP4 on RTX 50-series, FlashAttention auto-selection `FA4 → FA3 → FA2 → SDPA`, `TAEH3` decoder, `ReCaVSR-5B` 720p SR, and lightweight `1.5×` `sr528` SR), driven by standalone per-GPU JSON presets ([`docs/configs.md`](docs/configs.md)). |
| **CPU Text Encoder & Conditioning Cache** ([`avatar/h3/prompt_cpu.py`](avatar/h3/prompt_cpu.py), [`avatar/h3/prompt_cpu_amd.py`](avatar/h3/prompt_cpu_amd.py), [`avatar/h3/prompt_cache.py`](avatar/h3/prompt_cache.py)) | Resident CPU Qwen3-VL-32B acceleration with automatic ISA/topology routing (Intel AMX / AVX-512 oneDNN `u8s8` VNNI, AMD Zen3 native AVX2 `W4A16`, 2-socket NUMA `TP=2`, and `bench-cpu` fallback gate), plus SQLite WAL `FeatureCache`, Prefix-Trie rolling KV cache, and async disk-backed H3 Prefix KV caching. |
| **Local Studio & Live WebSocket** ([`scripts/serve_turbo.py`](scripts/serve_turbo.py), [`docs/service.md`](docs/service.md)) | Browser Studio (`/`), continuous interactive Live player (`/live`), and real-time streaming WebSocket (`/v1/realtime/video`) with live speech/prompt updates, `/api/presets`, and one-click bundled test examples. |
| **DSH Voice Companion** ([`assistant/`](assistant/README_en.md)) | Optional CPU-only floating avatar plugin for DeepSeek Harness (plus standalone browser mode `/avatar`) with Silero VAD, SenseVoice ASR, Mem0 memory, screen vision, and desktop control. |

<a id="prompting"></a>
## ✍️ Prompting Guidelines

**Well-structured motion prompts directly determine gesture naturalness, facial expressiveness, and long-horizon stability.** Keep **1–2 clear actions per 5 seconds** and preserve consistent subject/scene descriptions across prompt updates.

See our full bilingual prompt guide ([**`docs/prompts.md`**](docs/prompts.md)) — distilled from **151 real Turbo test runs** covering speech, expressions, hand gestures, ambient VFX, AI agent states, stylized pets, and an identity-locking prompt template.

<details>
<summary><b>Verified Turbo motion prompt examples</b></summary>

| Category | Verified English prompt |
| --- | --- |
| **Speech + Greeting** | `She waves happily at the camera with a bright smile, her eyes crinkling into crescents.` |
| **Speech + Explaining** | `She nods earnestly while speaking, gesturing with both hands in front of her chest to explain, raising her index finger when emphasizing a key point.` |
| **Gesture (Peace + Wink)** | `She happily raises a hand in a peace sign, tilts her head with a playful wink, and flashes a sweet smile.` |
| **VFX (Cherry Blossoms)** | `Pink-and-white cherry blossom petals drift slowly down across the frame as she reaches out to catch them, looking up in delight with soft sparkles glowing around her.` |
| **Agent Idle** | `She keeps a subtle natural breathing rhythm, blinking occasionally and looking gently toward the camera.` |
| **Agent Eureka** | `Her eyes suddenly light up as she lifts her head, raises an index finger, and breaks into a bright smile as if struck by a great idea.` |

</details>

<a id="quick-start"></a>
## 🚀 Quick Start

<table>
  <thead>
    <tr>
      <th rowspan="2">Mode</th>
      <th rowspan="2">What you get</th>
      <th colspan="2">Hardware</th>
      <th rowspan="2">Entry point</th>
    </tr>
    <tr>
      <th>GPU</th>
      <th>System</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Studio &amp; Live</b></td>
      <td>Web UI for clip generation (<code>/</code>), continuous live streaming (<code>/live</code>), and WebSocket API</td>
      <td rowspan="2">1 × RTX 4090 (24 GB) or RTX 50-series (≥ 16 GB, SM ≥ 8.9)</td>
      <td rowspan="2">Windows x64 or Linux x86_64 (glibc ≥ 2.32), CPython 3.11, CUDA 12.8 driver</td>
      <td><code>python run.py serve --open</code></td>
    </tr>
    <tr>
      <td><b>Offline CLI</b></td>
      <td>Generate a lip-synced MP4 &amp; timing report directly from portrait + audio + prompt</td>
      <td><code>python run.py infer ...</code></td>
    </tr>
    <tr>
      <td><b>DSH Companion</b></td>
      <td>Floating voice digital human + screen vision &amp; desktop control (<a href="assistant/README_en.md">guide</a>)</td>
      <td>CPU-only (connects to local or remote Turbo WebSocket)</td>
      <td>macOS / Windows / Linux</td>
      <td><code>bash assistant/install.sh</code></td>
    </tr>
  </tbody>
</table>

### 1. Install environment & prepare weights

```bash
# Create isolated .venv with PyTorch 2.8, Triton, Comfy Kitchen, and FlashAttention
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload

# Activate environment (Linux/Bash; on Windows PowerShell run: .\.venv\Scripts\Activate.ps1)
source .venv/bin/activate

# Download and SHA-256-verify Turbo weights and required upstream components
python run.py assets prepare --scope upload
```

### 2. Inspect GPU presets & launch Studio, Live Streaming, or CLI

```bash
# Inspect real-time presets recommended for your GPU (full reference in docs/configs.md)
python run.py presets

# (Optional) Benchmark CPU text-encoder backends (Intel VNNI / AMD Zen3 W4A16 / NUMA TP=2 / BF16 fallback)
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py bench-cpu --scope upload

# Start Studio (http://127.0.0.1:8834/), Live (/live), and WebSocket (ws://127.0.0.1:8834/v1/realtime/video)
python run.py serve --open

# Quick smoke test with a GPU preset & bundled example (or pass a custom JSON via --config)
python run.py infer --preset rtx4090_720p_square --example hanfu_star_eyes

# Or generate a lip-synced MP4 directly from your own portrait, speech, and prompt
python run.py infer --image portrait.png --audio speech.wav \
  --prompt "She waves happily at the camera with a bright smile, her eyes crinkling into crescents."
```

See [**`docs/configs.md`**](docs/configs.md) for all per-GPU real-time presets and bundled test examples. For subsequent runs, use `launch.bat` on Windows or `bash launch.sh --serve` on Linux. Pass `--host 0.0.0.0` only on a trusted LAN.

<details>
<summary><b>Model weights, custom directory (<code>JOI_MODEL_ROOT</code>), verification, and offline setup</b></summary>

`prepare` automatically fetches and SHA-256-verifies required weights into `JOI_MODEL_ROOT` (default `../joi-avatar-models`):

| Source | Required files | Local path |
| --- | --- | --- |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | [Turbo H3 · W4A8](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/turbo/avatar.pt) & [H3-fine-tuned TAEH3](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/taeh3.safetensors) (optional 720p SR weights in [weight guide](docs/weights.md)) | `weights/turbo/` & `weights/` |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | Video VAE, audio VAE, processor files & text shard 14 | `models/MiniMax-H3/` |
| [Unsloth Qwen3-VL-32B](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) | `Qwen3-VL-32B-Instruct-Q4_K_M.gguf` (converted locally to 51 layer files) | `models/` |
| [Qualcomm AIMET Model Zoo](https://github.com/quic/aimet-model-zoo) | `QuickSRNet_Small 1.5×` (BSD 3-Clause, auto-converted locally for 540p) | `weights/` |

- Set `export JOI_MODEL_ROOT="$HOME/models/joi-avatar"` (Linux) or `$env:JOI_MODEL_ROOT = 'D:\models\joi-avatar'` (PowerShell) before running `prepare`.
- Run `python run.py assets prepare --scope upload --upstream-only` to prepare only third-party assets, or `python run.py assets verify --scope upload` to re-verify digests.
- See [**`docs/weights.md`**](docs/weights.md) and [**`requirements/`**](requirements/README.md) for manual download commands, directory layouts, mirrors (`JOI_HF_REPO` / `JOI_HF_REVISION`), and offline installation.

</details>

<a id="ai-assistant-setup"></a>
## 🤖 AI Assistant Setup

Open this repository in any coding agent or skill-capable AI assistant and invoke the bundled skills for automated installation, verification, and launch:

| Skill | File | Scope |
| --- | --- | --- |
| `$setup-joi-avatar-turbo` | [skills/setup-joi-avatar-turbo/SKILL.md](skills/setup-joi-avatar-turbo/SKILL.md) | Single-GPU **Joi C1-Avatar Turbo** runtime, Studio, Live player, and real-time WebSocket |
| `$setup-joi-avatar-dsh` | [skills/setup-joi-avatar-dsh/SKILL.md](skills/setup-joi-avatar-dsh/SKILL.md) | CPU-only **DSH Desktop / CLI Web** voice avatar plugin & local bridge (`assistant/`) |

<details>
<summary><b>Copy-paste prompts &amp; bootstrap commands for AI assistants</b></summary>

**1. Model inference service (`$setup-joi-avatar-turbo`)**

> Read `skills/setup-joi-avatar-turbo/SKILL.md` and set up Joi C1-Avatar Turbo on one GPU using the upload scope and the GPU's default profile (RTX 4090 defaults to square 720×720 `recavsr720`; pass `--profile sr528` if 16:9 / 9:16 rectangular output is required). Check the environment, disk and existing files, install dependencies, prepare the weights and verify SHA-256 and CUDA. Generate a clip from `portrait.png` and `speech.wav` through the local service. Decode it fully and check audio, frame count and output resolution. Once it passes, start the studio in the background and check health, readiness, the home page, the live page and the WebSocket endpoint. Return the local studio/live links, real-time WebSocket URL (`ws://<host>:<port>/v1/realtime/video`) for the DSH plugin, PID, stop command, MP4 and report paths, generation fps and peak VRAM. Identify any failed step. If access is restricted, ask me to sign in locally.

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --image portrait.png --audio speech.wav
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload
```

**2. DSH voice avatar plugin (`$setup-joi-avatar-dsh`)**

> Read `skills/setup-joi-avatar-dsh/SKILL.md` and install the `assistant/` DSH voice avatar plugin on this machine. Run `plan` first, install the isolated CPU environment and Silero VAD, configure `H3_WS_URL` to `ws://127.0.0.1:8834/v1/realtime/video` (or my remote WebSocket URL), link the plugin into DSH (or print the `assistant/plugin` path for DSH Desktop), and run `diagnose --probe-url` to verify WebSocket connectivity.

```bash
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install --h3-url ws://127.0.0.1:8834/v1/realtime/video
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

</details>

## 🗺️ TODO

- [ ] **Joi C1-Avatar (Standard)** — Release the Standard edition code and weights (`1 × H800 / H100 / H200`, `360p → 720p`, 25 fps, with **Joi-Refiner**).
- [ ] **Joi-Refiner** — Release the Joi-Refiner real-time video super-resolution & refinement code and weights.
- [ ] **Lower-VRAM GPU support** — Support consumer GPUs with lower VRAM (< 16 GB).

## 🤝 Acknowledgements

We thank the following projects and contributors. See [third-party notices](THIRD_PARTY_NOTICES.md) for licenses and modifications.

| Project | Contribution |
| --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | Base video model, audio and video encoders and inference implementation |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [Unsloth](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | Multimodal encoding, quantized weights and GGUF reader |
| [TAEHV](https://github.com/madebyollin/taehv) | TAEH3 lightweight video decoder architecture and base checkpoint (MIT; fine-tuned on H3 latents by Joi) |
| [QuickSRNet](https://github.com/quic/aimet-model-zoo) | Lightweight 1.5× video super-resolution (BSD 3-Clause) |
| [ReCaVSR](https://github.com/kopperx/ReCaVSR) · [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Causal streaming video super-resolution & FlashDecoder-S architecture (Apache-2.0; fine-tuned 720p weights by Joi) |
| [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Triton](https://github.com/triton-lang/triton) | Quantized matrix operations, attention and fused kernels |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | Reference architecture for the `assistant/` desktop computer-use engine |

<!-- Community QR temporarily hidden
## 💬 Community

Scan the QR code below to join the **Joi-C1-Avatar** WeChat community group for discussions, deployment help, and updates.

<p align="center">
  <img src="docs/gallery/wechat_group_qr.jpg" width="240" alt="Joi-C1-Avatar WeChat Group QR Code">
</p>
-->

## 📚 Citation

If you find **Joi C1-Avatar** helpful in your research or projects, please consider citing our paper ([arXiv:2612.35768](https://arxiv.org/abs/2612.35768)):

```bibtex
@misc{li2026joic1realtimecausal,
  title         = {Joi C1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence},
  author        = {Zhengjia Li and Mingjun Zhao and Xiaopeng Sun and Siqi Chen and Jie Yang and Haolan Chen and Yanyifan Wang and Zhehao Fan and Jia He and Xiangheng He and Junjie Zhang and Wenbin Liu and Jinbo Huang and Wenqi Wang and Peng Cao and Jian Tang and Jiang Bian and Zang Li and Yu Xu},
  year          = {2026},
  eprint        = {2612.35768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35768}
}
```

## ⚖️ Licensing and Distribution

**Code and models ship separately.**

- **Original Joi code** is available under the [Apache License 2.0](LICENSE_Code.txt) (see also [LICENSE](LICENSE)). This covers independently authored code in the [CLI](run.py), [studio frontend](scripts/studio/), [setup tools](skills/setup-joi-avatar-turbo/), [weight packager](tools/stage_weights.py), and 720p super-resolution runtime integration (`avatar/h3/recavsr720.py`), as well as Joi's fine-tuned Apache-2.0 `weights/recavsr_720p/` weights hosted on Hugging Face.
- **MiniMax H3 materials and derivatives** remain subject to the [MiniMax H3 Community License Agreement and Acceptable Use Policy](LICENSE-Model.txt) (upstream copy in [licenses/MiniMax-H3.txt](licenses/MiniMax-H3.txt)). The Apache grant does not cover H3-licensed inference code or its modifications, the original H3 weights or the derived Turbo checkpoint. The H3 agreement excludes the EU, UK, Republic of Korea and US from its applicable territory. Review its commercial, attribution and redistribution requirements before use.
- **Third-party components** (including vendored Apache-2.0 ReCaVSR / Wan2.2 inference modules under `avatar/h3/recavsr/`) retain their original licenses and source notices. See [NOTICE](NOTICE) and [third-party attributions](THIRD_PARTY_NOTICES.md).

Use portraits and speech with permission and clearly label generated media.

## Star History

<a href="https://star-history.com/#Tencent/Joi-C1-Avatar&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
 </picture>
</a>
