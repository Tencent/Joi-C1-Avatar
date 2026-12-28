<h1 align="center"><a href="https://joi.qq.com/"><img src="docs/gallery/joi-avatar.webp" width="100%" alt="JOI Avatar — illustrated digital human and voice waveform"></a></h1>
<h3 align="center">Real-time, audio-driven avatars</h3>

<p align="center">
  <a href="https://github.com/Tencent/Joi-C1-Avatar/stargazers"><img src="https://img.shields.io/github/stars/Tencent/Joi-C1-Avatar?style=flat&amp;logo=github&amp;label=Stars&amp;color=1F2328" alt="GitHub stars"></a>
  <a href="https://joi.qq.com/"><img src="https://img.shields.io/badge/Project-joi.qq.com-1478E8?style=flat" alt="JOI project page"></a>
  <a href="https://huggingface.co/tencent/Joi-C1-Avatar"><img src="https://img.shields.io/badge/Hugging%20Face-Turbo-F3B61F?logo=huggingface&amp;logoColor=white" alt="Hugging Face weights"></a>
  <a href="https://joi.qq.com/#demos"><img src="https://img.shields.io/badge/Watch-Video%20Gallery-7954D1?logo=youtube&amp;logoColor=white" alt="Project videos"></a>
  <a href="LICENSE_Code.txt"><img src="https://img.shields.io/badge/JOI%20Code-Apache%202.0-187C70" alt="JOI code · Apache License 2.0"></a>
  <a href="LICENSE-Model.txt"><img src="https://img.shields.io/badge/Model-MiniMax%20H3-495C82" alt="Model · MiniMax H3 Community License"></a>
</p>

<p align="center"><b>English</b> · <a href="README_zh-CN.md">简体中文</a>　 · 　<a href="#install-and-launch-with-an-ai-assistant">AI setup &amp; skills</a> · <a href="#quick-start">Quick start</a> · <a href="docs/prompts.md">Prompt guide</a> · <a href="docs/weights.md">Weight guide</a> · <a href="docs/service.md">Local API</a></p>

Give **JOI Avatar** a portrait and a voice recording. Generate a lip-synced MP4, or start a live session and change the speech or motion prompt as the avatar performs. The available Turbo runtime is powered by MiniMax H3.

- **JOI C1-Avatar Turbo** — Real-time consumer-GPU edition supporting **RTX 4090 (24 GB)** and **RTX 50-series GPUs (≥ 16 GB VRAM)**, delivering fast generation with high visual quality.
- **JOI C1-Avatar (Standard)** — High-definition 1080p real-time edition for **dual H800** GPUs.
- **JOI C1-Avatar Pro** — Cloud service (**Coming soon**).

**Code and models ship separately.** The JOI team independently develops the CLI, local studio, setup and verification tools under the [Apache License 2.0](LICENSE_Code.txt). The inference pipeline uses MiniMax H3. H3 materials and the [Turbo weights](https://huggingface.co/tencent/Joi-C1-Avatar) are subject to the [MiniMax H3 Community License](LICENSE-Model.txt).

## Real-time inference performance

| Model | GPU configuration | Resolution | Generation speed | Availability |
| --- | --- | --- | --- | --- |
| **JOI C1-Avatar Turbo** | 1 × RTX 4090 / 50-series (≥ 16 GB)<br>1 × RTX 5090 | **540p**<br>**360p → 720p** | Real-time (**29 fps**)<br>Real-time (**25 fps**) | Open-source (this repo) |
| **JOI C1-Avatar** (Standard) | 2 × H800 | **360p → 1080p** (requires JOI-Refiner) | Real-time (**28 fps**) | Coming soon |
| **JOI C1-Avatar Pro** | Cloud service | High-definition | Real-time | Coming soon |

<p align="center"><a href="https://joi.qq.com/#tiers"><b>▶ Click here for more visual results (joi.qq.com/#tiers) ↗</b></a></p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_stylized.webp" width="90%" alt="Pro (1080p) · Standard (1080p) · 5090 Turbo (720p) · 4090 Turbo (540p) — Stylized avatar comparison"></a>
</p>

<p align="center">
  <a href="https://joi.qq.com/#tiers"><img src="docs/gallery/tier_compare_realistic.webp" width="90%" alt="Pro (1080p) · Standard (1080p) · 5090 Turbo (720p) · 4090 Turbo (540p) — Live stage singing comparison"></a>
</p>

<details>
<summary><b>Direct links to all 6 curated multi-tier clips</b></summary>

| Clip | Aspect | Pro (1080p) | Standard (1080p) | 5090 Turbo (720p) | 4090 Turbo (540p) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Star Eyes · Surprised Hanfu | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/hanfu_02_star_eyes_4090.mp4) |
| Imp Horns · Bat Wings Catgirl | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/catgirl_01_devil_4090.mp4) |
| Wink & Paw Wave · Puppy | 1:1 | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_pro.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/puppy_05_hearts_wink_4090.mp4) |
| Live Stage Singing | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_singing_06_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_singing_06_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_singing_06_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_singing_06_4090.mp4) |
| Expressive Close-Up | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_emotion_01_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_emotion_01_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_emotion_01_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_emotion_01_4090.mp4) |
| Cinematic Dialogue | 16:9 | [▶ Watch](https://joi.qq.com/assets/gallery/G_open_film_06_1080p.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_open_film_06_standard.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_open_film_06_5090.mp4) | [▶ Watch](https://joi.qq.com/assets/tiers/G_open_film_06_4090.mp4) |

</details>

## Repositories and weights

**This repository currently provides JOI C1-Avatar Turbo for RTX 4090 (24 GB) and RTX 50-series GPUs (≥ 16 GB VRAM).**

The local code checkout contains the inference runtime; setup downloads the required model files from their respective sources and verifies their [SHA-256 digests](scripts/turbo_assets.json). The Turbo weights are hosted at [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) on Hugging Face, or you can place your own locally verified Turbo weights under `JOI_MODEL_ROOT`.

| Source | Required files | Destination under the model directory |
| --- | --- | --- |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | [H3 · W4A8](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/turbo/avatar.pt) & [H3-fine-tuned TAEH3](https://huggingface.co/tencent/Joi-C1-Avatar/blob/main/weights/taeh3.safetensors) (fine-tuned by JOI on H3 latents to fix upstream cyan/blue teeth color cast & facial artifacts); optional 720p SR weights (see [weight guide](docs/weights.md)) | `weights/turbo/` & `weights/` |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | [Video VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/vae), [audio VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/audio_vae), [processor files and text shard 14](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/text_encoder) | `models/MiniMax-H3/` |
| [Unsloth Qwen3-VL-32B](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) | [Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF/blob/b9262a359f54dead8e2609f6146e2fc3398fd0d9/Qwen3-VL-32B-Instruct-Q4_K_M.gguf) | `models/` |
| [Qualcomm AIMET Model Zoo](https://github.com/quic/aimet-model-zoo) | [QuickSRNet_Small 1.5×](https://github.com/quic/aimet-model-zoo/releases/download/phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar) (BSD 3-Clause, auto-converted locally for default 540p `sr528`) | `weights/` |

The Turbo backbone (`weights/turbo/avatar.pt`) is paired with JOI's H3-fine-tuned `taeh3.safetensors` decoder (replaces the original upstream TAEH3 checkpoint which showed cyan/blue teeth color casts on H3 latents, and `prepare` auto-upgrades older copies). At first setup the installer extracts the vision tower from H3 shard 14 and builds a local layer cache from the pre-quantized Unsloth GGUF. You can skip the full H3 backbone, text shards 1–13 and a separate Qwen projector. For optional 720p super-resolution weights and setup details, see the [weight guide](docs/weights.md).

<details>
<summary><b>Manual installation, existing models and offline machines</b></summary>

Use the following layout under `JOI_MODEL_ROOT`, which defaults to `../joi-avatar-models` from the checkout. For downloads on another computer, see the [pinned commands and file list](docs/weights.md).

```text
joi-avatar-models/
├── weights/
│   ├── taeh3.safetensors
│   ├── quicksrnet_small_1.5x.safetensors
│   ├── recavsr_720p/          # optional 720p SR weights (see docs/weights.md)
│   └── turbo/
│       └── avatar.pt
└── models/
    ├── MiniMax-H3/
    │   ├── vae/
    │   ├── audio_vae/
    │   └── text_encoder/
    ├── Qwen3-VL-32B-Instruct-Q4_K_M.gguf
    └── qwen_text_encoder/
        └── llm_layers/
```

The installer verifies existing files before use. After verification you can move the GGUF to backup storage. Keep all 51 generated layer files. Set `JOI_HF_REPO` and `JOI_HF_REVISION` together only for a compatible mirror pinned to a 40-character commit.

</details>

## Install and launch with an AI assistant

Clone this project to a local directory and open that directory in an assistant that can run local commands. This repository bundles two companion skills — one for the GPU model service and one for the CPU DSH voice avatar plugin. In a skill-capable assistant, invoke them directly by name; otherwise ask the assistant to read the corresponding `SKILL.md` and follow its steps.

| Skill | File | Scope |
| --- | --- | --- |
| `$setup-joi-avatar-turbo` | [skills/setup-joi-avatar-turbo/SKILL.md](skills/setup-joi-avatar-turbo/SKILL.md) | Single-GPU RTX 4090 / RTX 50-series (≥ 16 GB VRAM, SM ≥ 8.9) **JOI C1-Avatar Turbo** runtime, Studio, Live player, and real-time WebSocket (`ws://<host>:<port>/v1/realtime/video`) |
| `$setup-joi-avatar-dsh` | [skills/setup-joi-avatar-dsh/SKILL.md](skills/setup-joi-avatar-dsh/SKILL.md) | CPU-only **DSH Desktop / CLI Web** voice avatar plugin and local bridge (`assistant/`), connecting to the Turbo WebSocket endpoint |

### 1. Model inference service (`$setup-joi-avatar-turbo`)

Replace the example paths with media you have permission to use.

> Read `skills/setup-joi-avatar-turbo/SKILL.md` and set up JOI C1-Avatar Turbo on one GPU using the upload scope and default 540p output. Check the environment, disk and existing files, install dependencies, prepare the weights and verify SHA-256 and CUDA. Generate a clip from `portrait.png` and `speech.wav` through the local service. Decode it fully and check audio, frame count and output resolution. Once it passes, start the studio in the background and check health, readiness, the home page, the live page and the WebSocket endpoint. Return the local studio/live links, real-time WebSocket URL (`ws://<host>:<port>/v1/realtime/video`) for the DSH plugin, PID, stop command, MP4 and report paths, generation fps and peak VRAM. Identify any failed step. If access is restricted, ask me to sign in locally.

`setup` installs the environment, prepares and verifies the models and tests inference through a temporary service that exits after the test. Use `serve` to keep the studio running. Use CPython 3.11 for a new install. Add `--current` to reuse a compatible environment. Run `hf auth login` locally for restricted model access.

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --image portrait.png --audio speech.wav
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload
```

Run the checks below in another terminal. For an existing installation, use `verify` to recheck files and CUDA, or `smoke` with the same media arguments to repeat only the inference test.

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload
```

[Studio](http://127.0.0.1:8834/) · [Live](http://127.0.0.1:8834/live) · Real-time WebSocket `ws://127.0.0.1:8834/v1/realtime/video` (pass `--host 0.0.0.0` for LAN clients) · Press Ctrl+C in the server terminal to stop. Without test media, follow the manual setup below and leave the inference check pending.

### 2. DSH voice avatar plugin (`$setup-joi-avatar-dsh`)

Install the CPU-only DSH plugin and point it at the WebSocket URL printed by step 1 (or any remote H3 WebSocket endpoint). Enter your DeepSeek API Key inside the plugin mini window rather than pasting it in chat.

> Read `skills/setup-joi-avatar-dsh/SKILL.md` and install the `assistant/` DSH voice avatar plugin on this machine. Run `plan` first, install the isolated CPU environment and Silero VAD, configure `H3_WS_URL` to `ws://127.0.0.1:8834/v1/realtime/video` (or my remote WebSocket URL), link the plugin into DSH (or print the `assistant/plugin` path for DSH Desktop), and run `diagnose --probe-url` to verify WebSocket connectivity.

```bash
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py plan
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py install --h3-url ws://127.0.0.1:8834/v1/realtime/video
python3 skills/setup-joi-avatar-dsh/scripts/bootstrap.py diagnose --probe-url
```

## Quick start

Use **CPython 3.11**, Windows x64 or Linux x86_64, and an NVIDIA driver compatible with CUDA 12.8. The Linux FlashAttention wheel needs glibc 2.32 or later. The steps below assume a local checkout of this repository.

### 1. Get the code and install dependencies

Clone this project to your local machine and open a terminal at the repository root. The setup skill installs the pinned CUDA stack. Manual package lists are grouped under [`requirements/`](requirements/README.md).

```bash
# Run from the local repository root.
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload
```

`plan` reports missing files and disk space without downloading anything. `install` creates `.venv` and installs PyTorch 2.8, Triton, Comfy Kitchen, the HTTP/WebSocket stack, and a verified FlashAttention 2 wheel. On Windows it uses triton-windows and a community FlashAttention wheel. At runtime, attention automatically selects the highest supported backend for the GPU architecture (`FA4 → FA3 → FA2 → SDPA`, SM ≥ 8.9).

### 2. Activate the environment and prepare the weights

Run the block for your system. Set `JOI_MODEL_ROOT` in the same terminal if you want to use a different drive.

**Windows · PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
# Optional
# $env:JOI_MODEL_ROOT = 'D:\models\joi-avatar'
```

**Linux · Bash**

```bash
source .venv/bin/activate
# Optional
# export JOI_MODEL_ROOT="$HOME/models/joi-avatar"
```

Run the command below to download and verify all required weights (only run `hf auth login` beforehand if your mirror or gated upstream requires authentication):

```bash
python run.py assets prepare --scope upload
```

To prepare only the upstream components without downloading Turbo weights yet, run `python run.py assets prepare --scope upload --upstream-only`.

### 3. Generate a video

```bash
python run.py serve --open
```

- **[Studio](http://127.0.0.1:8834/)** — select **Upload Media**, add a portrait and a voice recording, then click **Generate Video** to download the MP4 and timing report (automatically switches between English and Chinese UI with an in-app **EN / 中文** toggle).
- **[Live](http://127.0.0.1:8834/live)** — start a looping session, update speech or the motion prompt, then click **Stop** to release the GPU.
- **[Local API & WebSocket](docs/service.md)** — integrate clip generation, HTTP live sessions, or the real-time WebSocket endpoint (`ws://127.0.0.1:8834/v1/realtime/video`, directly compatible with the `assistant/` DSH plugin). Listens on loopback by default (use `--host 0.0.0.0` on a trusted LAN) and runs one GPU job at a time.

For later sessions use `launch.bat` on Windows or `bash launch.sh --serve` on Linux. For a single clip without a browser, replace the two filenames below with your own media.

```bash
python run.py infer --image portrait.png --audio speech.wav --prompt "She waves happily at the camera with a bright smile, her eyes crinkling into crescents."
```

Find the MP4 and JSON report in `outputs/turbo/`. The studio also keeps uploads and conditioning caches in `outputs/`. Remove sensitive media when you are done.

### 4. Verified Turbo prompt examples

Tested across 151 Turbo runs (`sr528` 540p + JOI H3-fine-tuned TAEH3). Keep **1–2 actions per 5 s** for reliable motion; see [docs/prompts.md](docs/prompts.md) for the full bilingual prompt library (speech, expressions, gestures, VFX, AI agent states, stylized pets, and the structured identity-locking template):

| Category | Verified English prompt |
| --- | --- |
| **Speech + Greeting** | `She waves happily at the camera with a bright smile, her eyes crinkling into crescents.` |
| **Speech + Explaining** | `She nods earnestly while speaking, gesturing with both hands in front of her chest to explain, raising her index finger when emphasizing a key point.` |
| **Gesture (Peace + Wink)** | `She happily raises a hand in a peace sign, tilts her head with a playful wink, and flashes a sweet smile.` |
| **VFX (Cherry Blossoms)** | `Pink-and-white cherry blossom petals drift slowly down across the frame as she reaches out to catch them, looking up in delight with soft sparkles glowing around her.` |
| **Agent Idle** | `She keeps a subtle natural breathing rhythm, blinking occasionally and looking gently toward the camera.` |
| **Agent Eureka** | `Her eyes suddenly light up as she lifts her head, raises an index finger, and breaks into a bright smile as if struck by a great idea.` |

<details>
<summary><b>Verify an installation or run a cached example</b></summary>

```bash
python run.py assets status
python run.py assets verify --scope upload
```

Cached demos are optional and distributed separately. If you already have `cache/validation/sample-00000004.pt`, you can run the following lightweight setup without Qwen or the H3 encoders.

```bash
python run.py assets prepare --scope demo --case 04
python run.py infer --case 04 --cycles 3
```

</details>

## DSH Desktop Voice Avatar Assistant Plugin

[`assistant/`](assistant/README_en.md) is an optional **CPU-only** voice digital human companion plugin and local WebSocket bridge built for **DeepSeek Harness (DSH Desktop / CLI Web — an AI desktop/web agent harness)**, and also ships a standalone browser mode (`/avatar`) that works without DSH:

<p align="center">
  <video src="docs/gallery/dsh_assistant_demo.mp4" poster="docs/gallery/dsh_assistant_demo_poster.webp" width="90%" controls playsinline>
    <a href="docs/gallery/dsh_assistant_demo.mp4"><img src="docs/gallery/dsh_assistant_demo_poster.webp" width="90%" alt="JOI Avatar DSH Desktop Assistant Demo"></a>
  </video>
</p>
<p align="center"><a href="docs/gallery/dsh_assistant_demo.mp4"><b>▶ Watch / Download DSH Voice Avatar Demo (MP4, ~2 MB)</b></a></p>

- **One-click setup**: run `bash assistant/install.sh` (or `assistant\install.bat` on Windows), or invoke the setup skill [`skills/setup-joi-avatar-dsh`](skills/setup-joi-avatar-dsh/SKILL.md), to create an isolated CPU `.venv`, install dependencies, download the Silero VAD ONNX model, and prepare local configuration.
- **Independent mini window**: opens in a Document Picture-in-Picture / popup window (can be pinned on top even before starting) so it stays alongside your DSH chat without blocking it.
- **First-frame-adapted H3 prompts**: upload any custom portrait first frame and automatically adapt the structured H3 prompt (`<Subject 1>`, `<Subject 2>`, clothing, scene, and action updates).
- **Mem0 long-term memory**: powered by `mem0ai` + local FastEmbed ONNX + embedded Qdrant, with a built-in memory management tab.
- **Desktop screen vision & computer use (inspired by [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive))**: local SenseVoice ASR, one-click screen vision, voice-switchable 3-way execution modes (`auto / gui / agent`), and a pure keyboard+mouse dual-mode (`FAST_ACTION` + `LOW_THINK_REFLECT`) macOS & Windows desktop controller with Append-Only Prefix Cache memory, pixel-coordinate red-crosshair calibration, push-to-steer voice correction, and `Esc` emergency stop.

See [Install and launch with an AI assistant](#install-and-launch-with-an-ai-assistant) for the `$setup-joi-avatar-dsh` skill and [assistant/README_en.md](assistant/README_en.md) ([中文指南](assistant/README.md)) for the full installation and usage guide.

## TODO

- [ ] **JOI C1-Avatar (Standard)** — Release the Standard edition code and weights (`2 × H800`, `360p → 1080p`, 28 fps, with **JOI-Refiner**).
- [ ] **JOI-Refiner** — Release the JOI-Refiner real-time video super-resolution & refinement code and weights.
- [ ] **Lower-VRAM GPU support** — Support consumer GPUs with lower VRAM (< 16 GB).

## Acknowledgements

We thank the following projects and contributors. See [third-party notices](THIRD_PARTY_NOTICES.md) for licenses and modifications.

| Project | Contribution |
| --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | Base video model, audio and video encoders and inference implementation |
| [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [Unsloth](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) | Multimodal encoding, quantized weights and GGUF reader |
| [TAEHV](https://github.com/madebyollin/taehv) | TAEH3 lightweight video decoder architecture and base checkpoint (MIT; fine-tuned on H3 latents by JOI) |
| [QuickSRNet](https://github.com/quic/aimet-model-zoo) | Lightweight 1.5× video super-resolution (BSD 3-Clause) |
| [ReCaVSR](https://github.com/kopperx/ReCaVSR) · [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Causal streaming video super-resolution & FlashDecoder-S architecture (Apache-2.0; fine-tuned 720p weights by JOI) |
| [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Triton](https://github.com/triton-lang/triton) | Quantized matrix operations, attention and fused kernels |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | Reference architecture for the `assistant/` dual-mode desktop computer-use engine (`FAST_ACTION` / `LOW_THINK_REFLECT`, Append-Only Prefix Cache memory, and red-crosshair calibration) |

## Licensing and distribution

- **Original JOI code** is available under the [Apache License 2.0](LICENSE_Code.txt) (see also [LICENSE](LICENSE)). This covers independently authored code in the [CLI](run.py), [studio frontend](scripts/studio/), [setup tools](skills/setup-joi-avatar-turbo/), [weight packager](tools/stage_weights.py), and 720p super-resolution runtime integration (`avatar/h3/recavsr720.py`), as well as JOI's fine-tuned Apache-2.0 `weights/recavsr_720p/` weights hosted on Hugging Face.
- **MiniMax H3 materials and derivatives** remain subject to the [MiniMax H3 Community License Agreement and Acceptable Use Policy](LICENSE-Model.txt) (upstream copy in [licenses/MiniMax-H3.txt](licenses/MiniMax-H3.txt)). The Apache grant does not cover H3-licensed inference code or its modifications, the original H3 weights or the derived Turbo checkpoint. The H3 agreement excludes the EU, UK, Republic of Korea and US from its applicable territory. Review its commercial, attribution and redistribution requirements before use.
- **Third-party components** (including vendored Apache-2.0 ReCaVSR / Wan2.2 inference modules under `avatar/h3/recavsr/`) retain their original licenses and source notices. See [NOTICE](NOTICE) and [third-party attributions](THIRD_PARTY_NOTICES.md).

Use portraits and speech with permission and clearly label generated media.

## Community

Scan the QR code below to join the **Joi-C1-Avatar** WeChat community group for discussions, deployment help, and updates.

<p align="center">
  <img src="docs/gallery/wechat_group_qr.jpg" width="260" alt="Joi-C1-Avatar WeChat Group QR Code">
</p>

## Citation

If you find **JOI C1-Avatar** helpful in your research or projects, please consider citing our paper ([arXiv:2612.35768](https://arxiv.org/abs/2612.35768)):

```bibtex
@misc{li2026joi1realtimecausal,
  title         = {Joi 1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence},
  author        = {Zhengjia Li and Mingjun Zhao and Xiaopeng Sun and Siqi Chen and Jie Yang and Haolan Chen and Yanyifan Wang and Zhehao Fan and Jia He and Xiangheng He and Junjie Zhang and Wenbin Liu and Jinbo Huang and Peng Cao and Jian Tang and Jiang Bian and Zang Li and Yu Xu},
  year          = {2026},
  eprint        = {2612.35768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35768}
}
```

## Star History

<a href="https://star-history.com/#Tencent/Joi-C1-Avatar&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Tencent/Joi-C1-Avatar&type=Date" />
 </picture>
</a>
