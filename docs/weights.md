# Joi C1-Avatar Turbo weight setup · 权重准备

[简体中文](../README_zh-CN.md) · [English](../README.md) · [SHA-256 manifest](../scripts/turbo_assets.json)

## Quick setup · 自动准备

Set `JOI_MODEL_ROOT` as shown in the README. For the default path, set it to `../joi-avatar-models` from the checkout. Run these commands in the checkout with the environment activated. The first command prepares only upstream components without downloading Joi weights; the second downloads and verifies the complete upload set (including Turbo) and checks CUDA. You can run the second command directly for a full setup.

按 README 设置 `JOI_MODEL_ROOT`（默认路径为代码仓库旁的 `../joi-avatar-models`）并激活环境，在代码仓库执行。第一条仅准备上游组件，暂不下载 Turbo 权重；第二条会自动下载并校验全部所需权重（含 Turbo）并检查 CUDA，常规部署可直接执行第二条。

```bash
python run.py assets prepare --scope upload --upstream-only
# Auto-selects the default profile for your GPU (RTX 4090 -> recavsr720 square 720p; non-4090 -> sr528):
python run.py assets prepare --scope upload
# Explicit 720p profile (RTX 4090 default square 720p, and RTX 5090 / 5090 D full-aspect 720p):
python run.py assets prepare --scope upload --profile recavsr720
# Explicit 540p profile (recommended on RTX 4090 when 16:9 / 9:16 rectangular output is required):
python run.py assets prepare --scope upload --profile sr528
```

For a cached demo, use `python run.py assets prepare --scope demo --case 04` with a separately obtained sample. Use `verify` in place of `prepare` to check local files without downloading.

已有预编码样例时，可用 `python run.py assets prepare --scope demo --case 04` 跳过所有 Qwen 和 H3 编码器。将 `prepare` 换成 `verify` 可仅校验本地文件。

### Hugging Face mirror fallback · Hugging Face 备用镜像

When `huggingface.co` fails with a network or timeout error during `prepare`, the installer automatically retries via `https://hf-mirror.com` and still checks every file against the pinned SHA-256 manifest. To use the mirror directly (for both `prepare` and manual `hf download`), set `HF_ENDPOINT` beforehand (or pass `--hf-endpoint https://hf-mirror.com` to `bootstrap.py`); set `JOI_HF_MIRROR=0` to disable automatic fallback.

自动准备阶段如遇 `huggingface.co` 网络超时或连接失败，会自动回退到公开备用镜像 `https://hf-mirror.com` 下载，且所有文件仍会经过固定 SHA-256 校验。如需直接走镜像（适用于自动准备与下方手动 `hf download`），可先设置 `HF_ENDPOINT`（或给 `bootstrap.py` 传 `--hf-endpoint https://hf-mirror.com`）；设置 `JOI_HF_MIRROR=0` 可关闭自动回退。

```bash
# Linux / Bash
export HF_ENDPOINT=https://hf-mirror.com
```

```powershell
# PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## Manual downloads · 手动下载

Use the exact revisions below. Start in the checkout with an activated environment and the `hf` CLI. To download on a separate machine, copy the resulting model directory to the target. No user code is imported from that directory.

下面给出可选的手动下载步骤。先从代码仓库切换到外部模型目录。命令使用已激活环境中的 `hf`，固定了版本和文件名。部署到另一台机器时保留相对路径。

```powershell
# PowerShell
if (-not $env:JOI_MODEL_ROOT) { $env:JOI_MODEL_ROOT = Join-Path (Split-Path $PWD.Path -Parent) "joi-avatar-models" }
New-Item -ItemType Directory -Force -Path $env:JOI_MODEL_ROOT | Out-Null
Push-Location $env:JOI_MODEL_ROOT
```

```bash
# Linux / Bash
export JOI_MODEL_ROOT="${JOI_MODEL_ROOT:-$PWD/../joi-avatar-models}"
mkdir -p "$JOI_MODEL_ROOT"
pushd "$JOI_MODEL_ROOT"
```

### Joi Avatar

The default source is [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) (latest `main`), which hosts both the Turbo 44-layer H3 backbone (`weights/turbo/avatar.pt`) and Joi's H3-fine-tuned TAEH3 decoder (`weights/taeh3.safetensors`). The installer fetches both automatically if missing (and upgrades legacy upstream `taeh3.safetensors` automatically), then verifies every file against its SHA-256 digest. For a manual download, run the following command in the model directory (sign in with `hf auth login` beforehand only if authentication is required).

默认从 [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar)（最新 `main`）获取 Turbo 主干（`weights/turbo/avatar.pt`）与 Joi 微调版 TAEH3 解码器（`weights/taeh3.safetensors`）。自动准备会下载缺失项、自动升级旧版上游 TAEH3，并按 SHA-256 逐项校验；手动下载则在模型根目录执行以下命令（仅在需要鉴权时先执行 `hf auth login`）。

```bash
hf download tencent/Joi-C1-Avatar --include "weights/turbo/avatar.pt" "weights/taeh3.safetensors" --local-dir .
```

The 44-layer schedule requires this checkpoint. The Joi repository contains no demo cache. To run demo 04, obtain `cache/validation/sample-00000004.pt` separately. If using a compatible mirror, set both `JOI_HF_REPO` and `JOI_HF_REVISION` (40-character commit). These variables only apply to Joi files.

原版 H3 主干与当前的 44 层调度不兼容。Joi 权重仓库不含预编码样例，演示 04 需要另行取得 `cache/validation/sample-00000004.pt`。只有使用兼容镜像时才需同时设置 `JOI_HF_REPO` 和 40 位提交号 `JOI_HF_REVISION`，这两个变量仅影响 Joi 文件。

## Per-GPU Configuration & Profiles · 各显卡默认配置与档位说明

All consumer GPUs share the **same single `weights/turbo/avatar.pt` (9.73 GiB)** backbone and Joi's H3-fine-tuned **`weights/taeh3.safetensors`**. The runtime detects your GPU automatically and selects the matching quantization, schedule, VRAM optimizations, video codec, and aspect policy:

所有消费级显卡共用同一份 **`weights/turbo/avatar.pt`（9.73 GiB）** 主干权重与 Joi 微调版 **`weights/taeh3.safetensors`**。运行时会自动检测当前显卡并匹配对应的量化路线、推理调度、显存优化、编码器与画幅策略：

| GPU | Default Profile | Output & Aspect Policy | H3 Stage (`avatar.pt`) | SR Stage | Low-VRAM & Codec Defaults |
| --- | --- | --- | --- | --- | --- |
| **RTX 4090 / 4090 D** (24 GB, SM89) | **`recavsr720`** (default square 720p); optional `sr528` / `h3only448` | **Default square `720×720`** (`square_only=true`): any portrait is short-edge resized to `352` and center-cropped to `352×352` → `720×720`. **Need 16:9 / 9:16 rectangular (长图)?** Pass `--profile sr528` (`960×528` / `528×960`, ~29 FPS). **Need lightweight native square with no SR?** Pass `--profile h3only448` (`--realtime 448`, native **`448×448`** without super-resolution). | **W4A8 ConvRot** + `5090d` schedule (`skip_s0=[4,6,8,11,12,18]`, `reuse=32`, `clean=2`, `h2/s1`) + FP8 KV (`kv_varlen`) | **ReCaVSR-5B EMA-150** (`int8_convrot` + `wavelet_ema α=0.25`, streaming CPU→GPU per-linear quant); or none under `h3only448` | **P0 low-VRAM auto-on** (`pool_gib=22.5` Win / `22.8` Linux, `offload_nonstream`, `lazy_inputs`, `steady_graph_only`, `unpin_prefix_kv`, `ws_video_cpu`, `ws_audio_cpu`, TAEH3 `microbatch`), auto `h264_nvenc` (fallback `libx264`). Recommend ≥ 20 GiB free VRAM for `recavsr720`. |
| **RTX 5090** (32 GB, SM120) | `recavsr720` (pass `--profile recavsr720` / `--realtime 720`) | Full aspects: `1280×720` / `720×1280` / `720×720` (~25–27 FPS steady) | On-the-fly Blackwell **NVFP4 (`FWHT-256`)** + **`full`** schedule (Full-44L: `0` skip, `0` reuse, `clean=1`, `h4/s2`) | **ReCaVSR-5B EMA-150** (`int8_convrot` + `wavelet_ema α=0.25`) | P0 low-VRAM auto-on (`pool_gib=30.0`), `libx264` (`JOI_WS_ASYNC_MUX=1` Linux / `0` Windows). Recommend ≥ 27 GiB free VRAM. |
| **RTX 5090 D** (32 GB, SM120, 2375 AI TOPS) | `recavsr720` (pass `--profile recavsr720` / `--realtime 720`) | Full aspects: `1280×720` / `720×1280` / `720×720` (**27.12 FPS steady post-warmup / 25.40 FPS incl. first chunk**, median chunk **640.2 ms**, peak 23.1 GiB alloc / 25.7 GiB board) | On-the-fly Blackwell **NVFP4 (`FWHT-256`)** + auto **`5090d`** schedule (`skip_s0=[4,6,8,11,12,18]`, `reuse=32`, `clean=2`, `h2/s1`) | **ReCaVSR-5B EMA-150** (`int8_convrot` + `wavelet_ema α=0.25`) | P0 low-VRAM auto-on (`pool_gib=30.0`), auto **`h264_nvenc`** (`preset=p1, tune=ll, rc=constqp, bf=0`, fallback `libx264`), `JOI_WS_ASYNC_MUX=0` on Windows / `1` on Linux. Recommend ≥ 27 GiB free VRAM. |
| **RTX 50-series ≤ 16 GB** (RTX 5080 / 5070 Ti 16 GB, SM120) | **`sr528`**; optional **`h3only448`** / `h3only352` | Full aspects `960×528` / `528×960` / `528×528` (`sr528`), **native `448×448` square without SR** (`--profile h3only448` / `--realtime 448`, short-edge 448 center-crop), or native `352p` (`h3only352`) | On-the-fly Blackwell **NVFP4 (`FWHT-256`)** + fast schedule (`skip_s0`, `reuse=32`, `clean=3`, `h2/s1`) | **QuickSRNet_Small 1.5×** (`sr528`), or **None** (`h3only448` / `h3only352`) | P0 low-VRAM auto-on (`pool_gib=14.5` Win / `14.8` Linux). Recommend ≥ 15 GiB free VRAM. |

**Key environment variable overrides · 常用环境变量覆盖：**

- `JOI_RECAVSR720_MODE=auto|full|balanced|5090d`: `auto` selects `5090d` (`skip_s0=[4,6,8,11,12,18]`, `reuse=32`, `clean=2`, `h2/s1`, avoiding `clean=3` hand blur) on **RTX 4090 / 4090 D** and **RTX 5090 D**, and `full` (Full-44L) on full **RTX 5090**.
- `JOI_SQUARE_ONLY=auto|1|0`: `auto` enables square-only center-crop on **`h3only448`** (`short_edge=448 → 448×448`, no SR, for RTX 4090 and RTX 50-series ≤ 16 GB) and on **RTX 4090** under `recavsr720` (`short_edge=352 → 352×352 → 720×720`), while keeping original aspect ratios on RTX 5090 / 5090 D and on `sr528` / `h3only352`. On RTX 4090, if rectangular (`16:9` / `9:16`) output is desired, use `--profile sr528` rather than disabling square-only under `recavsr720`.
- `JOI_RECAVSR_QUANT=auto`: resolves to **`int8_convrot`** (W8A8 INT8-ConvRot-256 across all 30 Wan2.2-5B blocks, ~51.6 dB vs BF16, lowest 8-frame block-boundary jitter `1.162`). Do **not** switch SR to `mixed` or `nvfp4` (tested neutral/negative FPS with `-7` to `-9.9 dB` PSNR and severe temporal shimmer).
- `JOI_RECAVSR_COLOR_FIX=wavelet_ema` (`JOI_RECAVSR_WAVELET_EMA_ALPHA=0.25`): 0 ms causal 5-level à trous B3-spline wavelet low-frequency EMA.
- `JOI_RECAVSR_COMPILE_BLOCKS=1` / `JOI_RECAVSR_COMPILE_DECODER=1`: CUDA Graph compiled blocks + compiled FlashDecoder-S (set `JOI_RECAVSR_COMPILE_DECODER=0` to halve Windows cold compile time ~119 s vs ~208 s at ~3% SR cost). Keep `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` on fast local NVMe SSD.
- `JOI_VIDEO_CODEC=auto|nvenc|x264`: `auto` selects `h264_nvenc` (with automatic `libx264` fallback) for `recavsr720` on **RTX 4090** and **RTX 5090 D**, and `libx264` elsewhere. Keep `JOI_DUAL_STREAM=0` and `JOI_WS_ASYNC_MUX=0` on Windows (tested negative due to GPU contention / Python GIL).
- `JOI_H3_352_50SERIES_P0=auto|1|0` & `JOI_H3_352_50SERIES_NVFP4=auto|1|0`: P0 low-VRAM auto-enables on RTX 50-series (all 352p profiles) and on RTX 4090 / ≤ 24 GB GPUs under `recavsr720`; NVFP4 auto-enables strictly on Blackwell SM120 (RTX 4090 SM89 always stays on W4A8 ConvRot).
- **Windows CUDA 13 `cublasLt64_13.dll`**: `bootstrap.py install` automatically installs `nvidia-cublas==13.11.0.59` (`--no-deps`) and writes `.venv/Lib/site-packages/joi_cublaslt_path.pth` for `comfy-kitchen` NVFP4 on RTX 50-series.

### Single-weight 352p compatibility (RTX 4090 & RTX 50-series) · 单权重 352p 兼容说明

All supported consumer GPUs (**RTX 4090 24 GB**, **RTX 50-series ≤ 16 GB**, and **RTX 5090 / 5090 D 32 GB**) run from the **same single `weights/turbo/avatar.pt` (9.73 GiB)** file—no separate NVFP4 checkpoint is needed:

- **RTX 4090 / 4090 D (SM89, 24 GB)**: runs `avatar.pt` directly via **W4A8 ConvRot** with no weight conversion; defaults to `recavsr720` square 720×720 (with P0 low-VRAM optimizations + `5090d` schedule), and supports `--profile sr528` (540p) for rectangular (`16:9` / `9:16`) portraits.
- **RTX 50-series (SM120)** on `recavsr720` (32 GB) or on `sr528` / `h3only352` (≤ 16 GB): automatically unpacks `avatar.pt` in its Sylvester Hadamard-256 basis at load time and converts it on-the-fly into Blackwell native **NVFP4 (`FWHT-256`)** via `comfy-kitchen==0.2.43` alongside P0 low-VRAM scheduling (`JOI_H3_352_50SERIES_NVFP4=auto`; set `0` to revert to W4A8).

### TAEH3 (Joi H3-fine-tuned) · 微调版轻量视频解码

The original upstream `madebyollin/taehv` `taeh3.safetensors` (SHA-256 `4fd022bf...`) exhibits noticeable cyan/blue color casts on teeth and facial ringing artifacts when decoding MiniMax H3 video latents. Joi fine-tuned `taeh3.safetensors` directly on H3 latents (identical architecture, 22,709,752-byte file size and decode speed; SHA-256 `69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4`), eliminating the teeth blue cast while improving reconstruction PSNR and temporal stability. It is now hosted directly in `tencent/Joi-C1-Avatar` and fetched automatically by `prepare`. If an older upstream `weights/taeh3.safetensors` is already present locally, `python run.py assets prepare` detects it and upgrades it automatically.

原版上游 `madebyollin/taehv` 的 `taeh3.safetensors`（SHA-256 `4fd022bf...`）在解码 MiniMax H3 视频 latent 时存在明显的牙齿偏青蓝与面部噪点/振铃问题。Joi 基于该 MIT 开源权重在 H3 latent 上做了定向微调（结构、文件大小 `22,709,752 B` 及解码耗时完全不变，新 SHA-256 `69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4`），修复了牙齿偏蓝问题并显著提升了重建画质与时序稳定性。微调版现已托管在 `tencent/Joi-C1-Avatar` 中，执行 `prepare` 会自动下载；若本地仍留有旧版上游 `weights/taeh3.safetensors`，`prepare` 也会自动识别并覆盖升级。

### ReCaVSR-5B 720p (`weights/recavsr_720p/`, default on RTX 4090 square & optional on RTX 5090 / 5090 D `--profile recavsr720`) · 720p 超分权重（Apache-2.0）

For **RTX 4090 / 4090 D (24 GB, default square 720×720)** and **RTX 5090 / 5090 D (32 GB, full-aspect 720p)** (`--profile recavsr720`), Joi hosts its fine-tuned ReCaVSR-5B EMA-150 super-resolution weights (`weights/recavsr_720p/{transformer,flashdecoder,prompt}.safetensors` and JSON configs, derived from Apache-2.0 [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) and [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), released under **Apache License 2.0**) directly in [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar). Running `python run.py assets prepare --scope upload --profile recavsr720` (or plain `python run.py assets prepare --scope upload` on RTX 4090) fetches and SHA-256-verifies all 6 files automatically (if a large download drops mid-transfer, remove any stale `.lock` file while keeping `.incomplete`, then re-run `prepare` to resume). For manual download or staging onto a fast local SSD, run the command below in `JOI_MODEL_ROOT` (optionally point `JOI_RECAVSR_DIR` to a custom local directory):

面向 **RTX 4090 / 4090 D（24 GB，默认方图 720×720）** 及 **RTX 5090 / 5090 D（32 GB，全画幅 720p）** 档位（`--profile recavsr720`），Joi 将基于 Apache-2.0 上游 [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) 与 [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 微调的 ReCaVSR-5B EMA-150 超分权重（`weights/recavsr_720p/`，按 **Apache License 2.0** 发布）托管在 Hugging Face [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) 仓库中。执行 `python run.py assets prepare --scope upload --profile recavsr720`（在 RTX 4090 上直接执行 `python run.py assets prepare --scope upload` 即可）会自动拉取并按 SHA-256 校验全部 6 个文件（若大文件下载中途断流，删除残留 `.lock` 文件并保留 `.incomplete` 后重跑 `prepare` 即可断点续传）。如需手动下载或放到本机高速 SSD（可通过环境变量 `JOI_RECAVSR_DIR` 覆盖路径），请在模型根目录执行：

```bash
hf download tencent/Joi-C1-Avatar --include "weights/recavsr_720p/*" --local-dir .
```

Usage after preparation (`--profile recavsr720` or `--realtime 720`; default on RTX 4090 without passing `--profile`. For rectangular 16:9 / 9:16 portraits on RTX 4090, pass `--profile sr528`; see [`skills/setup-joi-avatar-turbo/SKILL.md`](../skills/setup-joi-avatar-turbo/SKILL.md) for the automated setup workflow):

准备完成后按以下方式使用（`--profile recavsr720` 或 `--realtime 720`；RTX 4090 不传 `--profile` 时即默认走此方图 720p 方案；若 RTX 4090 需要横/竖长图 16:9 / 9:16，请显式传入 `--profile sr528`；自动化部署与验收流程见 [`skills/setup-joi-avatar-turbo/SKILL.md`](../skills/setup-joi-avatar-turbo/SKILL.md)）：

```bash
python run.py assets verify --scope upload --profile recavsr720
python run.py serve --profile recavsr720 --open
python run.py infer --profile recavsr720 --image portrait.png --audio speech.wav
# RTX 4090 rectangular (16:9 / 9:16) 540p mode:
python run.py infer --profile sr528 --image portrait_wide.png --audio speech.wav
# RTX 4090 & RTX 50-series 16 GB lightweight native 448x448 square (no SR):
python run.py infer --profile h3only448 --image portrait.png --audio speech.wav
```

### QuickSRNet_Small 1.5× (default 540p `sr528` profile) · 轻量 1.5× 超分自动转换

Joi Avatar does **not** redistribute Qualcomm's QuickSRNet weights. During `python run.py assets prepare` (including `--upstream-only`), `scripts/turbo_assets.py` automatically downloads Qualcomm's official BSD 3-Clause checkpoint [quicksrnet_small_1.5x_checkpoint_float32.pth.tar](https://github.com/quic/aimet-model-zoo/releases/download/phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar) (282,589 bytes, SHA-256 `d82f213361f4adc4e85d47728f0a59a3be3014f8013cc6219b0f20507b75487a`), safely strips its optimizer state via a restricted unpickler, converts the 8 float32 weights into `weights/quicksrnet_small_1.5x.safetensors` (92,140 bytes, SHA-256 `54ef7ae3228bebcb949d0dc5a6e0bf2a6b8258269c09d700a6b4ed7a034b156e`), and verifies both digests. For offline machines, place the upstream `.pth.tar` into `$JOI_MODEL_ROOT/.cache/turbo_assets/` before running `prepare`.

Joi Avatar **不二次分发** Qualcomm QuickSRNet 权重。执行 `python run.py assets prepare`（含 `--upstream-only`）时，`scripts/turbo_assets.py` 会自动从 Qualcomm 官方 GitHub Release 下载 BSD 3-Clause 权重包 [quicksrnet_small_1.5x_checkpoint_float32.pth.tar](https://github.com/quic/aimet-model-zoo/releases/download/phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar)（282,589 B，SHA-256 `d82f213361f4adc4e85d47728f0a59a3be3014f8013cc6219b0f20507b75487a`），校验源包哈希后通过受限反序列化剥离优化器状态，在本地转换为纯权重文件 `weights/quicksrnet_small_1.5x.safetensors`（92,140 B，SHA-256 `54ef7ae3228bebcb949d0dc5a6e0bf2a6b8258269c09d700a6b4ed7a034b156e`），并在 `verify` 阶段同时校验哈希与 GPU 前向输出。离线环境可将源 `.pth.tar` 预先放至 `$JOI_MODEL_ROOT/.cache/turbo_assets/` 后运行 `prepare`。

### MiniMax H3 · 自定义素材需要

Download only the [H3 encoders and processor files](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc). The last text shard supplies the vision tower. Skip text shards 1–13 and the original DiT.

只下载两个 VAE、四个处理器配置文件和第 14 个文本分片。`prepare` 会从该分片提取视觉塔，保留手动放置的原文件。已有完整 H3 目录时，可直接复用其中对应的子目录。

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir models/MiniMax-H3 --include "vae/config.json" "vae/diffusion_pytorch_model-*-of-00003.safetensors" "vae/diffusion_pytorch_model.safetensors.index.json" "audio_vae/config.json" "audio_vae/diffusion_pytorch_model.safetensors" "text_encoder/model-00014-of-00014.safetensors" "text_encoder/preprocessor_config.json" "text_encoder/tokenizer.json" "text_encoder/tokenizer_config.json" "text_encoder/video_preprocessor_config.json"
```

### Qwen3-VL · 自定义素材需要

Use [Unsloth’s Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF/blob/b9262a359f54dead8e2609f6146e2fc3398fd0d9/Qwen3-VL-32B-Instruct-Q4_K_M.gguf) with this exact filename and digest. The Qwen organization’s similarly named file has a different SHA-256. No separate GGUF projector is needed.

请使用下方已核验的 Unsloth 版本。同为 Q4_K_M 的 Qwen 官方文件哈希不同，改名无法通过校验。视觉塔来自 H3，无需另下 `mmproj`。

```bash
hf download unsloth/Qwen3-VL-32B-Instruct-GGUF Qwen3-VL-32B-Instruct-Q4_K_M.gguf --revision b9262a359f54dead8e2609f6146e2fc3398fd0d9 --local-dir models
```

- SHA-256 `92d605566f8661b296251c535ed028ecf81c32e14e06948a3d8bef829e96a804`
- 19,762,151,200 bytes · 18.40 GiB

### Finish · 回到代码目录

```powershell
# PowerShell
Pop-Location
```

```bash
# Linux / Bash
popd
```

```bash
python run.py assets prepare --scope upload
python run.py assets verify --scope upload
```

`prepare` generates `models/qwen_text_encoder/model.visual.safetensors`, copies the four processor files and writes `llm_layers/embed_tokens.safetensors` plus `llm_layers/layer_00.safetensors` through `layer_49.safetensors`. The layer cache occupies 46.86 GiB. Keep all 51 files for fast startup. After verification, you may move the GGUF and original shard 14 to backup storage. Keep the generated vision tower and tokenizer files.

自动准备时可能只看到生成后的 `models/qwen_text_encoder/` 和缓存中的原始分片，这是正常现象。完整分层缓存包含词嵌入和前 50 层，共 51 个文件。校验通过后，可将 GGUF 和第 14 个原始分片移至备份盘。请保留生成的视觉塔、四个处理器文件和分层缓存。若需恢复缺失的缓存层，放回 GGUF 或重新运行联网准备命令。

## Maintainers · 发布维护

```bash
python tools/stage_weights.py --out ../joi-avatar-hf-release
# Also include the Apache-2.0 RTX 5090 720p ReCaVSR weights (weights/recavsr_720p/*):
python tools/stage_weights.py --out ../joi-avatar-hf-release --include-recavsr720
```

This creates a new local folder with the Turbo backbone (`weights/turbo/avatar.pt`) and Joi's H3-fine-tuned TAEH3 decoder (`weights/taeh3.safetensors`), a manifest, model card, banner, the H3 model LICENSE and NOTICE, and Git LFS rules for .pt and .safetensors files. It never uploads files. Add `--case 04` only if that example is cleared for distribution. Review the [H3 agreement](../licenses/MiniMax-H3.txt) and [third-party notices](../THIRD_PARTY_NOTICES.md) before publishing.

仅将新目录作为待发布内容。默认只包含约 9.75 GiB 的 Turbo 主干权重与 H3 微调版 TAEH3 解码权重及清单、模型说明、封面、H3 模型许可与声明和 Git LFS 规则。确认样例具有分发权限后可显式追加 `--case 04`。请勿将整个运行目录或原混合仓库直接发布。
