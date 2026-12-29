# Joi C1-Avatar Turbo weight setup · 权重准备

[简体中文](../README_zh-CN.md) · [English](../README.md) · [SHA-256 manifest](../scripts/turbo_assets.json)

## Quick setup · 自动准备

Set `JOI_MODEL_ROOT` as shown in the README. For the default path, set it to `../joi-avatar-models` from the checkout. Run these commands in the checkout with the environment activated. The first command prepares only upstream components without downloading Joi weights; the second downloads and verifies the complete upload set (including Turbo) and checks CUDA. You can run the second command directly for a full setup.

按 README 设置 `JOI_MODEL_ROOT`（默认路径为代码仓库旁的 `../joi-avatar-models`）并激活环境，在代码仓库执行。第一条仅准备上游组件，暂不下载 Turbo 权重；第二条会自动下载并校验全部所需权重（含 Turbo）并检查 CUDA，常规部署可直接执行第二条。

```bash
python run.py assets prepare --scope upload --upstream-only
python run.py assets prepare --scope upload
# Optional RTX 5090 (32 GB) real-time 720p profile (also fetches weights/recavsr_720p/ from HF):
python run.py assets prepare --scope upload --profile recavsr720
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

### Single-weight 352p compatibility (RTX 4090 & RTX 50-series ≤ 16 GB) · 单权重 352p 兼容说明（RTX 4090 与 50 系 16 GB 显卡）

Both **RTX 4090 (24 GB)** and **RTX 50-series GPUs with ≤ 16 GB VRAM** (for example RTX 5080 16 GB / RTX 5070 Ti 16 GB) run **540p default (`sr528`, 352p + QuickSRNet 1.5×) and optional native 352p (`h3only352`)** inference from the **same single `weights/turbo/avatar.pt` (9.73 GiB)** file—no separate NVFP4 checkpoint is needed:

- **RTX 4090 (SM89, 24 GB)** (and > 16 GB GPUs by default): runs `avatar.pt` directly via **W4A8 ConvRot** with no weight conversion.
- **RTX 50-series (SM120) with VRAM ≤ 16 GB** on `h3only352` / `sr528`: automatically detects the GPU architecture and VRAM at startup, unpacks `avatar.pt` in its Sylvester Hadamard-256 basis, and converts it on-the-fly into Blackwell native **NVFP4 (`FWHT-256`)** via the pinned `comfy-kitchen==0.2.43` cuBLASLt kernels alongside P0 low-VRAM caps (`JOI_H3_352_50SERIES_NVFP4=auto`; set `0` to revert to W4A8).

**RTX 4090（24 GB）** 与 **RTX 50 系显存 ≤ 16 GB 显卡**（如 RTX 5080 16 GB、RTX 5070 Ti 16 GB）均基于 352p 主干推理（含默认 540p `sr528` 超分档及可选 `h3only352` 原生档），共用同一份 **`weights/turbo/avatar.pt`（9.73 GiB）** 权重，无需额外下载第二份 NVFP4 权重：

- **RTX 4090（SM89，24 GB）** 及显存 > 16 GB 显卡默认直接走 **W4A8 ConvRot**，原配置完全不变；
- **RTX 50 系（SM120）且显存 ≤ 16 GB 显卡**在运行 `h3only352` / `sr528` 时，会自动检测当前显卡架构与显存规格，在加载期将这份 `avatar.pt` 于原 Sylvester Hadamard-256 基内实时转换为 Blackwell 原生 **NVFP4（`FWHT-256`）** 权重并配合 P0 低显存调度运行（依赖已锁定的 `comfy-kitchen==0.2.43` cuBLASLt 内核，可通过 `JOI_H3_352_50SERIES_NVFP4=0` 切回 W4A8）。

### TAEH3 (Joi H3-fine-tuned) · 微调版轻量视频解码

The original upstream `madebyollin/taehv` `taeh3.safetensors` (SHA-256 `4fd022bf...`) exhibits noticeable cyan/blue color casts on teeth and facial ringing artifacts when decoding MiniMax H3 video latents. Joi fine-tuned `taeh3.safetensors` directly on H3 latents (identical architecture, 22,709,752-byte file size and decode speed; SHA-256 `69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4`), eliminating the teeth blue cast while improving reconstruction PSNR and temporal stability. It is now hosted directly in `tencent/Joi-C1-Avatar` and fetched automatically by `prepare`. If an older upstream `weights/taeh3.safetensors` is already present locally, `python run.py assets prepare` detects it and upgrades it automatically.

原版上游 `madebyollin/taehv` 的 `taeh3.safetensors`（SHA-256 `4fd022bf...`）在解码 MiniMax H3 视频 latent 时存在明显的牙齿偏青蓝与面部噪点/振铃问题。Joi 基于该 MIT 开源权重在 H3 latent 上做了定向微调（结构、文件大小 `22,709,752 B` 及解码耗时完全不变，新 SHA-256 `69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4`），修复了牙齿偏蓝问题并显著提升了重建画质与时序稳定性。微调版现已托管在 `tencent/Joi-C1-Avatar` 中，执行 `prepare` 会自动下载；若本地仍留有旧版上游 `weights/taeh3.safetensors`，`prepare` 也会自动识别并覆盖升级。

### ReCaVSR-5B 720p (`weights/recavsr_720p/`, optional RTX 5090 / 5090 D `--profile recavsr720`) · RTX 5090 / 5090 D 720p 超分权重（Apache-2.0）

For single-GPU **RTX 5090 / 5090 D (32 GB, SM120)** real-time 720p (`--profile recavsr720`), Joi hosts its fine-tuned ReCaVSR-5B EMA-150 super-resolution weights (`weights/recavsr_720p/{transformer,flashdecoder,prompt}.safetensors` and JSON configs, derived from Apache-2.0 [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) and [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), released under **Apache License 2.0**) directly in [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar). Running `python run.py assets prepare --scope upload --profile recavsr720` fetches and SHA-256-verifies all 6 files automatically (if a large download drops mid-transfer, remove any stale `.lock` file while keeping `.incomplete`, then re-run `prepare` to resume). On **RTX 5090 D**, `recavsr720` automatically selects the verified real-time `5090d` H3 schedule (`reuse=32, clean=2, h2/s1`; override via `JOI_RECAVSR720_MODE=auto|full|balanced|5090d`). On Windows, `bootstrap.py install` also installs `nvidia-cublas==13.11.0.59` (`cublasLt64_13.dll`) so `comfy-kitchen` NVFP4 activates automatically. For manual download or staging onto a fast local SSD, run the command below in `JOI_MODEL_ROOT` (optionally point `JOI_RECAVSR_DIR` to a custom local directory):

面向单卡 **RTX 5090 / 5090 D（32 GB，SM120）** 实时 720p 档位（`--profile recavsr720`），Joi 将基于 Apache-2.0 上游 [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) 与 [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) 微调的 ReCaVSR-5B EMA-150 超分权重（`weights/recavsr_720p/`，按 **Apache License 2.0** 发布）托管在 Hugging Face [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) 仓库中。执行 `python run.py assets prepare --scope upload --profile recavsr720` 会自动拉取并按 SHA-256 校验全部 6 个文件（若大文件下载中途断流，删除残留 `.lock` 文件并保留 `.incomplete` 后重跑 `prepare` 即可断点续传）。在 **RTX 5090 D** 上运行时，`recavsr720` 会自动切至实测可实时的 `5090d` 调度（`reuse=32, clean=2, h2/s1`，可通过 `JOI_RECAVSR720_MODE=auto|full|balanced|5090d` 手动切换）；Windows 上由 `bootstrap.py install` 自动配置 `nvidia-cublas==13.11.0.59`（`cublasLt64_13.dll`）以启用 `comfy-kitchen` NVFP4。如需手动下载或放到本机高速 SSD（可通过环境变量 `JOI_RECAVSR_DIR` 覆盖路径），请在模型根目录执行：

```bash
hf download tencent/Joi-C1-Avatar --include "weights/recavsr_720p/*" --local-dir .
```

Usage after preparation (`--profile recavsr720` or `--realtime 720`; see [`docs/rtx5090d.md`](rtx5090d.md) and [`skills/setup-joi-avatar-turbo/SKILL.md`](../skills/setup-joi-avatar-turbo/SKILL.md) for full RTX 5090 / 5090 D parameters, VRAM guidance, and first-run `torch.compile` warmup notes):

准备完成后按以下方式使用（`--profile recavsr720` 或 `--realtime 720`；完整的 RTX 5090 / 5090 D 推理参数、实测数据、显存要求与首次 `torch.compile` 预热说明见 [`docs/rtx5090d.md`](rtx5090d.md) 与 [`skills/setup-joi-avatar-turbo/SKILL.md`](../skills/setup-joi-avatar-turbo/SKILL.md)）：

```bash
python run.py assets verify --scope upload --profile recavsr720
python run.py serve --profile recavsr720 --open
python run.py infer --profile recavsr720 --image portrait.png --audio speech.wav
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
