---
name: setup-joi-avatar-turbo
description: Install or diagnose Joi C1-Avatar Turbo on a single consumer GPU (RTX 4090 24 GB, RTX 50-series >= 16 GB VRAM for 540p, or RTX 5090 32 GB for real-time 720p via --profile recavsr720, SM >= 8.9) under Windows x64 or Linux x86_64. Use to detect Python, detect GPU spec and select the matching inference route, set up the CUDA environment, fetch upstream and Hugging Face model components (with automatic hf-mirror.com fallback), reuse existing H3 or Qwen files, verify SHA-256 and CUDA, test custom uploads or launch and verify the local HTTP Studio + real-time WebSocket service (for the DSH plugin).
---

# Joi C1-Avatar Turbo Setup

Work in the Joi Avatar checkout. If installed separately, call this skill's bundled `scripts/bootstrap.py` by absolute path and supply `--root PATH_TO_CHECKOUT`. Read the project's README, `LICENSE_Code.txt` (`LICENSE`) for original Joi code, `LICENSE-Model.txt` (`licenses/MiniMax-H3.txt`) for H3 materials and `docs/weights.md`. The latter lists manual download commands and exact revisions.

Treat installation, model download (`prepare`), runtime verification (`verify`), generation `smoke`, and live service verification (`serve` + `health`) as separate gates. Report the exact gate that failed and its retry command; do not report a partial setup as complete.

## Choose the inputs

Use the default `--scope upload` for a portrait, speech or live session. This is the path supported by a minimal Joi release. Choose `--scope demo --case 04` only if the user has a trusted pre-encoded demo or access to a repository that supplies it. A demo skips the H3 VAEs, Qwen and the layer conversion. `--scope all` needs both sets.

Set `JOI_MODEL_ROOT` to the external model directory. Its default is `joi-avatar-models` beside the checkout. All paths in this table are relative to it.

Before running `setup` or `smoke`, verify the exact portrait/audio paths exist (or pass absolute paths). If a user refers to `portrait.png` or `speech.wav` and those files are absent, locate authorized local copies or clearly identified sample inputs, and disclose what was actually tested; never claim absent named files were tested.

| Source | Placement |
| --- | --- |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | `weights/turbo/avatar.pt` and Joi's H3-fine-tuned `weights/taeh3.safetensors` (fine-tuned from MIT-licensed `madebyollin/taehv` to fix upstream cyan/blue teeth color cast and facial artifacts on H3; identical size/speed). The installer fetches from `tencent/Joi-C1-Avatar` (latest `main` by default, SHA-256 verified) and auto-upgrades legacy upstream `taeh3.safetensors` during `prepare`. |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) (optional, **RTX 5090 720p**) | `weights/recavsr_720p/` (`transformer.safetensors`, `flashdecoder.safetensors`, `prompt.safetensors`, `model_config.json`, `vae_config.json`, `flashdecoder_config.json`) — Joi's fine-tuned ReCaVSR-5B EMA-150 720p super-resolution weights (**Apache-2.0**, derived from `kopper/ReCaVSR` & `Wan-AI/Wan2.2-TI2V-5B`). Fetched automatically when running `prepare --profile recavsr720`. Override directory with `JOI_RECAVSR_DIR` (e.g., to place on fast local NVMe SSD). |
| Optional demo, obtained separately | `cache/validation/sample-00000004.pt` |
| Qualcomm AIMET Model Zoo (`QuickSRNet_Small 1.5x`, BSD 3-Clause) | Auto-downloaded from Qualcomm's official GitHub Release into `.cache/turbo_assets/quicksrnet_small_1.5x_checkpoint_float32.pth.tar` (276 KiB), SHA-256 verified, safely stripped of optimizer state, and converted locally to `weights/quicksrnet_small_1.5x.safetensors` (92,140 B, SHA-256 verified). Not redistributed in Joi's HF repo. For offline machines, pre-place the upstream `.pth.tar` in `.cache/turbo_assets/`. |
| MiniMaxAI/MiniMax-H3 | `models/MiniMax-H3/vae/` and `audio_vae/`. Reuse the original `text_encoder/` processor files and shard 14 if present. Skip the other text shards and full DiT. |
| unsloth/Qwen3-VL-32B-Instruct-GGUF | `models/Qwen3-VL-32B-Instruct-Q4_K_M.gguf`, 18.40 GiB. Only this pinned conversion matches the manifest. |
| Locally derived | `models/qwen_text_encoder/` with the H3 vision tower, tokenizer files and 51 files in `llm_layers/`. A complete cache skips the GGUF download. |

For missing Turbo files, use the built-in source or an authorized local copy. If access is restricted, use `hf auth login` in the activated environment. For networks with unstable access to `huggingface.co`, `prepare` automatically falls back to `https://hf-mirror.com` on connection/timeout errors (while still verifying pinned SHA-256 digests), or you can target the mirror directly via `HF_ENDPOINT=https://hf-mirror.com` or `--hf-endpoint https://hf-mirror.com` (set `JOI_HF_MIRROR=0` to disable fallback). Set `JOI_HF_REPO` and `JOI_HF_REVISION` (40-character commit) together only to override the Joi repository with a compatible mirror. The default repository has no demo caches. Never request a token in chat. If a credential is pasted into chat or a log, treat it as exposed: advise revoking/rotating it after use and never repeat it in reports.

## Check the machine and install

1. **Detect and pin the real Python executable first** (do not assume `python` vs `python3` works across platforms):
   - **Linux x86_64**: check `command -v python3.11 || command -v python3 || command -v python` and confirm `"$PY" -c "import sys, platform; print(sys.executable, sys.version, platform.architecture()[0])"`.
   - **Windows x64**: check `py -0p` and `where.exe python` to locate a real 64-bit CPython 3.11 executable (or 3.11/3.12 with `--current`), and **reject** Windows Store `WindowsApps\python*.exe` stubs. Reuse that exact executable path (`$PY`) for every command below.
2. **Detect the current GPU specification, free VRAM, and matching inference route** before installing or launching: run `nvidia-smi` and `plan`, then inspect the `gpu` (`name`, `compute_capability`, `vram_gib`, `vram_used_gib`, `vram_free_gib`, `is_rtx_50_series`, `vram_le_16g`) and `inference_route` (`route`, `recommended_profile`, `h3_quantization`, `h3_nvfp4`, `h3_50series_p0`, `cuda_pool_gib`) fields in the `plan` JSON:

| Detected GPU spec | Selected route (`inference_route.route`) | Profile & weight handling |
| --- | --- | --- |
| **RTX 4090 (SM89, 24 GB)** or other non-50-series SM ≥ 8.9 | `standard_w4a8` | Default `--profile sr528` (540p via 352p + QuickSRNet 1.5×, 29 fps steady on RTX 4090) or optional `--profile h3only352` (native 352p, no SR; allow ~100 GiB on the model drive including 46.86 GiB of generated Qwen layers). Runs `weights/turbo/avatar.pt` directly via **W4A8 ConvRot**. |
| **RTX 50-series (SM120) with VRAM ≤ 16 GB** (e.g. RTX 5080 16 GB, RTX 5070 Ti 16 GB) | `rtx50_le16g_352p_nvfp4` | Runs default `--profile sr528` (540p via 352p → QuickSRNet 1.5×, +~180 MiB VRAM) or optional `--profile h3only352` (352p) using the **exact same single** `weights/turbo/avatar.pt` (no separate NVFP4 weight file). At load time, automatically unpacks `avatar.pt` in its Sylvester Hadamard-256 basis into Blackwell native **NVFP4 (`FWHT-256`)** via the pinned `comfy-kitchen==0.2.43` cuBLASLt kernels alongside P0 low-VRAM scheduling (`JOI_H3_352_50SERIES_NVFP4=auto`, `JOI_H3_352_50SERIES_P0=auto`; set `JOI_H3_352_50SERIES_NVFP4=0` to revert to W4A8). |
| **RTX 50-series (SM120) with VRAM > 16 GB on 540p / 352p** (e.g. RTX 5090 32 GB, RTX PRO 5000 72 GB) | `rtx50_gt16g_352p_w4a8` | Default `--profile sr528` (and optional `--profile h3only352`) stays on **W4A8 ConvRot** (with P0 low-VRAM active; set `JOI_H3_352_50SERIES_NVFP4=1` only if explicitly testing NVFP4). When VRAM ≥ 28 GiB, `plan` also sets `gpu.supports_recavsr720: true` so you can opt into 720p real-time (`--profile recavsr720`) below. |
| **RTX 5090 (SM120, 32 GB) / Blackwell ≥ 28 GB on 720p (`--profile recavsr720`)** | `rtx50_recavsr720_nvfp4` | Real-time **720p (`1280×720` / `720×1280` / `720×720`, ~25–27 FPS steady on RTX 5090, ~24–26 GiB peak VRAM)**: Stage 1 runs **Full-44L H3 352p** (`0` skip / `0` reuse / `clean_interval=1` / `h4/s2`) with on-the-fly Blackwell **NVFP4 (`FWHT-256`)** + FP8 KV + **Joi fine-tuned `TAEH3`**; Stage 2 runs **ReCaVSR-5B EMA-150** (`weights/recavsr_720p/`, Apache-2.0) with **W8A8 INT8-ConvRot-256** (zero NVFP4 in SR, ~50 dB vs BF16) + **0 ms causal Wavelet-EMA (`alpha=0.25`)** + `torch.compile(reduce-overhead)` CUDA Graphs + compiled **FlashDecoder-S**, with CUDA allocator pool ceiling `30.0 GiB` and `JOI_WS_ASYNC_MUX=1` auto-enabled. See the dedicated **RTX 5090 720p configuration** section below. |

   Also check `python_executable`, `python_base_executable`, `python_arch`, `windowsapps_stub`, `quicksrnet_converted`, `quicksrnet_source_cached`, `recavsr720_ready`, `recavsr_dir`, `taeh3_legacy_detected`, `qwen_cpu` (`resident`, `resident_mode`, `fused`, `dtype`, `threads`, `total_ram_gib`, `available_ram_gib`), available space, `hf_endpoint` / `hf_mirror_fallback`, and `missing_joi_files`. Use `--gpu N` consistently on a multi-GPU machine. Before launching the service, also check port 8834 (see port-conflict recovery below).
   - **Check existing GPU VRAM usage and remind the user to free occupied VRAM before running `smoke` / `serve`**:
     - **RTX 5090 / 32 GB GPUs running `--profile recavsr720` (720p)**: the Full-44L H3 + TAEH3 + ReCaVSR-5B (W8A8 INT8-ConvRot + CUDA Graphs) runtime peaks at **~24–26 GiB** VRAM (pool cap `30.0 GiB`). Check `gpu.vram_free_gib` and `nvidia-smi`; if free VRAM is below **~27 GiB**, remind the user to close pre-existing GPU workloads before launching so CUDA Graph capture and FlashDecoder-S do not hit OOM or WDDM paging.
     - **RTX 50-series ≤ 16 GB (e.g. RTX 5080 / 5070 Ti 16 GB)**: the NVFP4 540p runtime needs **~14.5–15 GiB** of dedicated VRAM with very tight headroom. Check `gpu.vram_used_gib` / `gpu.vram_free_gib` and `nvidia-smi`; if free VRAM is below **~15 GiB** (or > ~1 GiB is already occupied), **explicitly remind the user to close existing GPU-consuming apps before running inference** — such as browsers with hardware acceleration, Wallpaper Engine, games, OBS/screen recorders, Electron desktop apps, or background Ollama / ComfyUI / local LLM / stale Python CUDA workers — otherwise Windows WDDM Shared Memory paging will cause severe FPS drops or OOM.
     - **RTX 4090 / 24 GB GPUs**: the W4A8 540p runtime uses **~17.3–19 GiB** VRAM; if `gpu.vram_free_gib` is below **~19 GiB**, remind the user to release pre-existing GPU workloads (local AI services, games, rendering tools, or stale CUDA processes) before launching.
     - Never silently kill unrelated user apps; list the occupying GPU processes from `nvidia-smi` (or ask the user to check Windows Task Manager → GPU Dedicated Memory) and wait for the user to close or confirm them.
   - **Automatic high-RAM Qwen resident + fused mode (`JOI_QWEN_RESIDENT=auto`)**: `plan` and `serve` automatically detect usable host/container RAM (respecting Linux cgroup limits and Windows `GlobalMemoryStatusEx`). On high-RAM hosts (**total RAM ≥ 90 GiB** — e.g. 96 GB / 128 GB+ workstations and servers — **and available RAM ≥ 60 GiB**), the server automatically enables **resident 50-layer BF16 Qwen (`resident=true`) + fused QKV/GateUp projections (`JOI_QWEN_FUSED=1`) + up to 32 CPU threads**, reducing live `prompt.update` re-encoding from tens of seconds down to ~0.5–1.5 s (while one-shot `/v1/prepare` subprocesses stay non-resident with matching `fused=1` so RAM is never doubled). Smaller-RAM hosts (≤ 64 GB) stay in low-RAM layer-streaming mode by default; override explicitly with `JOI_QWEN_RESIDENT=1` (e.g. dedicated 64 GB Linux server), `JOI_QWEN_RESIDENT=0` (force streaming), `JOI_QWEN_THREADS=<N>`, or `JOI_QWEN_NUMA_NODE=<node>` on multi-socket hosts.
3. On Windows x64 or Linux x86_64 use 64-bit CPython 3.11 with the installer. It creates the checkout’s `.venv`, installs the pinned CUDA stack, and checks both CUDA PyTorch and `import triton` **before** downloading large weights. With a compatible 3.11 or 3.12 environment, use its Python and add `--current` to skip installation. Check model access before downloading and use local `hf auth login` when needed.
4. Choose one workflow below. Replace `<PYTHON>` with the verified executable path and replace media paths with authorized local files. Use the same environment and model root for every command.

```sh
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload
```

### Install and test with a portrait

```sh
# Default 540p ultra-fast (sr528: 352p + QuickSRNet 1.5x):
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --image portrait.png --audio speech.wav
# Optional direct HF mirror (otherwise hf-mirror.com is used automatically as fallback):
# <PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --hf-endpoint https://hf-mirror.com --image portrait.png --audio speech.wav
```

`setup` installs dependencies (and checks CUDA PyTorch + Triton), prepares and verifies the weights and CUDA runtime, then runs `smoke` through a temporary localhost server. This server exits after verification. If speech is omitted, the test uses silence. For a trusted cached demo use `setup --scope demo --case 04` instead.

### Install in stages or troubleshoot

```sh
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py prepare --scope upload
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py verify --scope upload
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py smoke --scope upload --image portrait.png --audio speech.wav
```

- `install` creates `.venv`, installs the pinned CUDA stack + `requirements/turbo.txt`, and immediately checks `torch.cuda.is_available()` and `import triton` so runtime/DLL mismatches fail before spending time on downloads.
- `prepare` downloads missing files (automatically falling back to `https://hf-mirror.com` on HF network failures), fetches Joi's H3-fine-tuned `weights/taeh3.safetensors` alongside `weights/turbo/avatar.pt` from `tencent/Joi-C1-Avatar` (automatically replacing any legacy upstream `madebyollin/taehv` `weights/taeh3.safetensors` flagged by `taeh3_legacy_detected: true`), automatically downloads & converts Qualcomm's BSD-3 `quicksrnet_small_1.5x_checkpoint_float32.pth.tar` into `weights/quicksrnet_small_1.5x.safetensors` (stripping optimizer state via a restricted unpickler and verifying both upstream and converted SHA-256 digests), verifies the required SHA-256 groups, and is resumable. Use `prepare --scope upload --upstream-only` to prepare only third-party files (including QuickSRNet auto-conversion) without downloading Joi weights (`avatar.pt` / fine-tuned `taeh3.safetensors`) or running GPU checks.
- `verify` checks the local files against `scripts/turbo_assets.json` (for `sr528`: including converted `weights/quicksrnet_small_1.5x.safetensors` size & SHA-256 and GPU `QuickSRNetUpscaler.probe()` → `quicksr=ok(1.5x)`; for **RTX 5090 `--profile recavsr720`**: all 6 `weights/recavsr_720p/*` files + `diffusers`/`einops` + `comfy_kitchen` W8A8 INT8-ConvRot + Wavelet-EMA GPU probe → `recavsr720=ok(int8_convrot+wavelet_ema)`), CUDA, FlashAttention (`FA4 -> FA3 -> FA2 -> SDPA` fallback), the `attention_varlen` + Triton `append_bf16` KV path (`kv_varlen=True` when a Flash varlen kernel is active; `JOI_H3_KV_VARLEN=0` reverts to `attention_with_kvcache`), the W4A8 extension, and (when `rtx50_le16g_352p_nvfp4` or `rtx50_recavsr720_nvfp4` is selected) cuBLASLt NVFP4 kernel availability without downloading. For `sr528`, confirm `"quicksrnet_converted": true` in `plan` and `quicksr=ok(1.5x)` in `verify`; for RTX 5090 `recavsr720`, confirm `"recavsr720_ready": true` in `plan` and `recavsr720=ok(int8_convrot+wavelet_ema)` in `verify` before reporting setup complete. Compare the exact revision, size and hash on failure. Preserve existing files. Run this as its own gate even if `prepare` succeeded.
- Dependency manifests are kept under `requirements/`. The setup command installs the pinned CUDA stack and then `requirements/turbo.txt` (which includes `diffusers>=0.37,<0.38` and `einops>=0.8` required by `recavsr720`); see `requirements/README.md` for the manual Turbo and DSH dependency files.
- `smoke` checks the H3 schedule (`sr528` / `h3only352`: step-0 skip `[4,6,8,11,12,18]`, step-1 reuse 32, clean interval 3, KV `h2/s1`; **RTX 5090 `recavsr720`**: full 44 layers with step-0 skip `[]`, step-1 reuse `0`, clean interval `1`, KV `h4/s2`), output dimensions (`sr528`: `960x528` / `528x960` / `528x528` + `"sr": "QuickSRNet_Small_1.5x"`; `h3only352`: `640x352` / `352x640` / `352x352`; **`recavsr720`**: `1280x720` / `720x1280` / `720x720` + `"sr": "ReCaVSR-5B EMA-150 (INT8-ConvRot + Wavelet-EMA)"`) and frame count, then decodes H.264 video and AAC audio. Report MP4 and JSON paths, frame count, dimensions, active `sr` & `quantization` route (`W4A8 ConvRot` vs `NVFP4 FWHT256`, plus `recavsr.quant` & `recavsr.color_fix` for 5090), warmup, measured generation fps, peak memory and GPU. Distinguish generation speed from 24 fps playback.
- Without a portrait or trusted cache, stop at installation verification and mark generation as untested. If the user also requested the studio, it can be launched independently. Report any failed step and the command to retry.

## RTX 5090 (32 GB) 720p real-time configuration (`--profile recavsr720`)

When deploying on a single **RTX 5090 (32 GB, SM120)** (or Blackwell GPU with ≥ 28 GB VRAM) and the user wants **real-time 720p** output (`1280×720` / `720×1280` / `720×720`), pass `--profile recavsr720` consistently to `plan`, `prepare`, `verify`, `smoke`, `setup`, and `serve` (or `--realtime 720` in `run.py` / `launch.sh`).

### Exact 5090 pipeline architecture & default settings

| Component | Exact configuration (`--profile recavsr720`) | Purpose & measured behavior |
| --- | --- | --- |
| **Stage 1 · H3 DiT (352p)** | Full 44 layers (`weights/turbo/avatar.pt`, **0 step-0 skip / 0 step-1 reuse / `clean_interval=1` / KV `h4/s2`**), auto-converted on-the-fly to Blackwell native **NVFP4 (`FWHT-256`)** + FP8 KV + CUDA Graphs (`route=rtx50_recavsr720_nvfp4`, `JOI_H3_352_50SERIES_P0=auto`, `JOI_H3_352_50SERIES_NVFP4=auto`, `cuda_pool_gib=30.0`) | Maximum lip-sync & motion quality with zero layer skipping while keeping Stage 1 well under real-time budget on SM120. |
| **Stage 1 · Video VAE** | Joi H3-fine-tuned **`TAEH3`** (`weights/taeh3.safetensors`, FP16, `channels_last`, microbatch enabled under P0) | Fast streaming 352p RGB decoding without upstream teeth blue-cast artifacts. |
| **Stage 2 · 720p SR DiT** | **`ReCaVSR-5B EMA-150`** (`weights/recavsr_720p/`, Apache-2.0, packaged under `avatar/h3/recavsr/` + `avatar/h3/recavsr720.py`), **W8A8 INT8-ConvRot-256** (`JOI_RECAVSR_QUANT=auto` → `int8_convrot` via `recavsr_int8::linear_convrot` custom_op) + **`torch.compile(mode="reduce-overhead")`** CUDA Graphs | Eliminates NVFP4 quantization temporal jitter in the SR stage (~50 dB PSNR vs pure BF16) while compiling cleanly into CUDA Graphs. |
| **Stage 2 · Decoder & Color Fix** | Compiled BF16 **FlashDecoder-S** (`JOI_RECAVSR_COMPILE_DECODER=1`) + **0 ms causal Wavelet-EMA** (`JOI_RECAVSR_COLOR_FIX=wavelet_ema`, `JOI_RECAVSR_WAVELET_EMA_ALPHA=0.25`, 5-level à trous B3-spline wavelet) + direct GPU `uint8` NHWC output | Suppresses framewise 352p color flicker re-injection and chunk-boundary seams at ~0 ms overhead; aspect-matched attention window `(22, 40)` landscape/square or `(40, 22)` portrait. |
| **Muxing & Encoding** | `JOI_WS_ASYNC_MUX=1` auto-enabled (pinned-memory async D2H + background encode thread); `JOI_VIDEO_CODEC=x264` default (`ultrafast+zerolatency`), optional `JOI_VIDEO_CODEC=nvenc` (`h264_nvenc` hardware encoder) | Prevents CPU encoding from stalling GPU chunks during live 720p streaming. |
| **Expected 5090 metrics** | **~25–27 FPS** steady-state on RTX 5090 (16:9 `1280×720` / 9:16 `720×1280`, >30 FPS on 1:1 `720×720`), peak VRAM **~24–26 GiB** (≥ 27 GiB free VRAM recommended before launch) | Real-time (>24 FPS) single-card 720p with ~6 GiB headroom on 32 GB RTX 5090. |

### Exact 5090 workflow commands

```sh
# 1. Inspect GPU, free VRAM (>= 27 GiB), diffusers/einops deps, and missing weights/recavsr_720p/*
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py plan --scope upload --profile recavsr720

# 2. One-shot install + prepare + verify + 720p smoke test (or run install / prepare / verify / smoke in stages)
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py setup --scope upload --profile recavsr720 --image portrait.png --audio speech.wav

# 3. Launch Studio + Live + real-time WebSocket defaulting to 720p on RTX 5090
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload --profile recavsr720
# Verify in another terminal:
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload --profile recavsr720
```

### Key environment variables & cold-compile cache notes (RTX 5090)

| Variable | Default (`recavsr720`) | Notes |
| --- | --- | --- |
| `JOI_RECAVSR_QUANT` | `auto` → `int8_convrot` | Recommended W8A8 INT8-ConvRot-256 (zero NVFP4 jitter, ~50 dB vs BF16). Optional overrides: `nvfp4` (faster, slightly more temporal noise) or `bf16`. |
| `JOI_RECAVSR_COLOR_FIX` | `wavelet_ema` | Causal EMA on à trous wavelet low-frequency delta (`0 ms` overhead). Optional overrides: `wavelet`, `adain`, `none`. |
| `JOI_RECAVSR_WAVELET_EMA_ALPHA` | `0.25` | Causal EMA update factor in `(0, 1]` (`1.0` equals framewise `wavelet`). |
| `JOI_RECAVSR_COMPILE_BLOCKS` / `JOI_RECAVSR_COMPILE_MODE` | `1` / `reduce-overhead` | Compiles all 30 Wan2.2-5B blocks into CUDA Graphs; set `0` only for debugging. |
| `JOI_RECAVSR_COMPILE_DECODER` | `1` | Compiles FlashDecoder-S for steady 4-frame blocks. |
| `JOI_RECAVSR_FUSE_QKV` | `0` | Optional `1` fuses QKV projections for minor speedup at slight precision delta. |
| `JOI_RECAVSR_DIR` | `<JOI_MODEL_ROOT>/weights/recavsr_720p` | Override to point at a local NVMe SSD copy of the 6 ReCaVSR files for faster cold load. |
| `JOI_WS_ASYNC_MUX` | `1` (auto on `recavsr720`) | Pinned-memory async D2H + background H.264/AAC encoding on WebSocket sessions. |
| `JOI_VIDEO_CODEC` | `x264` | Set `nvenc` to offload H.264 encoding to RTX 5090 hardware `h264_nvenc` (auto-falls back to `libx264` if unavailable). |
| `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` | `<repo>/.cache/.triton` & `.inductor` | **Important on Linux/multi-host setups**: keep both on fast **local SSD** (e.g. `/tmp/joi_cache_<host>`), not shared NFS/Ceph, to avoid compile-cache lock contention. |
| `PYTORCH_CUDA_ALLOC_CONF` | optional `expandable_segments:True` | Recommended on Linux 5090 deployments to reduce allocator fragmentation across H3 + ReCaVSR. |

- **First-run `torch.compile` warmup**: the first clip or session for a given aspect ratio (`1280×720`, `720×1280`, or `720×720`) takes **~45–60 s** to compile Inductor/Triton kernels and capture CUDA Graphs. Once cached in `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`, subsequent runs start quickly and reuse compiled graphs whenever the aspect ratio stays unchanged.
- **Dependencies**: `bootstrap.py install` installs `requirements/turbo.txt`, which includes `diffusers>=0.37,<0.38` and `einops>=0.8` alongside `torch==2.8.0+cu128`, `triton==3.4.0` (or `triton-windows==3.4.0.post21`), `comfy-kitchen==0.2.43`, and `flash_attn`. With `--current` on an existing Python 3.11/3.12 CUDA 12.8+/13.0 environment, verify `diffusers`, `einops`, and `comfy_kitchen.backends.cuda.int8_linear` are present before running `verify --profile recavsr720`.

## Launch and verify the studio & real-time WebSocket service

Start the first command in a persistent terminal or managed background process. Run the second in another terminal after the local URL appears. Use the same `--port N` for both if 8834 is occupied, and update the DSH `H3_WS_URL` if the port changes. Pass `--host 0.0.0.0` if a remote DSH Desktop plugin will connect over the LAN.

```sh
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload
# For remote DSH Desktop access on a trusted LAN:
# <PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py serve --scope upload --host 0.0.0.0
<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py health --scope upload
```

`serve` exposes **both** the HTTP Studio (`http://<host>:<port>/`, `/live`) and the real-time H3 WebSocket endpoint (`ws://<host>:<port>/v1/realtime/video`) on the same port and prints the real listener `PID` and all URLs (including `DSH Plugin H3_WS_URL`) on startup. `health` checks the Joi service identity (`joi-avatar-turbo`) on `/healthz`, idle readiness on `/readyz`, the studio page, the live player, **completes an HTTP 101 WebSocket upgrade probe on `/v1/realtime/video`** (verifying structured `invalid_request` JSON without touching the GPU), and prints the ready HTTP, Live, WebSocket (`WS`) URLs and listener `PID`. A busy service can return 503 until its job finishes. A successful health/route probe alone cannot confirm real-time GPU inference. Return the local studio link, live link, **real-time WebSocket URL (`ws://<host>:<port>/v1/realtime/video`) for the DSH plugin**, actual listener PID and stop instructions. Use Ctrl+C in the server terminal. Keep a requested studio running and close only temporary test processes.

## Failure recovery and gotchas

When any package install or `verify` check fails, diagnose the exact root cause first rather than blindly retrying or downgrading pinned versions:

- **PyTorch CUDA (`torch==2.8.0+cu128`) install failure, CPU-only torch, or `CUDA Error 803`**:
  - Verify the active interpreter is 64-bit CPython 3.11 (or 3.11/3.12 with `--current`) and not a Windows Store `WindowsApps` stub; check `torch.__version__`, `torch.cuda.is_available()`, and `nvidia-smi`.
  - If pip times out against `download.pytorch.org`, retry with `--retries 5 --timeout 180` or configure a PyTorch CUDA 12.8 wheel mirror while preserving the exact `torch==2.8.0+cu128` + `torchvision==0.23.0+cu128` versions (RTX 50-series / SM120 requires PyTorch with CUDA 12.8 support).
  - On Linux containers/Docker, **`CUDA error 803: system has unsupported display driver / cuda driver combination`** usually means `LD_LIBRARY_PATH` prepends `/usr/local/cuda-*/compat/` ahead of the host NVIDIA driver (`/usr/lib64/libcuda.so`). Strip the `compat` entry from `LD_LIBRARY_PATH` (or update the host NVIDIA driver to support CUDA 12.8 / Blackwell) and re-run `verify`.
- **Triton (`triton==3.4.0` / `triton-windows==3.4.0.post21`) install, compiler, or DLL failure**:
  - **Windows `ImportError: DLL load failed while importing libtriton`**: usually caused by an outdated Visual C++ runtime bundled with the base Python distribution (copying DLLs into `.venv\Scripts` is insufficient when the base interpreter directory carries an older runtime). Install/update the latest Microsoft Visual C++ Redistributable (x64) or recreate `.venv` with a newer official 64-bit CPython 3.11 interpreter, then re-run `install` and `verify`. Do not downgrade pinned CUDA/Triton packages to work around a runtime DLL mismatch.
  - **Triton JIT compile / cache errors** (`cl.exe` / `gcc` missing, `libcuda.so` not found, or stale cache after driver/GPU switch): install a C compiler (`gcc`/`build-essential` on Linux; Visual Studio Build Tools on Windows if compiling custom kernels), ensure `libcuda.so` is discoverable, clear `.cache/.triton`, and re-run `verify`.
- **FlashAttention wheel (`flash_attn` 2.8.x) install, ABI, glibc, or `flash_attn_varlen_func` failure**:
  - **Download failure or SHA-256 mismatch**: the installer downloads a pinned wheel from GitHub Releases into `.cache/joi-avatar-setup/`. If GitHub is unreachable or truncated, remove any partial `.whl` in `.cache/joi-avatar-setup/`, configure HTTP proxy / mirror download of the exact filename and SHA-256 from `WHEELS` in `scripts/bootstrap.py`, and re-run `install`.
  - **Linux `glibc < 2.32` or ABI mismatch (`undefined symbol: _ZN...`)**: inspect `ldd --version`, `python -c "import torch; print(torch.__version__, torch.compiled_with_cxx11_abi())"`, and `python --version`. The pinned Linux wheel requires `cp311`, `torch 2.8 + cu12`, `CXX11 ABI TRUE`, and `glibc >= 2.32`; Windows requires `cp311`, `torch 2.8.0+cu128`, `CXX11 ABI FALSE`. On an incompatible host or `--current` Python 3.12 env, either install a matching prebuilt wheel for that exact `(py, torch, cuda, cxx11abi)` tuple or build from source (`pip install flash-attn --no-build-isolation --no-deps`).
  - **Runtime fallback if FlashAttention or `flash_attn_varlen_func` misbehaves on a specific wheel/driver**:
    - `LiveBlocks` automatically enables `flash_attn_varlen_func` + Triton `append_bf16` whenever a Flash varlen kernel (`FA4`/`FA3`/`FA2`) is active (on both RTX 4090 and RTX 50-series) and falls back automatically when running on `sdpa`.
    - Set `JOI_H3_KV_VARLEN=0` to revert strictly to `attention_with_kvcache` while keeping FlashAttention active.
    - Set `JOI_ATTENTION_BACKEND=sdpa` as a last-resort fallback to run without FlashAttention (slower, zero custom attention wheels required).
- **`comfy-kitchen==0.2.43` wheel / missing W4A8 or NVFP4 cuBLASLt kernels**:
  - Install strictly with binary wheels (`pip install --only-binary=:all: --no-deps comfy-kitchen==0.2.43`) matching 64-bit CPython 3.11 + `torch==2.8.0+cu128`. On a `--current` CPython 3.12 environment where `0.2.43` has no cp312 wheel, use a compatible binary `comfy-kitchen` wheel built for cp312 and verify `python -c "from comfy_kitchen.backends import cuda as ck; print(ck._EXT_AVAILABLE, ck._CUBLASLT_AVAILABLE, hasattr(ck, 'w4a8_packed_linear'))"`.
  - If `_EXT_AVAILABLE` is `False` (missing `w4a8_packed_linear`), check CUDA/PyTorch ABI compatibility and reinstall the binary wheel.
  - On RTX 50-series ≤ 16 GB (`rtx50_le16g_352p_nvfp4`), if `_CUBLASLT_AVAILABLE` is `False` or NVFP4 fails, check driver/CUDA 12.8+ runtime or temporarily set `JOI_H3_352_50SERIES_NVFP4=0` to fall back to W4A8 ConvRot with P0 low-VRAM active.
- **`requirements/turbo.txt` package install failures (`av`, `opencv-python-headless`, `gguf`, `safetensors`, `fastapi`/`uvicorn`/`websockets`)**:
  - If `av` or `opencv-python-headless` tries to compile from source and fails (missing FFmpeg headers / CMake), you are almost certainly on an unsupported Python version/architecture (e.g. 32-bit or non-3.11/3.12). Switch to 64-bit CPython 3.11 and retry with `--only-binary=:all:` for compiled packages.
  - On PyPI timeouts, pass a regional PyPI mirror (`PIP_INDEX_URL=...`) while keeping `download.pytorch.org/whl/cu128` for `torch`/`torchvision`. If `pip check` reports conflicting transitive versions in a reused `--current` env, prefer a clean `.venv` via `bootstrap.py install`.
- **Legacy upstream `weights/taeh3.safetensors` SHA-256 mismatch (`taeh3_legacy_detected: true` or `4fd022bf...` vs `69a18eaa...`)**:
  - The original upstream `madebyollin/taehv` `taeh3.safetensors` has the exact same file size (`22,709,752` B) as Joi's H3-fine-tuned replacement, but produces cyan/blue teeth color casts and facial artifacts on H3 latents.
  - Run `<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py prepare --scope upload` (or `python run.py assets prepare --scope upload`) to automatically download and replace it with Joi's fine-tuned `weights/taeh3.safetensors` (SHA-256 `69a18eaa7bc31d8e5178ddae3e068cf4be7d80d52d7400dba65104c3d1435ac4`) from `tencent/Joi-C1-Avatar` (latest `main`), then re-run `verify`.
- **QuickSRNet 1.5× auto-download or conversion failure (`quicksrnet_converted: false`, SHA-256 mismatch, or `quicksr=ok(1.5x)` missing in `verify`)**:
  - `prepare` downloads Qualcomm's official BSD-3 checkpoint (`https://github.com/quic/aimet-model-zoo/releases/download/phase_2_january_artifacts/quicksrnet_small_1.5x_checkpoint_float32.pth.tar`, 282,589 B, SHA-256 `d82f213361f4adc4e85d47728f0a59a3be3014f8013cc6219b0f20507b75487a`) into `<JOI_MODEL_ROOT>/.cache/turbo_assets/quicksrnet_small_1.5x_checkpoint_float32.pth.tar` and converts its 8 pure float32 tensors into `<JOI_MODEL_ROOT>/weights/quicksrnet_small_1.5x.safetensors` (92,140 B, SHA-256 `54ef7ae3228bebcb949d0dc5a6e0bf2a6b8258269c09d700a6b4ed7a034b156e`).
  - If GitHub Releases is blocked/unreachable on the host, download that exact `.pth.tar` on another machine, place it at `<JOI_MODEL_ROOT>/.cache/turbo_assets/quicksrnet_small_1.5x_checkpoint_float32.pth.tar`, and re-run `bootstrap.py prepare` — `quicksrnet_source()` automatically reuses the verified offline file and converts it locally without network access.
  - If `weights/quicksrnet_small_1.5x.safetensors` has a size/SHA-256 mismatch or fails the GPU `probe()` in `verify`, remove the partial/corrupted `weights/quicksrnet_small_1.5x.safetensors` (and any truncated `.pth.tar` in `.cache/turbo_assets/`), then re-run `bootstrap.py prepare` followed by `bootstrap.py verify` and confirm `quicksrnet_converted: true` + `quicksr=ok(1.5x)`.
- **RTX 5090 720p (`--profile recavsr720`) setup, weights, `int8_linear`, or `torch.compile` issues**:
  - **Missing `diffusers` or `einops`** (`modules.recavsr720` non-empty in `plan`): install `pip install "diffusers>=0.37,<0.38" "einops>=0.8"` (included automatically by `bootstrap.py install` via `requirements/turbo.txt`) and re-run `verify --profile recavsr720`.
  - **Missing `weights/recavsr_720p/*` (`recavsr720_ready: false`)**: run `<PYTHON> skills/setup-joi-avatar-turbo/scripts/bootstrap.py prepare --scope upload --profile recavsr720` (fetches all 6 SHA-256-verified files from Hugging Face `tencent/Joi-C1-Avatar` with automatic `hf-mirror.com` fallback), or point `JOI_RECAVSR_DIR` to a verified local directory containing `transformer.safetensors`, `flashdecoder.safetensors`, `prompt.safetensors`, `model_config.json`, `vae_config.json`, and `flashdecoder_config.json`.
  - **Missing `comfy-kitchen` `int8_linear` / `quantize_int8_convrot_weight` kernel**: verify `python -c "from comfy_kitchen.backends import cuda as ck; print(hasattr(ck, 'int8_linear'), hasattr(ck, 'quantize_int8_convrot_weight'), ck._CUBLASLT_AVAILABLE)"`; reinstall the pinned binary wheel `comfy-kitchen==0.2.43` matching CPython 3.11 + `torch==2.8.0+cu128` (or use `JOI_RECAVSR_QUANT=bf16` temporarily for diagnostics).
  - **Slow or stalled first-run `torch.compile(reduce-overhead)` warmup / NFS cache lock**: move `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` to a fast per-host local SSD path (e.g. `/tmp/joi_recavsr720_cache_$(hostname -s)`). Allow ~45–60 s on the first aspect-ratio capture; for quick non-compiled diagnostics set `JOI_RECAVSR_COMPILE_BLOCKS=0 JOI_RECAVSR_COMPILE_DECODER=0`.
- **CUDA Out-of-Memory (OOM) or sudden Windows WDDM Shared Memory FPS drop**:
  - Check `nvidia-smi` (and on Windows, Task Manager → Performance → GPU → Dedicated vs Shared GPU Memory). Desktop/browser/background apps often reserve 1–4 GiB of VRAM before Joi starts.
  - Ask the user to release pre-existing VRAM (close heavy browser tabs/hardware acceleration, Wallpaper Engine, OBS, games, Ollama/ComfyUI/other Python CUDA processes, or switch displays to iGPU if available) so **≥ 27 GiB** is free on 32 GB RTX 5090 (`recavsr720`), **≥ 15 GiB** is free on 16 GB RTX 50-series GPUs, or **≥ 19 GiB** is free on 24 GB RTX 4090 GPUs, then retry `smoke` / `serve`.
- **Port 8834 already in use**: inspect the listener before stopping anything. On Windows use `Get-NetTCPConnection -LocalPort 8834 -State Listen | Select-Object LocalPort,OwningProcess` and `Get-CimInstance Win32_Process -Filter "ProcessId=<pid>" | Select-Object CommandLine`; on Linux use `ss -ltnp 'sport = :8834'`. Verify whether `/healthz` reports `"service": "joi-avatar-turbo"`. Stop an old listener only after confirming it is a stale deployment you intend to replace (and confirm no supervisor restarts it), or choose another `--port N` for both `serve` and `health` and update DSH `H3_WS_URL` accordingly.
- **Hugging Face large-file download appears stalled**: a single-connection download may pause before flushing the first block; do not confuse that with an auth error. Check partial growth under `<model-root>/.cache/turbo_assets/<pinned-revision>/`, retry via `HF_ENDPOINT=https://hf-mirror.com` (or `--hf-endpoint https://hf-mirror.com`), and optionally install `hf_xet` for faster Xet transfers. Preserve partial files during retries and always let `verify` validate full size and SHA-256 before moving files into `weights/` — never bypass the manifest.
- **`/v1/prepare` or `smoke` preparation errors / high-RAM Qwen memory tuning**: inspect `outputs/prepare/<hash>/prepare.log`. Keep upload Qwen prompt encoding on CPU (as configured in `scripts/elite44l/prepare_input.py`) while Video/Audio VAEs use CUDA; CUDA BF16 Qwen encoding on RTX 4090 can produce non-finite hidden states. On hosts where `qwen_cpu.resident` auto-activates (total RAM ≥ 90 GiB & available RAM ≥ 60 GiB), Qwen holds ~48 GiB in RAM for fast live prompt updates; if other large workloads share the machine and cause host memory pressure, set `JOI_QWEN_RESIDENT=0` to revert to low-RAM layer streaming.
- **Background process and listener PID on Windows**: `.venv\Scripts\python.exe` may act as a launcher whose child process owns the listening socket. Use the `PID` printed by `serve` / `health` (or confirm via `Get-NetTCPConnection -LocalPort <port> -State Listen | Select-Object OwningProcess`). If PowerShell 5 `Start-Process` fails with `Item has already been added. Key in dictionary: 'NO_PROXY' ... 'no_proxy'`, launch `serve` in a managed terminal or via Python `subprocess.Popen` with stdout/stderr redirected to log files instead of passing PowerShell's case-insensitive environment table, then verify `/readyz` and report a stop command for the actual listener PID.
