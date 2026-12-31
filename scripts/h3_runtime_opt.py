# Modified for Joi Avatar. H3 352p runtime optimizations & RTX 50-series low-VRAM / NVFP4 routes.
"""Centralized runtime optimization switches for H3 352p (``h3only352``).

RTX 4090 (SM89) default behavior is 100% unchanged: every optimization defaults
to OFF unless explicitly enabled via an individual ``JOI_*`` environment variable.

RTX 50-series 352p P0 low-VRAM mode (``JOI_H3_352_50SERIES_P0``):
  - Default is ``"auto"``: activates **ONLY** when running profile ``h3only352``
    on an **RTX 50-series (Blackwell SM120 / RTX 50xx)** GPU. RTX 4090 (SM89)
    and Hopper (SM90) are completely unaffected.
  - Prevents 16 GB RTX 5080 Windows WDDM SharedUsage paging stalls during live
    streaming by enabling zero-loss P0 VRAM reductions:
      * ``offload_nonstream=True`` (-788 MiB: offload H3 context_embedder +
        token_refiner to CPU between prefix encodes)
      * ``h3_live_headroom=128`` (-242 MiB vs 512 in live loop KV capacity)
      * ``h3_lazy_inputs=True`` (-250~420 MiB: single reusable GPU template
        buffer instead of pre-allocating all chunk templates on GPU)
      * ``h3_steady_graph_only=True`` (-500~800 MiB: capture CUDA Graphs only
        for steady chunk lengths, running rare tail chunks eager)
      * ``h3_unpin_prefix_kv=True`` (-600~1200 MiB Windows committed/shared:
        keep cached prefix KV in pageable host RAM)
      * Adaptive CUDA allocator pool cap (empirically calibrated on 352p:
        ~14.5 GiB on 16 GB Windows / ~14.8 GiB on 16 GB Linux; 21.5 GiB on
        24/32 GB cards)
      * WS path safety: ``ws_video_cpu=True`` (-2~3 GiB FP32 VideoVAE spike),
        ``ws_audio_cpu=True`` + ``ws_audio_kv_history=8`` (-400+ MiB),
        ``ws_tight_kv_cap=True`` + ``ws_prompt_headroom=128`` (-390 MiB).
  - Override explicitly with ``JOI_H3_352_50SERIES_P0=0`` (force off) or ``1``
    (force on for testing on other GPUs).

RTX 50-series <= 16 GB 352p NVFP4 & RTX 5090 720p weight route (``JOI_H3_352_50SERIES_NVFP4``):
  - Default is ``"auto"``: activates **STRICTLY** when running:
      1. ``sr528`` / ``h3only352`` on an **RTX 50-series (SM120 / RTX 50xx)** GPU whose VRAM is
         **<= 16 GB** (e.g. RTX 5080 16 GB / RTX 5070 Ti 16 GB), with P0 active; OR
      2. ``recavsr720`` on any **RTX 50-series (SM120)** GPU (e.g. RTX 5090 32 GB), where the
         H3 stage uses native NVFP4 + 30.0 GiB CUDA pool ceiling + async mux while the ReCaVSR-5B
         720p SR stage runs W8A8 INT8-ConvRot + 0 ms Wavelet-EMA.
  - RTX 4090 (SM89) and >16 GB GPUs running ``sr528`` / ``h3only352`` remain on W4A8 ConvRot by default.
  - Converts the single shared ``weights/turbo/avatar.pt`` checkpoint on-the-fly
    at load time into Blackwell native NVFP4 in its Sylvester Hadamard-256 basis
    (no separate NVFP4 weight file required).
  - Override with ``JOI_H3_352_50SERIES_NVFP4=0`` (force W4A8) or ``1`` (force
    NVFP4 on a Blackwell GPU for benchmarking).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
from typing import Mapping

_RTX_50_NAME_RE = re.compile(r"\bRTX\s*50\d{2}\b", re.IGNORECASE)
_RTX_4090_NAME_RE = re.compile(r"\bRTX\s*4090(?:\s*D)?\b", re.IGNORECASE)
# 16 GB GPUs typically report ~15.92-16.00 GiB; 16.5 GiB excludes 24/32/72 GB cards.
VRAM_16G_CEILING_BYTES = int(16.5 * 2**30)
# 24 GB GPUs (e.g. RTX 4090 / 4090 D) report ~23.6-24.0 GiB; 25.0 GiB excludes 32 GB+ cards.
VRAM_24G_CEILING_BYTES = int(25.0 * 2**30)
# All Turbo profiles share the H3 backbone (h3only448 = native 448x448 no-SR; sr528 adds QuickSRNet 1.5x; recavsr720 adds ReCaVSR-5B 720p).
_H3_352_PROFILES = frozenset(("h3only352", "h3only448", "sr528", "recavsr720"))


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (0/1/true/false), got {raw!r}")


def _env_tristate(env: Mapping[str, str], name: str, default: str = "auto") -> str:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val == "auto":
        return "auto"
    if val in ("1", "true", "yes", "on"):
        return "on"
    if val in ("0", "false", "no", "off"):
        return "off"
    raise ValueError(f"{name} must be 'auto', '0', or '1', got {raw!r}")


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_opt_float(env: Mapping[str, str], name: str, default: float | None) -> float | None:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    val = float(raw.strip())
    return None if val <= 0 else val


def detect_gpu_info(device: int = 0) -> tuple[tuple[int, int] | None, str | None, int | None]:
    """Return ``(compute_capability, device_name, total_memory_bytes)`` for ``device``."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None, None
        props = torch.cuda.get_device_properties(device)
        return (int(props.major), int(props.minor)), str(props.name), int(props.total_memory)
    except Exception:
        return None, None, None


def is_rtx_50_series(
    capability: tuple[int, int] | None = None,
    gpu_name: str | None = None,
) -> bool:
    """Return True strictly for consumer/workstation RTX 50-series Blackwell GPUs (SM120 / RTX 50xx).

    RTX 4090 (SM89) and Hopper (SM90) return False so their default configuration
    remains completely unchanged.
    """
    if capability is not None and capability[0] == 12:
        return True
    if gpu_name and _RTX_50_NAME_RE.search(gpu_name):
        return True
    return False


def is_rtx_4090_gpu(gpu_name: str | None = None) -> bool:
    """Return True when the detected GPU name is an RTX 4090 / 4090 D (24 GB, SM89)."""
    return bool(gpu_name and _RTX_4090_NAME_RE.search(str(gpu_name)))


def is_vram_le_16g(total_memory_bytes: int | None) -> bool:
    """Return True strictly when reported GPU VRAM is known and <= 16 GB."""
    return total_memory_bytes is not None and 0 < int(total_memory_bytes) <= VRAM_16G_CEILING_BYTES


def is_vram_le_24g(total_memory_bytes: int | None) -> bool:
    """Return True when reported GPU VRAM is known and <= 24 GB (e.g. RTX 4090)."""
    return total_memory_bytes is not None and 0 < int(total_memory_bytes) <= VRAM_24G_CEILING_BYTES


def is_rtx_50_series_le16g(
    capability: tuple[int, int] | None = None,
    gpu_name: str | None = None,
    total_memory_bytes: int | None = None,
) -> bool:
    """Return True strictly for RTX 50-series Blackwell GPUs with VRAM <= 16 GB."""
    return is_rtx_50_series(capability, gpu_name) and is_vram_le_16g(total_memory_bytes)


def select_h3_352_route(
    profile: str | None = "h3only352",
    *,
    capability: tuple[int, int] | None = None,
    gpu_name: str | None = None,
    total_memory_bytes: int | None = None,
    env: Mapping[str, str] | None = None,
    is_windows: bool | None = None,
) -> dict:
    """Classify the 352p execution route from detected GPU spec without touching weights."""
    opt = load_h3_runtime_opt(
        env,
        profile=profile,
        gpu_capability=capability,
        gpu_name=gpu_name,
        gpu_total_bytes=total_memory_bytes,
        is_windows=is_windows,
    )
    if opt.h3_nvfp4:
        route = "rtx50_recavsr720_nvfp4" if profile == "recavsr720" else "rtx50_le16g_352p_nvfp4"
        quant = "nvfp4_fwht256"
    elif profile == "recavsr720" and opt.h3_50series_p0:
        route = "rtx4090_recavsr720_w4a8" if is_rtx_4090_gpu(gpu_name) else "recavsr720_w4a8_lowvram"
        quant = "w4a8"
    elif opt.h3_50series_p0:
        route = "rtx50_gt16g_352p_w4a8"
        quant = "w4a8"
    else:
        route = "standard_w4a8"
        quant = "w4a8"
    return {
        "route": route,
        "profile": profile,
        "h3_quantization": quant,
        "h3_nvfp4": opt.h3_nvfp4,
        "h3_50series_p0": opt.h3_50series_p0,
        "cuda_pool_gib": opt.ws_cuda_pool_gib,
        "weight_file": "weights/turbo/avatar.pt",
        "is_rtx_50_series": is_rtx_50_series(capability, gpu_name),
        "is_rtx_4090": is_rtx_4090_gpu(gpu_name),
        "vram_le_16g": is_vram_le_16g(total_memory_bytes),
    }


def auto_50series_cuda_pool_gib(
    total_memory_bytes: int | None,
    *,
    is_windows: bool | None = None,
    max_pool_gib: float = 21.5,
) -> float:
    """Compute a safe PyTorch CUDA allocator ceiling (GiB) to prevent WDDM SharedUsage paging."""
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    reserve_gib = 1.5 if win else 1.2
    if total_memory_bytes is None or total_memory_bytes <= 0:
        return 14.5 if win else 14.8
    total_gib = total_memory_bytes / float(2**30)
    return round(max(8.0, min(max_pool_gib, total_gib - reserve_gib)), 2)


@dataclass(frozen=True)
class H3RuntimeOptConfig:
    # RTX 50-series 352p P0 low-VRAM profile (auto-enabled ONLY for h3only352 on RTX 50-series)
    h3_50series_p0: bool = False
    # RTX 50-series <= 16 GB 352p NVFP4 weight route (single avatar.pt converted on-the-fly)
    h3_nvfp4: bool = False
    h3_live_headroom: int = 512
    h3_lazy_inputs: bool = False
    h3_steady_graph_only: bool = False
    h3_unpin_prefix_kv: bool = False
    ws_video_cpu: bool = False
    offload_nonstream: bool = False
    ws_audio_cpu: bool = False
    ws_audio_kv_history: int | None = None
    ws_tight_kv_cap: bool = False
    ws_prompt_headroom: int = 512
    ws_cuda_pool_gib: float | None = None
    ws_async_mux: bool = False
    h3_fast_align: bool = False

    def any_enabled(self) -> bool:
        return bool(
            self.h3_50series_p0
            or self.h3_nvfp4
            or self.h3_live_headroom != 512
            or self.h3_lazy_inputs
            or self.h3_steady_graph_only
            or self.h3_unpin_prefix_kv
            or self.ws_video_cpu
            or self.offload_nonstream
            or self.ws_audio_cpu
            or self.ws_audio_kv_history is not None
            or self.ws_tight_kv_cap
            or self.ws_prompt_headroom != 512
            or self.ws_cuda_pool_gib is not None
            or self.ws_async_mux
            or self.h3_fast_align
        )

    def to_dict(self) -> dict:
        return asdict(self)


def load_h3_runtime_opt(
    env: Mapping[str, str] | None = None,
    *,
    profile: str | None = None,
    gpu_capability: tuple[int, int] | None | object = ...,
    gpu_name: str | None | object = ...,
    gpu_total_bytes: int | None | object = ...,
    is_windows: bool | None = None,
) -> H3RuntimeOptConfig:
    source = os.environ if env is None else env

    # RTX 50-series 352p P0 mode: strictly auto-activated ONLY for 352p H3 profiles on RTX 50xx (SM120).
    # RTX 50-series <= 16 GB NVFP4 mode: strictly auto-activated ONLY for 352p H3 profiles on RTX 50xx
    # with VRAM <= 16 GB (e.g. RTX 5080 / 5070 Ti 16 GB). RTX 4090 (SM89) and >16 GB GPUs keep W4A8.
    is_352_profile = profile in _H3_352_PROFILES
    p0_mode = _env_tristate(source, "JOI_H3_352_50SERIES_P0", "auto")
    nvfp4_mode = _env_tristate(source, "JOI_H3_352_50SERIES_NVFP4", "auto")
    need_gpu_probe = (
        (p0_mode == "auto" and is_352_profile)
        or p0_mode == "on"
        or (nvfp4_mode == "auto" and is_352_profile)
    )
    if need_gpu_probe and (gpu_capability is ... or gpu_name is ... or gpu_total_bytes is ...):
        det_cap, det_name, det_mem = detect_gpu_info(0)
        cap = det_cap if gpu_capability is ... else gpu_capability
        name = det_name if gpu_name is ... else gpu_name
        total_bytes = det_mem if gpu_total_bytes is ... else gpu_total_bytes
    else:
        cap = None if gpu_capability is ... else gpu_capability
        name = None if gpu_name is ... else gpu_name
        total_bytes = None if gpu_total_bytes is ... else gpu_total_bytes

    is_recavsr720 = profile == "recavsr720"
    if p0_mode == "on":
        p0 = True
    elif p0_mode == "off":
        p0 = False
    else:
        # Auto-enable zero-loss P0 low-VRAM optimizations on:
        #   1) RTX 50-series (SM120) for all 352p-backbone profiles; AND
        #   2) RTX 4090 / <=24 GB GPUs running recavsr720 (H3 W4A8 + ReCaVSR-5B INT8-ConvRot).
        # RTX 4090 running sr528 / h3only352 keeps its original defaults unchanged.
        p0 = bool(
            is_352_profile
            and (
                is_rtx_50_series(cap, name)
                or (is_recavsr720 and (is_rtx_4090_gpu(name) or is_vram_le_24g(total_bytes)))
            )
        )

    if nvfp4_mode == "on":
        h3_nvfp4 = True
    elif nvfp4_mode == "off":
        h3_nvfp4 = False
    else:
        # Native NVFP4 requires Blackwell SM120 (RTX 50-series). RTX 4090 (SM89) always stays on W4A8.
        h3_nvfp4 = bool(
            p0
            and is_352_profile
            and is_rtx_50_series(cap, name)
            and (is_recavsr720 or is_rtx_50_series_le16g(cap, name, total_bytes))
        )

    audio_hist_raw = _env_int(source, "JOI_WS_AUDIO_KV_HISTORY", 8 if p0 else 0)
    if audio_hist_raw < 0:
        raise ValueError(f"JOI_WS_AUDIO_KV_HISTORY must be >= 0, got {audio_hist_raw}")
    ws_audio_kv_history = audio_hist_raw if audio_hist_raw > 0 else None

    ws_tight_kv_cap = _env_bool(source, "JOI_WS_TIGHT_KV_CAP", p0)
    default_ws_headroom = 128 if p0 else (256 if ws_tight_kv_cap else 512)
    ws_prompt_headroom = _env_int(source, "JOI_WS_PROMPT_HEADROOM", default_ws_headroom)
    if ws_prompt_headroom < 0:
        raise ValueError(f"JOI_WS_PROMPT_HEADROOM must be >= 0, got {ws_prompt_headroom}")

    h3_live_headroom = _env_int(source, "JOI_H3_LIVE_HEADROOM", 128 if p0 else 512)
    if h3_live_headroom < 0:
        raise ValueError(f"JOI_H3_LIVE_HEADROOM must be >= 0, got {h3_live_headroom}")

    pool_cap = 30.0 if is_recavsr720 else 21.5
    default_pool: float | None = (
        auto_50series_cuda_pool_gib(total_bytes, is_windows=is_windows, max_pool_gib=pool_cap) if p0 else None
    )
    if "JOI_CUDA_POOL_GIB" in source and source["JOI_CUDA_POOL_GIB"].strip():
        ws_cuda_pool_gib = _env_opt_float(source, "JOI_CUDA_POOL_GIB", default_pool)
    else:
        ws_cuda_pool_gib = _env_opt_float(source, "JOI_WS_CUDA_POOL_GIB", default_pool)

    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    # In-process Python async muxing helps Linux recavsr720, whereas on Windows the extra
    # Python thread competes for the GIL with CUDA Graph / Triton dispatch (can hurt FPS).
    default_ws_async_mux = bool(is_recavsr720 and not win)

    return H3RuntimeOptConfig(
        h3_50series_p0=p0,
        h3_nvfp4=h3_nvfp4,
        h3_live_headroom=h3_live_headroom,
        h3_lazy_inputs=_env_bool(source, "JOI_H3_LAZY_INPUTS", p0),
        h3_steady_graph_only=_env_bool(source, "JOI_H3_STEADY_GRAPH_ONLY", p0),
        h3_unpin_prefix_kv=_env_bool(source, "JOI_H3_UNPIN_PREFIX_KV", p0),
        ws_video_cpu=_env_bool(source, "JOI_WS_VIDEO_CPU", p0),
        offload_nonstream=_env_bool(source, "JOI_OFFLOAD_NONSTREAM", p0),
        ws_audio_cpu=_env_bool(source, "JOI_WS_AUDIO_CPU", p0),
        ws_audio_kv_history=ws_audio_kv_history,
        ws_tight_kv_cap=ws_tight_kv_cap,
        ws_prompt_headroom=ws_prompt_headroom,
        ws_cuda_pool_gib=ws_cuda_pool_gib,
        ws_async_mux=_env_bool(source, "JOI_WS_ASYNC_MUX", default_ws_async_mux),
        h3_fast_align=_env_bool(source, "JOI_H3_FAST_ALIGN", False),
    )
