# Modified for Joi Avatar. Single-GPU s300 inference and local streaming.
"""One set of sampler settings for the CLI, local server and live sessions.

Profiles follow the Joi C1-Avatar Turbo 44-layer H3 LipSync s300 backbone (short side = 352):
  recavsr720 Real-time 720p via 44-layer H3 352p + TAEH3 + ReCaVSR-5B EMA-150 (W8A8 INT8-ConvRot +
             0 ms Wavelet-EMA + CUDA Graph + FlashDecoder-S) -> 1280x720 / 720x1280 / 720x720:
             - RTX 4090 / 4090 D (24 GB, SM89): **default profile** on RTX 4090, auto-selecting the
               verified ``5090d`` schedule (skip_s0=[4,6,8,11,12,18] / reuse=32 / clean=2 / h2/s1) +
               W4A8 ConvRot H3 + P0 low-VRAM optimizations + auto ``h264_nvenc`` (with ``libx264``
               fallback), **square-only (720x720)**: any input portrait is short-edge resized to 352
               and center-cropped to 352x352 before H3 encoding. For landscape/portrait (16:9 / 9:16)
               outputs on RTX 4090, explicitly select ``--profile sr528``.
             - RTX 5090 D (32 GB, SM120): auto-selects ``5090d`` schedule + NVFP4 H3 + auto ``h264_nvenc``
               (~27.1 FPS steady post-warmup / 25.4 FPS incl. first chunk, median chunk 640.2 ms) across
               16:9, 9:16, and 1:1.
             - Full RTX 5090 (32 GB, SM120): auto-selects ``full`` (Full-44L, 0 skip / 0 reuse /
               clean=1 / h4/s2) + NVFP4 H3 across 16:9, 9:16, and 1:1.
             Override explicitly via JOI_RECAVSR720_MODE=auto|full|balanced|5090d,
             JOI_VIDEO_CODEC=auto|nvenc|x264, and JOI_SQUARE_ONLY=auto|1|0.
  sr528      540p class (default on non-4090 GPUs; recommended on RTX 4090 when landscape/portrait
             16:9 or 9:16 output is required): H3 352p + lightweight Qualcomm QuickSRNet_Small 1.5x
             (BSD-3) -> 960x528 / 528x960 / 528x528 (29 FPS steady on RTX 4090)
  h3only352  optional H3 native 352p (640x352 / 352x640 / 352x352, no super-resolution)
  h3only448  optional H3 native 448x448 square (no super-resolution; recommended lightweight option
             for RTX 4090 and RTX 50-series <= 16 GB; non-square inputs are short-edge resized to 448
             and center-cropped to 448x448; 28x28 latent = 196 patches/frame)

Note on low-VRAM runtime mode (see scripts/h3_runtime_opt.py):
  - RTX 4090 (SM89, 24 GB): ``recavsr720`` (default) automatically enables P0 low-VRAM runtime options
    while staying on W4A8 ConvRot (SM89 does not use SM120 NVFP4); ``sr528`` and ``h3only352`` keep
    their original defaults unchanged.
  - RTX 50-series (Blackwell SM120 / RTX 50xx, e.g. RTX 5080 16 GB, RTX 5090 32 GB):
    352p H3 profiles automatically enable the zero-loss P0 low-VRAM runtime options
    (JOI_H3_352_50SERIES_P0=auto; set 0 to disable or 1 to force on).
"""

import json
import os
from pathlib import Path
import re

MANIFEST = json.loads(Path(__file__).with_name("turbo_assets.json").read_text(encoding="utf-8"))
CHECKPOINT_NAME = "weights/turbo/avatar.pt"
SHA44 = MANIFEST["core"][CHECKPOINT_NAME][1]
TAEH3_NAME = "weights/taeh3.safetensors"
SHA_TAEH3 = MANIFEST["core"][TAEH3_NAME][1]
QUICKSR_NAME = "weights/quicksrnet_small_1.5x.safetensors"
SHA_QUICKSR = MANIFEST["core"][QUICKSR_NAME][1]
RECAVSR_DIR_NAME = "weights/recavsr_720p"
SKIP_S0 = [4, 6, 8, 11, 12, 18]
DEFAULT_PROFILE = "sr528"

_RTX_5090_D_RE = re.compile(r"\bRTX\s*5090\s*D\b", re.IGNORECASE)
_RTX_4090_RE = re.compile(r"\bRTX\s*4090(?:\s*D)?\b", re.IGNORECASE)

PROFILES = {
    "sr528": dict(size=352, reuse=32, clean=3, history=2, sink=1, sr="quicksr_1.5x"),
    "h3only352": dict(size=352, reuse=32, clean=3, history=2, sink=1),
    "h3only448": dict(size=448, reuse=32, clean=3, history=2, sink=1),
    "recavsr720": dict(size=352, reuse=0, clean=1, history=4, sink=2, sr="recavsr_720p"),
}

RECAVSR720_MODES = {
    "full": dict(size=352, reuse=0, clean=1, history=4, sink=2, sr="recavsr_720p"),
    "balanced": dict(size=352, reuse=24, clean=2, history=4, sink=2, sr="recavsr_720p"),
    "5090d": dict(size=352, reuse=32, clean=2, history=2, sink=1, sr="recavsr_720p"),
}

REALTIME_ALIASES = {
    "540": "sr528",
    "528": "sr528",
    "448": "h3only448",
    "352": "h3only352",
    "720": "recavsr720",
}

DELIVERY = {
    352: (640, 352),
    448: (448, 448),
    528: (960, 528),
    720: (1280, 720),
}

LATENT_SHAPES = {
    352: (40, 22),  # 16x VAE spatial compression: 640x352 / 352x640 / 352x352
    448: (28, 28),  # 16x VAE spatial compression: native 448x448 square (no SR)
}


def resolve_recavsr_dir(model_root: Path) -> Path:
    """Resolve the ReCaVSR-5B 720p weights directory (JOI_RECAVSR_DIR overrides model_root default)."""
    env_dir = os.getenv("JOI_RECAVSR_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path(model_root).expanduser() / RECAVSR_DIR_NAME).resolve()


def target_latent_hw(short_side, src_h, src_w, *, force_square: bool = False):
    """Return H3 (latent_h, latent_w) with short side pinned to `short_side` (including square)."""
    long_side, short = LATENT_SHAPES[short_side]
    if force_square or src_h == src_w:
        return short, short
    if src_h < src_w:
        return short, long_side
    return long_side, short


def is_rtx_4090(gpu_name=None):
    """Return True when the detected GPU name is an RTX 4090 / RTX 4090 D (24 GB, SM89)."""
    return bool(gpu_name and _RTX_4090_RE.search(str(gpu_name)))


def is_rtx_5090_d(gpu_name=None):
    """Return True when the detected GPU name is an RTX 5090 D (2375 AI TOPS, -29% vs full 5090)."""
    return bool(gpu_name and _RTX_5090_D_RE.search(str(gpu_name)))


def default_profile_for_gpu(gpu_name=None, env=None):
    """Return the default profile for the detected GPU.

    RTX 4090 / 4090 D defaults to ``recavsr720`` (5090D schedule + low-VRAM + square-only 720x720);
    other GPUs default to ``DEFAULT_PROFILE`` (``sr528``) unless ``JOI_DEFAULT_PROFILE`` overrides it.
    """
    source = os.environ if env is None else env
    raw = (source.get("JOI_DEFAULT_PROFILE") or "").strip().lower()
    if raw:
        if raw not in PROFILES:
            raise ValueError(f"JOI_DEFAULT_PROFILE must be one of {tuple(PROFILES)}, got {raw!r}")
        return raw
    return "recavsr720" if is_rtx_4090(gpu_name) else DEFAULT_PROFILE


def resolve_profile(name=None, *, realtime=None, gpu_name=None, env=None):
    """Resolve a profile name or --realtime shorthand into a canonical profile key."""
    if realtime is not None:
        if realtime not in REALTIME_ALIASES:
            raise ValueError(f"Unsupported realtime mode: {realtime}")
        return REALTIME_ALIASES[realtime]
    profile = default_profile_for_gpu(gpu_name=gpu_name, env=env) if name is None else name
    if profile not in PROFILES:
        raise ValueError(f"Unsupported profile: {profile}")
    return profile


def is_square_only_mode(profile, *, gpu_name=None, env=None):
    """Return True when the active (profile, GPU) enforces square-only center-crop preprocessing.

    In ``auto`` mode (default):
      - ``h3only448`` always outputs square 448x448 (short-edge resize to 448 + center square crop, no SR);
      - RTX 4090 / 4090 D running ``recavsr720`` enforces square-only 352x352 -> 720x720 to stay
        within 24 GB VRAM and real-time latency.
    Users who need landscape/portrait (16:9 / 9:16) on RTX 4090 should select ``--profile sr528``.
    Override via ``JOI_SQUARE_ONLY=auto|1|0``.
    """
    source = os.environ if env is None else env
    raw = (source.get("JOI_SQUARE_ONLY") or "auto").strip().lower()
    if raw in ("", "auto"):
        return bool(profile == "h3only448" or (profile == "recavsr720" and is_rtx_4090(gpu_name)))
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"JOI_SQUARE_ONLY must be 'auto', '0', or '1', got {raw!r}")


def resolve_recavsr720_mode(gpu_name=None, env=None):
    """Resolve JOI_RECAVSR720_MODE (auto | full | balanced | 5090d) into a canonical preset key."""
    source = os.environ if env is None else env
    raw = (source.get("JOI_RECAVSR720_MODE") or "auto").strip().lower()
    if raw in ("", "auto"):
        return "5090d" if (is_rtx_5090_d(gpu_name) or is_rtx_4090(gpu_name)) else "full"
    if raw in ("fast", "5090d", "rtx5090d", "4090", "rtx4090"):
        return "5090d"
    if raw in ("bal", "balanced"):
        return "balanced"
    if raw == "full":
        return "full"
    raise ValueError(f"JOI_RECAVSR720_MODE must be 'auto', 'full', 'balanced', or '5090d', got {raw!r}")


def resolve_video_codec(profile=DEFAULT_PROFILE, *, gpu_name=None, env=None):
    """Resolve JOI_VIDEO_CODEC (auto | nvenc | x264) into 'nvenc' or 'x264'.

    In auto mode, RTX 5090 D and RTX 4090 running recavsr720 prefer h264_nvenc (with automatic
    fallback to libx264 if NVENC is unavailable) to keep CPU contention low; all other profiles/GPUs
    default to x264 for backwards compatibility.
    """
    source = os.environ if env is None else env
    raw = (source.get("JOI_VIDEO_CODEC") or "auto").strip().lower()
    if raw in ("", "auto"):
        return (
            "nvenc"
            if (profile == "recavsr720" and (is_rtx_5090_d(gpu_name) or is_rtx_4090(gpu_name)))
            else "x264"
        )
    if raw in ("nvenc", "h264_nvenc"):
        return "nvenc"
    if raw in ("x264", "libx264"):
        return "x264"
    raise ValueError(f"JOI_VIDEO_CODEC must be 'auto', 'nvenc', or 'x264', got {raw!r}")


def schedule(profile=DEFAULT_PROFILE, live=False, *, gpu_name=None, env=None):
    if profile == "recavsr720":
        mode = resolve_recavsr720_mode(gpu_name=gpu_name, env=env)
        config = RECAVSR720_MODES[mode].copy()
    else:
        config = PROFILES[profile].copy()
        if live:
            config.update(history=2, sink=1)
    config["skip_s0"] = SKIP_S0.copy() if config["reuse"] else []
    return config


def output_dimensions(profile, aspect, native_hw):
    """Return ((out_h, out_w), (render_h, render_w) | None) for the profile and aspect."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported profile: {profile}")
    if aspect not in ("landscape", "portrait", "square"):
        raise ValueError(f"Unsupported aspect: {aspect}")
    nh, nw = int(native_hw[0]), int(native_hw[1])
    sr_mode = PROFILES[profile].get("sr")
    if sr_mode == "recavsr_720p":
        if aspect == "landscape":
            return (720, 1280), None
        if aspect == "portrait":
            return (1280, 720), None
        return (720, 720), None
    if sr_mode == "quicksr_1.5x":
        if nh % 2 or nw % 2:
            raise ValueError(f"Profile {profile} requires even native dimensions, got {native_hw}")
        return (nh * 3 // 2, nw * 3 // 2), None
    return (nh, nw), None
