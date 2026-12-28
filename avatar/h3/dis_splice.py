"""Fast CPU bidirectional OpenCV DIS optical-flow transition for live video splice."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import logging
import os
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch

log = logging.getLogger("kdit")

DEFAULT_SPLICE_INTERP_FRAMES = int(os.getenv("JOI_SPLICE_INTERP_FRAMES", "5"))
DEFAULT_DIS_TIMEOUT_S = float(os.getenv("JOI_DIS_TIMEOUT_S", "0.18"))
_DIS_SCALE = float(os.getenv("JOI_DIS_SCALE", "0.5"))
_DIS_PRESET_NAME = os.getenv("JOI_DIS_PRESET", "FAST").upper()
_DIS_PRESETS = {
    "ULTRAFAST": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
    "FAST": cv2.DISOPTICAL_FLOW_PRESET_FAST,
    "MEDIUM": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
}

_DISPATCH_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dis-dispatch")
_WORK_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="dis-work")
_GRID_LOCK = Lock()
_GRIDS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    key = (h, w)
    with _GRID_LOCK:
        cached = _GRIDS.get(key)
        if cached is not None:
            return cached
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        if len(_GRIDS) >= 16:
            _GRIDS.clear()
        _GRIDS[key] = (gx, gy)
        return gx, gy


def _to_rgb_u8(frame) -> np.ndarray:
    if isinstance(frame, torch.Tensor):
        arr = frame.detach().cpu().numpy()
    else:
        arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def linear_crossfade_bridge(anchor, targets, count: int) -> torch.Tensor:
    """Instant (~1 ms) fallback bridge when DIS is disabled or exceeds its time budget."""
    src = _to_rgb_u8(anchor)
    dst_all = _to_rgb_u8(targets)
    n = min(max(0, int(count)), len(dst_all))
    if n == 0:
        return torch.from_numpy(dst_all.copy())
    out = dst_all.copy()
    if src.shape != dst_all.shape[1:]:
        src = cv2.resize(src, (dst_all.shape[2], dst_all.shape[1]), interpolation=cv2.INTER_LINEAR)
    for k in range(n):
        t = _smoothstep((k + 1) / (n + 1))
        out[k] = cv2.addWeighted(src, 1.0 - t, dst_all[k], t, 0.0)
    return torch.from_numpy(out)


def _dis_bridge_impl(
    anchor_u8: np.ndarray,
    targets_u8: np.ndarray,
    n: int,
    *,
    scale: float,
    preset: int,
) -> np.ndarray:
    h, w = targets_u8.shape[1:3]
    src = anchor_u8
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)

    # Estimate bidirectional flow between anchor A and the first target frame B[0]
    # (which is closest in pose to A), then progressively warp A forward and B[k]
    # backward with smoothstep weights and forward-backward occlusion gating.
    ref_b = targets_u8[0]
    if 0.0 < scale < 1.0:
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        sa = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(ref_b, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sa, sb = src, ref_b

    ga = cv2.cvtColor(sa, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(sb, cv2.COLOR_RGB2GRAY)

    dis_ab = cv2.DISOpticalFlow_create(preset)
    dis_ba = cv2.DISOpticalFlow_create(preset)
    fut_ab = _WORK_POOL.submit(dis_ab.calc, ga, gb, None)
    fut_ba = _WORK_POOL.submit(dis_ba.calc, gb, ga, None)
    f_ab = fut_ab.result()
    f_ba = fut_ba.result()

    # Forward-backward consistency mask in flow space suppresses ghosting on
    # newly occluded/disoccluded regions (e.g. eye blink, head turn).
    sh, sw = ga.shape[:2]
    sgx, sgy = _grid(sh, sw)
    fb_x = cv2.remap(f_ba[..., 0], sgx + f_ab[..., 0], sgy + f_ab[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    fb_y = cv2.remap(f_ba[..., 1], sgx + f_ab[..., 0], sgy + f_ab[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    err2 = (f_ab[..., 0] + fb_x) ** 2 + (f_ab[..., 1] + fb_y) ** 2
    mag2 = f_ab[..., 0] ** 2 + f_ab[..., 1] ** 2 + fb_x ** 2 + fb_y ** 2
    # Smooth reliability in [0.15, 1.0]; unreliable pixels fall back cleanly to crossfade.
    conf_small = np.clip(1.0 / (1.0 + err2 / (0.04 * mag2 + 1.5)), 0.15, 1.0).astype(np.float32)

    if (sh, sw) != (h, w):
        f_ab = cv2.resize(f_ab, (w, h), interpolation=cv2.INTER_LINEAR)
        f_ba = cv2.resize(f_ba, (w, h), interpolation=cv2.INTER_LINEAR)
        f_ab[..., 0] *= w / sw
        f_ab[..., 1] *= h / sh
        f_ba[..., 0] *= w / sw
        f_ba[..., 1] *= h / sh
        conf = cv2.resize(conf_small, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    else:
        conf = conf_small[..., None]

    gx, gy = _grid(h, w)
    out = targets_u8.copy()

    def blend_one(k: int) -> tuple[int, np.ndarray]:
        t = _smoothstep((k + 1) / (n + 1))
        # Backward-warp A along flow(B->A) scaled by t, and B[k] along flow(A->B)
        # scaled by (1-t). Gate displacement by confidence so occluded pixels fade cleanly.
        wa = cv2.remap(
            src,
            gx + (t * conf[..., 0]) * f_ba[..., 0],
            gy + (t * conf[..., 0]) * f_ba[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        wb = cv2.remap(
            targets_u8[k],
            gx + ((1.0 - t) * conf[..., 0]) * f_ab[..., 0],
            gy + ((1.0 - t) * conf[..., 0]) * f_ab[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        blended = cv2.addWeighted(wa, 1.0 - t, wb, t, 0.0)
        return k, blended

    for k, img in _WORK_POOL.map(blend_one, range(n)):
        out[k] = img
    return out


def dis_splice_bridge(
    anchor,
    targets,
    count: int = DEFAULT_SPLICE_INTERP_FRAMES,
    *,
    timeout_s: float = DEFAULT_DIS_TIMEOUT_S,
    scale: float = _DIS_SCALE,
    preset: str = _DIS_PRESET_NAME,
) -> tuple[torch.Tensor | None, float, bool]:
    """Bridge anchor RGB frame into targets[:count] using CPU DIS optical flow.

    Returns ``(result_tensor, elapsed_ms, ok)``. If CPU DIS fails or exceeds
    ``timeout_s``, returns ``(None, elapsed_ms, False)`` so the caller can fall
    back to sequential playback without stalling the stream.
    """
    t0 = perf_counter()
    dst_all = _to_rgb_u8(targets)
    n = min(max(0, int(count)), len(dst_all))
    if n == 0 or anchor is None:
        return torch.from_numpy(dst_all.copy()), (perf_counter() - t0) * 1000.0, True
    src = _to_rgb_u8(anchor)
    preset_id = _DIS_PRESETS.get(preset.upper(), cv2.DISOPTICAL_FLOW_PRESET_FAST)
    # Run inside a dedicated worker future so we can enforce a hard wall-clock
    # timeout if CPU load spikes unexpectedly.
    fut = _DISPATCH_POOL.submit(_dis_bridge_impl, src, dst_all, n, scale=scale, preset=preset_id)
    try:
        blended = fut.result(timeout=max(0.005, float(timeout_s)))
    except FutureTimeout:
        elapsed_ms = (perf_counter() - t0) * 1000.0
        log.warning("CPU DIS splice interpolation timed out after %.1f ms (budget=%.1f ms)",
                    elapsed_ms, timeout_s * 1000.0)
        return None, elapsed_ms, False
    except Exception:
        elapsed_ms = (perf_counter() - t0) * 1000.0
        log.exception("CPU DIS splice interpolation failed after %.1f ms", elapsed_ms)
        return None, elapsed_ms, False
    return torch.from_numpy(blended), (perf_counter() - t0) * 1000.0, True
