# Adapted from kopperx/ReCaVSR (Apache License 2.0).
# Modified by Tencent / JOI Avatar (Copyright (c) Tencent, Apache License 2.0)
# to add causal Wavelet-EMA temporal smoothing.
"""Streaming RGB color matching utilities for super-resolution output.

Implements standard separable a-trous B3-spline ([1, 2, 1] / 4) multi-scale
wavelet frequency transfer (replacing low-frequency color bands with the
low-resolution reference while preserving high-frequency detail), causal EMA
temporal smoothing of the low-frequency color residual to suppress inter-frame
flicker, and per-frame spatial mean/variance matching (AdaIN).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_WAVELET_RADII = (1, 2, 4, 8, 16)


def _adain(content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Align per-frame, per-channel spatial mean and standard deviation."""
    correction = int(content.shape[-2] * content.shape[-1] > 1)
    content_var, content_mean = torch.var_mean(
        content, dim=(-2, -1), correction=correction, keepdim=True
    )
    ref_var, ref_mean = torch.var_mean(
        reference, dim=(-2, -1), correction=correction, keepdim=True
    )
    gain = ((ref_var + 1e-5) / (content_var + 1e-5)).sqrt()
    return (content - content_mean) * gain + ref_mean


def _wavelet(content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """5-level a-trous B3-spline wavelet color transfer for [N, 3, H, W] in [0, 1]."""
    taps = content.new_tensor([1.0, 2.0, 1.0])
    kernel = (torch.outer(taps, taps) / 16.0).expand(3, 1, 3, 3).contiguous()
    low_content = content
    low_reference = reference
    high_detail = torch.zeros_like(content)
    for radius in _WAVELET_RADII:
        pad = (radius, radius, radius, radius)
        next_content = F.conv2d(
            F.pad(low_content, pad, mode="replicate"),
            kernel,
            dilation=radius,
            groups=3,
        )
        high_detail.add_(low_content - next_content)
        low_content = next_content
        low_reference = F.conv2d(
            F.pad(low_reference, pad, mode="replicate"),
            kernel,
            dilation=radius,
            groups=3,
        )
    return high_detail + low_reference


def apply_causal_wavelet_ema(
    content: torch.Tensor,
    wavelet_fixed: torch.Tensor,
    ema_state: torch.Tensor | None,
    *,
    alpha: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply causal EMA over ``wavelet_fixed - content`` for [N, 3, H, W] in [0, 1].

    Returns ``(corrected, next_ema_state)`` without mutating ``ema_state`` in place.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"wavelet EMA alpha must be in (0, 1], got {alpha}")
    delta = wavelet_fixed - content
    if delta.shape[0] == 0:
        return content, ema_state
    ema = ema_state.clone() if ema_state is not None else None
    out_frames: list[torch.Tensor] = []
    for idx in range(delta.shape[0]):
        frame_delta = delta[idx : idx + 1]
        if ema is None or ema.shape != frame_delta.shape or ema.device != frame_delta.device:
            ema = frame_delta.clone()
        else:
            ema.mul_(1.0 - alpha).add_(frame_delta, alpha=alpha)
        out_frames.append((content[idx : idx + 1] + ema).clamp_(0.0, 1.0))
    out = out_frames[0] if len(out_frames) == 1 else torch.cat(out_frames, dim=0)
    return out, ema


class WaveletEMAColorFix:
    """Stateful causal EMA wrapper around :func:`apply_causal_wavelet_ema`."""

    def __init__(self, alpha: float = 0.25) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"wavelet EMA alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self._ema_delta: torch.Tensor | None = None

    def reset(self) -> None:
        self._ema_delta = None

    def apply(self, content: torch.Tensor, wavelet_fixed: torch.Tensor) -> torch.Tensor:
        """Apply causal EMA over ``wavelet_fixed - content`` for [N, 3, H, W] in [0, 1]."""
        out, self._ema_delta = apply_causal_wavelet_ema(
            content, wavelet_fixed, self._ema_delta, alpha=self.alpha
        )
        return out


def adain_color_fix(decoded: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Per-frame spatial AdaIN color matching for [B, 3, T, H, W] tensors in [-1, 1]."""
    if decoded.ndim != 5 or decoded.shape[1] != 3 or decoded.shape != reference.shape:
        raise ValueError("Color correction expects matching [B,3,T,H,W] tensors.")
    if decoded.device != reference.device:
        raise ValueError("Decoded frames and color reference must share a device.")
    batch, channels, frames, height, width = decoded.shape
    content = decoded.permute(0, 2, 1, 3, 4).reshape(-1, channels, height, width)
    source = reference.permute(0, 2, 1, 3, 4).reshape(-1, channels, height, width)
    with torch.autocast(device_type=decoded.device.type, enabled=False):
        content = (content.float() + 1.0) * 0.5
        source = (source.float() + 1.0) * 0.5
        corrected = _adain(content, source) * 2.0 - 1.0
    return corrected.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


@torch.inference_mode()
def wavelet_color_fix(decoded: torch.Tensor, input_rgb: np.ndarray) -> np.ndarray:
    """Apply 5-level a-trous wavelet color transfer, returning RGB uint8 [T, H, W, 3]."""
    if decoded.ndim != 5 or decoded.shape[:2] != (1, 3):
        raise ValueError("Wavelet correction expects decoded [1,3,T,H,W] frames.")
    if (
        not isinstance(input_rgb, np.ndarray)
        or input_rgb.dtype != np.uint8
        or input_rgb.ndim != 4
        or input_rgb.shape[0] != decoded.shape[2]
        or input_rgb.shape[-1] != 3
    ):
        raise ValueError("Wavelet reference must be matching uint8 LQ [T,h,w,3] frames.")
    with torch.autocast(device_type=decoded.device.type, enabled=False):
        content = decoded[0].permute(1, 0, 2, 3).float().add(1.0).mul(0.5).clamp_(0.0, 1.0)
        reference = (
            torch.from_numpy(np.ascontiguousarray(input_rgb))
            .permute(0, 3, 1, 2)
            .to(device=decoded.device, dtype=torch.float32)
            .div_(255.0)
        )
        reference = F.interpolate(
            reference, size=content.shape[-2:], mode="bicubic", align_corners=False
        ).clamp_(0.0, 1.0)
        fixed = _wavelet(content, reference).clamp_(0.0, 1.0)
        return fixed.mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
