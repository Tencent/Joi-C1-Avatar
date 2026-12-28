# Copyright (c) 2022, Qualcomm Innovation Center, Inc. All rights reserved.
# Adapted for Joi Avatar under the BSD 3-Clause License from Qualcomm AIMET Model Zoo:
#   https://github.com/quic/aimet-model-zoo/blob/develop/aimet_zoo_torch/quicksrnet/model/models.py
#   https://github.com/quic/aimet-model-zoo/blob/develop/LICENSE.md
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted under the BSD 3-Clause License; see THIRD_PARTY_NOTICES.md.
# Upstream checkpoint weights are NOT redistributed by Joi Avatar; they are fetched
# directly from Qualcomm's official GitHub Release and converted locally to safetensors.
"""Standalone QuickSRNet_Small 1.5x super-resolution module, safe converter and GPU upscaler."""

from __future__ import annotations

import collections
import io
from pathlib import Path
import pickle
import zipfile

from safetensors.torch import load_file, save_file
import torch
from torch import nn

QUICKSR_SCALE_NUM = 3
QUICKSR_SCALE_DEN = 2

EXPECTED_WEIGHT_SHAPES: dict[str, tuple[int, ...]] = {
    "cnn.0.bias": (32,),
    "cnn.0.weight": (32, 3, 3, 3),
    "cnn.2.bias": (32,),
    "cnn.2.weight": (32, 32, 3, 3),
    "cnn.4.bias": (32,),
    "cnn.4.weight": (32, 32, 3, 3),
    "conv_last.bias": (27,),
    "conv_last.weight": (27, 128, 1, 1),
}


class QuickSRNetSmall15x(nn.Module):
    """Exact Qualcomm AIMET QuickSRNetSmall architecture for scaling_factor=1.5."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.Hardtanh(min_val=0.0, max_val=1.0),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.Hardtanh(min_val=0.0, max_val=1.0),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.Hardtanh(min_val=0.0, max_val=1.0),
        )
        self.space_to_depth = nn.PixelUnshuffle(2)
        self.conv_last = nn.Conv2d(128, 27, kernel_size=1, padding=0)
        self.clip_output = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.depth_to_space = nn.PixelShuffle(3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"QuickSRNetSmall15x expects [N, 3, H, W], got {tuple(x.shape)}")
        if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
            raise ValueError(f"QuickSRNetSmall15x requires even H and W, got {tuple(x.shape[-2:])}")
        x = self.cnn(x)
        x = self.space_to_depth(x)
        x = self.conv_last(x)
        x = self.clip_output(x)
        return self.depth_to_space(x)


class _IgnoredOptimizer:
    """Inert placeholder so pickled Adam optimizer state in upstream .pth.tar never executes code."""

    def __setstate__(self, state) -> None:
        self._state = state


def _rebuild_tensor_v2(
    storage: torch.Tensor,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks,
    metadata=None,
) -> torch.Tensor:
    return storage.as_strided(size, stride, storage_offset).clone()


def _rebuild_parameter(data: torch.Tensor, requires_grad: bool, backward_hooks) -> torch.Tensor:
    return data


def _validate_state_dict(raw: dict) -> dict[str, torch.Tensor]:
    if not isinstance(raw, dict):
        raise ValueError("QuickSRNet state_dict must be a mapping")
    keys = set(raw.keys())
    expected = set(EXPECTED_WEIGHT_SHAPES.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(f"QuickSRNet state_dict key mismatch: missing={missing} extra={extra}")
    clean: dict[str, torch.Tensor] = {}
    for key in sorted(EXPECTED_WEIGHT_SHAPES):
        val = raw[key]
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"QuickSRNet tensor {key!r} is not a torch.Tensor")
        if tuple(val.shape) != EXPECTED_WEIGHT_SHAPES[key]:
            raise ValueError(
                f"QuickSRNet tensor {key!r} shape {tuple(val.shape)} != {EXPECTED_WEIGHT_SHAPES[key]}"
            )
        tensor = val.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"QuickSRNet tensor {key!r} contains non-finite values")
        clean[key] = tensor
    return clean


def extract_quicksrnet_state_dict(src_path: str | Path) -> dict[str, torch.Tensor]:
    """Safely extract the 8 float32 model tensors from Qualcomm's PyTorch zip .pth.tar checkpoint.

    Uses a strictly allowlisted pickle.Unpickler (never ``weights_only=False``) so the upstream
    checkpoint's pickled ``Adam`` optimizer state is ignored without executing arbitrary code.
    """
    src = Path(src_path)
    if not zipfile.is_zipfile(src):
        raise ValueError(f"Expected a PyTorch zip checkpoint (.pth.tar), got {src}")
    with zipfile.ZipFile(src, "r") as zf:
        pkl_candidates = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkl_candidates) != 1:
            raise ValueError(f"Expected a single data.pkl entry in {src}, found {pkl_candidates}")
        pkl_name = pkl_candidates[0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_pkl = zf.read(pkl_name)
        storages: dict[str, torch.Tensor] = {}

        class _RestrictedUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                if (module, name) == ("collections", "defaultdict"):
                    return collections.defaultdict
                if module in ("builtins", "__builtin__") and name == "dict":
                    return dict
                if (module, name) == ("torch", "FloatStorage"):
                    return torch.float32
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return _rebuild_tensor_v2
                if (module, name) == ("torch._utils", "_rebuild_parameter"):
                    return _rebuild_parameter
                if (module, name) == ("torch.optim.adam", "Adam"):
                    return _IgnoredOptimizer
                raise pickle.UnpicklingError(f"Disallowed global in QuickSRNet checkpoint: {module}.{name}")

            def persistent_load(self, saved_id):
                if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
                    raise pickle.UnpicklingError(f"Unsupported persistent_id in checkpoint: {saved_id!r}")
                _, dtype, key, _location, numel = saved_id[:5]
                if dtype != torch.float32:
                    raise pickle.UnpicklingError(f"Unsupported QuickSRNet storage dtype: {dtype!r}")
                key_str = str(key)
                if key_str not in storages:
                    raw_bytes = bytearray(zf.read(f"{prefix}data/{key_str}"))
                    storage_t = torch.frombuffer(raw_bytes, dtype=torch.float32)
                    if storage_t.numel() != int(numel):
                        raise ValueError(
                            f"QuickSRNet storage {key_str!r} length {storage_t.numel()} != {numel}"
                        )
                    storages[key_str] = storage_t
                return storages[key_str]

        obj = _RestrictedUnpickler(io.BytesIO(raw_pkl)).load()

    if isinstance(obj, dict) and "state_dict" in obj:
        sd = obj["state_dict"]
    elif isinstance(obj, dict):
        sd = obj
    else:
        raise ValueError(f"Unexpected QuickSRNet checkpoint payload type: {type(obj).__name__}")
    return _validate_state_dict(sd)


def convert_quicksrnet_checkpoint(src_path: str | Path, dst_path: str | Path) -> Path:
    """Convert Qualcomm's .pth.tar checkpoint into deterministic pure-tensor safetensors."""
    src = Path(src_path)
    dst = Path(dst_path)
    tensors = extract_quicksrnet_state_dict(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".partial")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    tmp.replace(dst)
    return dst


class QuickSRNetUpscaler:
    """Microbatched FP16/FP32 QuickSRNet_Small 1.5x upscaler reading strictly from safetensors."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype | None = None,
        microbatch: int = 4,
    ) -> None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing converted QuickSRNet safetensors at {path}. "
                "Run `python run.py assets prepare` to download and convert it."
            )
        state = _validate_state_dict(load_file(str(path), device="cpu"))
        self.device = torch.device(device)
        if dtype is None:
            self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        else:
            self.dtype = dtype
        self.microbatch = max(1, int(microbatch))
        self.model = QuickSRNetSmall15x().eval()
        self.model.load_state_dict(state, strict=True)
        self.model.to(device=self.device, dtype=self.dtype)
        if self.device.type == "cuda":
            self.model.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def __call__(self, video_nchw: torch.Tensor) -> torch.Tensor:
        """Upscale [N, 3, H, W] in [0, 1] -> [N, 3, H*3//2, W*3//2] in [0, 1]."""
        if video_nchw.ndim != 4 or video_nchw.shape[1] != 3:
            raise ValueError(f"Expected [N, 3, H, W] video tensor, got {tuple(video_nchw.shape)}")
        n, _, h, w = video_nchw.shape
        out_h = h * QUICKSR_SCALE_NUM // QUICKSR_SCALE_DEN
        out_w = w * QUICKSR_SCALE_NUM // QUICKSR_SCALE_DEN
        if n == 0:
            return torch.empty((0, 3, out_h, out_w), device=self.device, dtype=self.dtype)
        if n <= self.microbatch:
            inp = video_nchw.to(device=self.device, dtype=self.dtype)
            if self.device.type == "cuda":
                inp = inp.contiguous(memory_format=torch.channels_last)
            return self.model(inp).clamp_(0.0, 1.0)
        out = torch.empty((n, 3, out_h, out_w), device=self.device, dtype=self.dtype)
        for start in range(0, n, self.microbatch):
            stop = min(n, start + self.microbatch)
            inp = video_nchw[start:stop].to(device=self.device, dtype=self.dtype)
            if self.device.type == "cuda":
                inp = inp.contiguous(memory_format=torch.channels_last)
            out[start:stop] = self.model(inp).clamp_(0.0, 1.0)
        return out

    @torch.inference_mode()
    def probe(self) -> dict:
        """Run a fast end-to-end inference sanity check to confirm converted weights work."""
        sample = torch.empty((2, 3, 64, 64), device=self.device, dtype=self.dtype)
        sample[0].fill_(0.2)
        sample[1].fill_(0.8)
        out = self(sample)
        expected_shape = (2, 3, 96, 96)
        if tuple(out.shape) != expected_shape:
            raise RuntimeError(f"QuickSRNet probe output shape {tuple(out.shape)} != {expected_shape}")
        if not torch.isfinite(out).all().item():
            raise RuntimeError("QuickSRNet probe produced non-finite values")
        out_f = out.float()
        low_mean = float(out_f[0].mean().item())
        high_mean = float(out_f[1].mean().item())
        if abs(low_mean - 0.2) > 0.08 or abs(high_mean - 0.8) > 0.08:
            raise RuntimeError(
                f"QuickSRNet probe brightness mismatch (low={low_mean:.4f}, high={high_mean:.4f}); "
                "re-convert weights/quicksrnet_small_1.5x.safetensors"
            )
        return {
            "scale": 1.5,
            "in_shape": (2, 3, 64, 64),
            "out_shape": expected_shape,
            "low_mean": round(low_mean, 4),
            "high_mean": round(high_mean, 4),
        }
