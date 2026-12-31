# Copyright (c) Tencent. Licensed under the Apache License, Version 2.0.
"""Streaming ReCaVSR-5B EMA-150 720p upscaler for RTX 5090 real-time pairing.

Designed for single-GPU RTX 5090 (32 GB, SM120) real-time pairing with Full-44L H3 (352p + TAEH3):
  - Default quantization: W8A8 INT8-ConvRot-256 via ``comfy_kitchen`` wrapped in a
    ``torch.library.custom_op`` (~50 dB fidelity vs BF16, zero NVFP4 quantization jitter in
    ReCaVSR, compatible with ``fullgraph=True`` + ``torch.compile(mode="reduce-overhead")``
    CUDA Graphs). Explicit ``nvfp4`` and ``bf16`` modes remain selectable via ``JOI_RECAVSR_QUANT``.
  - Default color fix: 0 ms causal Wavelet-EMA (alpha=0.25) over 5-level a-trous B3-spline
    wavelet low-frequency deltas, suppressing framewise 352p flicker re-injection and chunk
    boundary color seams while preserving full high-frequency detail.
  - Uses compiled BF16 FlashDecoder-S and emits GPU uint8 NHWC ``[N, H, W, 3]`` directly.
  - Aspect-matched spatial attention window: ``(22, 40)`` landscape/square, ``(40, 22)`` portrait.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .recavsr.color_fix import WaveletEMAColorFix, _wavelet, adain_color_fix

_NVFP4_SCALE_DIV = 1.0 / (448.0 * 6.0)
_NVFP4_OP = None
_INT8_CONVROT_OP = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _get_nvfp4_custom_op():
    global _NVFP4_OP
    if _NVFP4_OP is not None:
        return _NVFP4_OP

    from comfy_kitchen.backends import cuda as ck_cuda

    @torch.library.custom_op("recavsr_nvfp4::linear", mutates_args=())
    def nvfp4_linear_op(
        x: torch.Tensor,
        w_qdata: torch.Tensor,
        w_block_scale: torch.Tensor,
        w_tensor_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_f = orig_shape[-1]
        out_f = w_qdata.shape[0]
        x2 = x.to(torch.bfloat16).reshape(-1, in_f).contiguous()
        m = x2.shape[0]
        x_ts = (x2.abs().amax().float() * _NVFP4_SCALE_DIV).clamp_(min=1e-12)
        x_q, x_bs = ck_cuda.quantize_nvfp4(x2, x_ts, pad_16x=(m % 16 != 0))
        out = ck_cuda.scaled_mm_nvfp4(
            x_q,
            w_qdata,
            tensor_scale_a=x_ts,
            tensor_scale_b=w_tensor_scale,
            block_scale_a=x_bs,
            block_scale_b=w_block_scale,
            bias=bias,
            out_dtype=torch.bfloat16,
        )
        if out.shape[0] != m:
            out = out[:m]
        return out.reshape(*orig_shape[:-1], out_f)

    @nvfp4_linear_op.register_fake
    def _nvfp4_linear_fake(x, w_qdata, w_block_scale, w_tensor_scale, bias):
        out_f = w_qdata.shape[0]
        return x.new_empty((*x.shape[:-1], out_f), dtype=torch.bfloat16)

    _NVFP4_OP = nvfp4_linear_op
    return _NVFP4_OP


def _get_int8_convrot_custom_op():
    global _INT8_CONVROT_OP
    if _INT8_CONVROT_OP is not None:
        return _INT8_CONVROT_OP

    from comfy_kitchen.backends import cuda as ck_cuda

    @torch.library.custom_op("recavsr_int8::linear_convrot", mutates_args=())
    def int8_convrot_linear_op(
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.to(torch.bfloat16).reshape(-1, orig_shape[-1]).contiguous()
        out = ck_cuda.int8_linear(
            x2,
            w_q,
            w_s,
            bias=bias,
            out_dtype=torch.bfloat16,
            convrot=True,
            convrot_groupsize=256,
        )
        return out.reshape(*orig_shape[:-1], w_q.shape[0])

    @int8_convrot_linear_op.register_fake
    def _int8_convrot_linear_fake(x, w_q, w_s, bias):
        return x.new_empty((*x.shape[:-1], w_q.shape[0]), dtype=torch.bfloat16)

    _INT8_CONVROT_OP = int8_convrot_linear_op
    return _INT8_CONVROT_OP


class CompilableINT8ConvRotLinear(nn.Module):
    """Drop-in nn.Linear replacement using W8A8 INT8-ConvRot-256 via torch custom_op."""

    def __init__(self, orig: nn.Linear, *, device: str | torch.device | None = None):
        super().__init__()
        from comfy_kitchen.backends import cuda as ck_cuda

        if not hasattr(ck_cuda, "int8_linear") or not hasattr(ck_cuda, "quantize_int8_convrot_weight"):
            raise RuntimeError(
                "comfy-kitchen W8A8 INT8-ConvRot CUDA kernels are unavailable; "
                "reinstall comfy-kitchen==0.2.43 or set JOI_RECAVSR_QUANT=bf16."
            )
        self._op = _get_int8_convrot_custom_op()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        target_dev = torch.device(device) if device is not None else orig.weight.device
        w = orig.weight.detach().to(device=target_dev, dtype=torch.bfloat16).contiguous()
        wq, ws = ck_cuda.quantize_int8_convrot_weight(w, 256)
        del w
        self.register_buffer("w_q", wq.contiguous())
        self.register_buffer("w_s", ws.float().reshape(-1, 1).contiguous())
        if orig.bias is not None:
            self.register_buffer(
                "bias", orig.bias.detach().to(device=target_dev, dtype=torch.bfloat16).contiguous()
            )
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._op(x, self.w_q, self.w_s, self.bias)


class CompilableNVFP4Linear(nn.Module):
    """Drop-in nn.Linear replacement using Blackwell SM120 cuBLASLt NVFP4 via torch custom_op."""

    def __init__(self, orig: nn.Linear, *, device: str | torch.device | None = None):
        super().__init__()
        from comfy_kitchen.backends import cuda as ck_cuda

        self._op = _get_nvfp4_custom_op()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        target_dev = torch.device(device) if device is not None else orig.weight.device
        w = orig.weight.detach().to(device=target_dev, dtype=torch.bfloat16).contiguous()
        w_ts = (w.abs().amax().float() * _NVFP4_SCALE_DIV).clamp_(min=1e-12)
        w_q, w_bs = ck_cuda.quantize_nvfp4(w, w_ts, pad_16x=False)
        del w
        self.register_buffer("w_qdata", w_q.contiguous())
        self.register_buffer("w_block_scale", w_bs.contiguous())
        self.register_buffer("w_tensor_scale", w_ts.contiguous())
        if orig.bias is not None:
            self.register_buffer(
                "bias", orig.bias.detach().to(device=target_dev, dtype=torch.bfloat16).contiguous()
            )
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._op(x, self.w_qdata, self.w_block_scale, self.w_tensor_scale, self.bias)


def patch_wan_blocks_compilable_nvfp4(
    blocks: nn.ModuleList,
    *,
    fuse_qkv: bool = False,
    device: str | torch.device | None = None,
) -> int:
    """Convert Wan2.2-5B DiT linear layers to compilable Blackwell NVFP4."""
    if fuse_qkv:
        for blk in blocks:
            if hasattr(blk, "attn1") and hasattr(blk.attn1, "fuse_projections"):
                blk.attn1.fuse_projections()
    n = 0
    for blk in blocks:
        for name, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear) and mod.in_features % 256 == 0 and mod.out_features % 16 == 0:
                parent_name, _, attr = name.rpartition(".")
                parent = blk.get_submodule(parent_name) if parent_name else blk
                setattr(parent, attr, CompilableNVFP4Linear(mod, device=device))
                n += 1
    return n


def patch_wan_blocks_compilable_int8_convrot(
    blocks: nn.ModuleList,
    *,
    fuse_qkv: bool = False,
    device: str | torch.device | None = None,
) -> int:
    """Convert Wan2.2-5B DiT linear layers to compilable W8A8 INT8-ConvRot-256."""
    if fuse_qkv:
        for blk in blocks:
            if hasattr(blk, "attn1") and hasattr(blk.attn1, "fuse_projections"):
                blk.attn1.fuse_projections()
    n = 0
    for blk in blocks:
        for name, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear) and mod.in_features % 256 == 0 and mod.out_features % 16 == 0:
                parent_name, _, attr = name.rpartition(".")
                parent = blk.get_submodule(parent_name) if parent_name else blk
                setattr(parent, attr, CompilableINT8ConvRotLinear(mod, device=device))
                n += 1
    return n


class ReCaVSR720Upscaler:
    """Persistent single-GPU streaming ReCaVSR-5B EMA-150 720p upscaler."""

    is_streaming = True

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cuda:0",
        quant: str | None = None,
        fuse_qkv: bool | None = None,
        compile_blocks: bool | None = None,
        compile_mode: str | None = None,
        compile_decoder: bool | None = None,
        color_fix: str | None = None,
        wavelet_ema_alpha: float | None = None,
        seed: int | None = None,
    ):
        from .recavsr.runtime.constants import (
            BODY_RGB_FRAMES,
            PREFIX_RGB_FRAMES,
            SPATIAL_TOKEN_STRIDE,
        )
        from .recavsr.runtime.decoder import load_decoder
        from .recavsr.weights import load_model

        self._wavelet_raw = _wavelet
        self._adain_color_fix = adain_color_fix
        self._prefix_frames = int(PREFIX_RGB_FRAMES)
        self._body_frames = int(BODY_RGB_FRAMES)
        self._token_stride = int(SPATIAL_TOKEN_STRIDE)

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.device = torch.device(device)

        req_quant = (quant or os.getenv("JOI_RECAVSR_QUANT", "auto")).strip().lower()
        if req_quant == "auto":
            self.quant = "int8_convrot" if self.device.type == "cuda" else "bf16"
        elif req_quant in ("int8_convrot", "int8"):
            self.quant = "int8_convrot"
        elif req_quant in ("nvfp4", "bf16"):
            self.quant = req_quant
        else:
            raise ValueError(
                f"Unsupported JOI_RECAVSR_QUANT={req_quant!r}; expected auto, int8_convrot, nvfp4, or bf16."
            )

        self.fuse_qkv = _env_bool("JOI_RECAVSR_FUSE_QKV", False) if fuse_qkv is None else bool(fuse_qkv)
        self.compile_blocks = (
            _env_bool("JOI_RECAVSR_COMPILE_BLOCKS", True) if compile_blocks is None else bool(compile_blocks)
        )
        self.compile_mode = (
            (compile_mode or os.getenv("JOI_RECAVSR_COMPILE_MODE", "reduce-overhead")).strip()
        )
        self.compile_decoder = (
            _env_bool("JOI_RECAVSR_COMPILE_DECODER", True) if compile_decoder is None else bool(compile_decoder)
        )
        self.color_fix = (color_fix or os.getenv("JOI_RECAVSR_COLOR_FIX", "wavelet_ema")).strip().lower()
        if self.color_fix not in ("wavelet_ema", "wavelet", "adain", "none"):
            raise ValueError(
                f"Unsupported JOI_RECAVSR_COLOR_FIX={self.color_fix!r}; "
                "expected wavelet_ema, wavelet, adain, or none."
            )
        alpha_raw = (
            wavelet_ema_alpha
            if wavelet_ema_alpha is not None
            else float(os.getenv("JOI_RECAVSR_WAVELET_EMA_ALPHA", "0.25"))
        )
        self._wavelet_ema = WaveletEMAColorFix(alpha=alpha_raw)
        self.wavelet_ema_alpha = self._wavelet_ema.alpha
        self.seed = int(os.getenv("JOI_RECAVSR_SEED", "1")) if seed is None else int(seed)

        if not (self.model_dir / "transformer.safetensors").is_file():
            raise FileNotFoundError(
                f"Missing ReCaVSR weights at {self.model_dir / 'transformer.safetensors'}. "
                "Run `python run.py assets prepare --scope upload --profile recavsr720` "
                "or set JOI_RECAVSR_DIR to the downloaded weights/recavsr_720p directory."
            )
        if not (self.model_dir / "flashdecoder.safetensors").is_file():
            raise FileNotFoundError(
                f"Missing FlashDecoder weights at {self.model_dir / 'flashdecoder.safetensors'}. "
                "Run `python run.py assets prepare --scope upload --profile recavsr720`."
            )

        self.model = None
        self.vae = None
        self.prompt = None
        self.patched_linears = 0
        try:
            # Stream per-linear quantization from CPU -> CUDA when using INT8/NVFP4 to avoid
            # spiking ~9.6 GiB of BF16 weights on 24 GB GPUs (RTX 4090) alongside H3 W4A8.
            stream_quant_from_cpu = self.device.type == "cuda" and self.quant in ("int8_convrot", "nvfp4")
            load_dev = "cpu" if stream_quant_from_cpu else self.device
            self.model = load_model(self.model_dir, device=load_dev)
            if self.quant == "int8_convrot":
                self.patched_linears = patch_wan_blocks_compilable_int8_convrot(
                    self.model.blocks,
                    fuse_qkv=self.fuse_qkv,
                    device=self.device if stream_quant_from_cpu else None,
                )
            elif self.quant == "nvfp4":
                self.patched_linears = patch_wan_blocks_compilable_nvfp4(
                    self.model.blocks,
                    fuse_qkv=self.fuse_qkv,
                    device=self.device if stream_quant_from_cpu else None,
                )
            elif self.fuse_qkv:
                for blk in self.model.blocks:
                    if hasattr(blk, "attn1") and hasattr(blk.attn1, "fuse_projections"):
                        blk.attn1.fuse_projections()

            if stream_quant_from_cpu:
                # Move remaining non-linear modules (norms, embeddings, lq_proj, sr_proj, rope) to GPU
                # without touching quantized buffer dtypes (w_q int8 / w_s float32 / bias bf16).
                self.model.to(device=self.device)
                gc.collect()
                torch.cuda.empty_cache()

            self.vae = load_decoder(
                self.model_dir,
                device=self.device,
                channels_last=False,
                decoder="flashdecoder",
                checkpoint_path=self.model_dir / "flashdecoder.safetensors",
            )
            self.prompt = load_file(self.model_dir / "prompt.safetensors")["positive"]
            if self.device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            self.model = None
            self.vae = None
            self.prompt = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA out of memory while loading ReCaVSR-5B 720p upscaler. "
                "Close other GPU workloads to free VRAM (recommended >= 20 GiB free on RTX 4090 "
                "or >= 27 GiB on RTX 5090), or switch to `--profile sr528` (540p)."
            ) from exc

        self.deliver_hw: tuple[int, int] | None = None
        self.th = self.tw = self.ph = self.pw = 0
        self.window: tuple[int, int] = (22, 40)
        self.tsess = None
        self.dsess = None
        self._compiled_wavelet = None

        self.pending: torch.Tensor | None = None
        self.started = False
        self.seen = 0
        self.sent = 0
        ema_note = f"(alpha={self.wavelet_ema_alpha:g})" if self.color_fix == "wavelet_ema" else ""
        print(
            f"[ReCaVSR720] Loaded {self.model_dir.name} | quant={self.quant} "
            f"(patched={self.patched_linears}, fuse_qkv={self.fuse_qkv}) | "
            f"compile_blocks={self.compile_blocks}({self.compile_mode}) | "
            f"compile_dec={self.compile_decoder} | color_fix={self.color_fix}{ema_note}",
            flush=True,
        )

    def info(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": "ReCaVSR-5B EMA-150",
            "model_dir": str(self.model_dir),
            "quant": self.quant,
            "fuse_qkv": self.fuse_qkv,
            "compile_blocks": self.compile_blocks,
            "compile_mode": self.compile_mode,
            "compile_decoder": self.compile_decoder,
            "color_fix": self.color_fix,
            "deliver_hw": list(self.deliver_hw) if self.deliver_hw else None,
        }
        if self.color_fix == "wavelet_ema":
            payload["wavelet_ema_alpha"] = self.wavelet_ema_alpha
        return payload

    def prepare(self, deliver_hw: tuple[int, int]) -> None:
        """Select target (H, W) orientation, reusing compiled graphs when unchanged, and reset state."""
        from .recavsr.runtime.decoder import create_decoder_session
        from .recavsr.runtime.transformer import TransformerSession

        target = (int(deliver_hw[0]), int(deliver_hw[1]))
        if self.deliver_hw == target and self.tsess is not None and self.dsess is not None:
            self.reset()
            return

        if self.tsess is not None or self.dsess is not None:
            self.tsess = None
            self.dsess = None
            self._compiled_wavelet = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        self.deliver_hw = target
        self.th, self.tw = target
        self.ph = self.th + (-self.th) % self._token_stride
        self.pw = self.tw + (-self.tw) % self._token_stride
        self.window = (40, 22) if self.th > self.tw else (22, 40)

        try:
            self.tsess = TransformerSession(
                self.model,
                self.prompt,
                self.ph,
                self.pw,
                seed=self.seed,
                window=self.window,
                compile_blocks=self.compile_blocks,
                compile_mode=self.compile_mode,
                native_norms=True,
            )
            self.dsess = create_decoder_session(self.vae, compile_decoder=self.compile_decoder)
            if self.color_fix in ("wavelet", "wavelet_ema") and self.device.type == "cuda":
                try:
                    self._compiled_wavelet = torch.compile(self._wavelet_raw, fullgraph=True, dynamic=False)
                except Exception:
                    self._compiled_wavelet = self._wavelet_raw
            else:
                self._compiled_wavelet = self._wavelet_raw
            self.reset()
        except torch.cuda.OutOfMemoryError as exc:
            self.tsess = None
            self.dsess = None
            self._compiled_wavelet = None
            self.deliver_hw = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory while preparing ReCaVSR-5B for {target[1]}x{target[0]}. "
                "Free GPU memory or use `--profile sr528` (540p) for non-square / lower-VRAM runs."
            ) from exc
        except Exception:
            self.tsess = None
            self.dsess = None
            self._compiled_wavelet = None
            self.deliver_hw = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise

    def reset(self) -> None:
        """Reset per-video/per-lap rolling KV, LQ conv, FlashDecoder, wavelet EMA, and buffer state."""
        from .recavsr.runtime.cache import FixedKVCache

        if self.tsess is not None:
            self.tsess.latent_offset = 0
            self.tsess.previous_latents = None
            self.tsess.lq_state = self.model.lq_proj.create_streaming_state()
            self.tsess.generator = torch.Generator(device=self.device).manual_seed(self.seed)
            router = self.model._static_kv_router
            self.tsess.caches = [
                FixedKVCache(
                    a,
                    initial=router.anchor_initial_index,
                    stride=router.anchor_stride_latents,
                    anchors=router.anchor_capacity_latents,
                )
                for a in router.layer_actions
            ]
        if self.dsess is not None:
            self.dsess.state = self.vae.init_state()
        self.pending = None
        self.started = False
        self.seen = 0
        self.sent = 0
        self._wavelet_ema.reset()

    def _prep_block(self, chunk_u8: torch.Tensor, block: int) -> torch.Tensor:
        valid = int(chunk_u8.shape[0])
        x = chunk_u8.permute(0, 3, 1, 2).to(dtype=torch.float32)
        x = F.interpolate(x, size=(self.th, self.tw), mode="bilinear", align_corners=False)
        x = x.permute(1, 0, 2, 3).unsqueeze(0).div_(127.5).sub_(1.0)
        if valid < block:
            x = torch.cat((x, x[:, :, -1:].expand(-1, -1, block - valid, -1, -1)), dim=2)
        pad_h, pad_w = self.ph - self.th, self.pw - self.tw
        if pad_w:
            x = F.pad(x, (0, pad_w, 0, 0, 0, 0), mode="reflect" if pad_w < self.tw else "replicate")
        if pad_h:
            x = F.pad(x, (0, 0, 0, pad_h, 0, 0), mode="reflect" if pad_h < self.th else "replicate")
        return x

    def _wavelet_gpu(
        self, rgb_bcthw: torch.Tensor, ref_u8_thwc: torch.Tensor, *, use_ema: bool = False
    ) -> torch.Tensor:
        with torch.autocast(device_type=self.device.type, enabled=False):
            content = rgb_bcthw[0].permute(1, 0, 2, 3).float().add(1.0).mul(0.5).clamp_(0.0, 1.0)
            reference = ref_u8_thwc.permute(0, 3, 1, 2).float().div_(255.0)
            reference = F.interpolate(
                reference, size=content.shape[-2:], mode="bicubic", align_corners=False
            ).clamp_(0.0, 1.0)
            # Only use compiled wavelet for steady 4-frame FlashDecoder outputs;
            # tail/first 1-frame slices use raw wavelet to avoid recompilation.
            fn = (
                self._compiled_wavelet
                if (self._compiled_wavelet is not None and content.shape[0] == 4)
                else self._wavelet_raw
            )
            fixed = fn(content, reference).clamp_(0.0, 1.0)
            if use_ema:
                fixed = self._wavelet_ema.apply(content, fixed)
            return fixed.mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()

    def _run_block(self, chunk_u8: torch.Tensor, block: int) -> torch.Tensor:
        from .recavsr.runtime.flashdecoder import decode_block

        valid = int(chunk_u8.shape[0])
        lq = None
        latent = None
        try:
            lq = self._prep_block(chunk_u8, block)
            latent = self.tsess.step(lq)
            out_pieces: list[torch.Tensor] = []
            remaining = valid
            offset = 0
            for decoded in decode_block(self.dsess, latent, lq):
                take = min(remaining, int(decoded.shape[2]))
                if take > 0:
                    rgb = decoded[:, :, :take, : self.th, : self.tw]
                    if self.color_fix == "wavelet_ema":
                        piece = self._wavelet_gpu(rgb, chunk_u8[offset : offset + take], use_ema=True)
                    elif self.color_fix == "wavelet":
                        piece = self._wavelet_gpu(rgb, chunk_u8[offset : offset + take], use_ema=False)
                    elif self.color_fix == "adain":
                        ref_slice = lq[:, :, offset : offset + take, : self.th, : self.tw]
                        rgb = self._adain_color_fix(rgb, ref_slice)
                        piece = (
                            rgb[0].float().clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8)
                            .permute(1, 2, 3, 0).contiguous()
                        )
                    else:
                        piece = (
                            rgb[0].float().clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8)
                            .permute(1, 2, 3, 0).contiguous()
                        )
                    out_pieces.append(piece)
                    offset += take
                    remaining -= take
            if remaining != 0:
                raise RuntimeError(f"ReCaVSR FlashDecoder returned too few frames (remaining={remaining})")
            self.sent += valid
            return out_pieces[0] if len(out_pieces) == 1 else torch.cat(out_pieces, dim=0)
        except torch.cuda.OutOfMemoryError as exc:
            self.reset()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory during ReCaVSR-5B 720p upscaling ({self.tw}x{self.th}). "
                "Free background GPU VRAM or switch to `--profile sr528` (540p)."
            ) from exc
        finally:
            del lq, latent

    @torch.inference_mode()
    def push_gpu_u8(self, video_tchw: torch.Tensor | None, *, final: bool = False) -> torch.Tensor | None:
        """Consume GPU float [T, 3, H, W] in [0, 1] and emit GPU uint8 [N, th, tw, 3] (or None while buffering)."""
        if self.tsess is None:
            raise RuntimeError("Call ReCaVSR720Upscaler.prepare((out_h, out_w)) before push_gpu_u8()")
        if video_tchw is not None and len(video_tchw):
            data = (
                video_tchw.to(device=self.device, dtype=torch.float32)
                .permute(0, 2, 3, 1)
                .mul_(255.0)
                .round_()
                .clamp_(0.0, 255.0)
                .to(torch.uint8)
                .contiguous()
            )
            self.seen += int(data.shape[0])
            self.pending = data if self.pending is None else torch.cat((self.pending, data), dim=0)

        pieces: list[torch.Tensor] = []
        while self.pending is not None and len(self.pending) > 0:
            need = self._prefix_frames if not self.started else self._body_frames
            if len(self.pending) >= need:
                chunk = self.pending[:need]
                self.pending = self.pending[need:]
                self.started = True
                pieces.append(self._run_block(chunk, need))
            elif final:
                chunk = self.pending
                self.pending = None
                self.started = True
                pieces.append(self._run_block(chunk, need))
            else:
                break

        if final:
            if self.sent != self.seen:
                raise RuntimeError(f"ReCaVSR frame count mismatch: sent={self.sent}, seen={self.seen}")
            self.pending = None
        if not pieces:
            return None
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    @torch.inference_mode()
    def push(self, video_tchw: torch.Tensor | None, *, final: bool = False) -> torch.Tensor | None:
        """Float [N, 3, th, tw] [0, 1] convenience wrapper around push_gpu_u8."""
        u8 = self.push_gpu_u8(video_tchw, final=final)
        if u8 is None:
            return None
        return u8.permute(0, 3, 1, 2).to(torch.float32).div_(255.0).contiguous()
