# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Load Elite 44L QAT-STE archives into the same 4090 runtime."""

import os
import time

import torch
import torch.nn.functional as F
from avatar.h3.attention import default_backend_preference, set_backend
from avatar.h3.utils import empty_weights
from comfy_kitchen.backends import cuda as ck_cuda
from avatar.h3.fused_triton_ops import (
    fused_align_fwht256_bf16,
    fused_fwht256_syl_bf16,
    fused_gated_res_rmsnorm_adaln_align_bf16,
    fused_gated_res_rmsnorm_adaln_bf16,
    fused_gated_res_rmsnorm_adaln_fwht256_bf16,
    fused_rmsnorm_adaln_align_bf16,
    fused_rmsnorm_adaln_bf16,
    fused_rmsnorm_adaln_fwht256_bf16,
    fused_swiglu_align_bf16,
    fused_swiglu_bf16,
    fused_swiglu_fwht256_bf16,
    is_d256_fwht_basis,
)
from avatar.h3.h3_quant_runtime import DiscreteAdaLNModulation, DiscreteAdaLNOut
from avatar.h3.model import MiniMaxH3DiT
from h3_runtime_opt import load_h3_runtime_opt
from torch import nn

RUN44 = "w4a8_elite_44l_stage0d_s250_qat_ste_v2_lipsync"
FORMAT44 = "elite44l_qat_ste_sylvester_w4a8_v1"
_NVFP4_SCALE_DIV = 1.0 / (448.0 * 6.0)


def input_alignment(device):
    # Match the training Sylvester basis after the CUDA kernel applies its own rotation.
    native = ck_cuda.rotate_int8_convrot_weight(torch.eye(256, device=device, dtype=torch.bfloat16), 256)
    h = torch.ones((1, 1), device=device)
    while h.shape[0] < 256:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return ((h / 16) @ native.float().T).bfloat16()


def align_input(x, basis, mode: str = "matmul"):
    if basis is None or mode == "prealigned":
        return x
    if mode == "fwht256" and x.is_cuda:
        return fused_align_fwht256_bf16(x)
    return (x.reshape(-1, 256) @ basis).reshape_as(x)


class PackedLinear(nn.Module):
    def __init__(
        self,
        tensors,
        codebook,
        device,
        input_basis=None,
        *,
        align_mode: str = "matmul",
        inplace_scale: bool = False,
    ):
        super().__init__()
        self.register_buffer("input_basis", input_basis)
        self.align_mode = align_mode
        self.inplace_scale = bool(inplace_scale)
        self.in_features = tensors.get("in_features")
        for name, value in tensors.items():
            if name != "in_features":
                self.register_buffer(name, value.to(device))
        if "bias" not in tensors:
            self.register_buffer("bias", None)
        self.register_buffer("codebook", codebook)
        self.register_buffer("empty_scale", self.scale.new_empty(0, dtype=torch.float8_e4m3fn))

    @classmethod
    def fuse_qkv(cls, q, k, v):
        parts = (q, k, v)
        # The packed CUDA format stores independent 16-output-channel slabs.
        tensors = {
            name: torch.cat([getattr(proj, name) for proj in parts], dim=0)
            for name in ("packed", "scale", "channel_scale")
        }
        tensors["in_features"] = q.in_features
        if q.bias is not None:
            tensors["bias"] = torch.cat([proj.bias for proj in parts])
        return cls(
            tensors,
            q.codebook,
            q.packed.device,
            q.input_basis,
            align_mode=q.align_mode,
            inplace_scale=q.inplace_scale,
        )

    @classmethod
    def fuse_qkv_tensors(cls, q, k, v, codebook, device, input_basis=None, *, align_mode: str = "matmul", inplace_scale: bool = False):
        parts = (q, k, v)
        tensors = {
            name: torch.cat([part[name] for part in parts], dim=0)
            for name in ("packed", "scale", "channel_scale")
        }
        tensors["in_features"] = q.get("in_features")
        if q.get("bias") is not None:
            tensors["bias"] = torch.cat([part["bias"] for part in parts], dim=0)
        return cls(tensors, codebook, device, input_basis, align_mode=align_mode, inplace_scale=inplace_scale)

    def forward(self, x):
        x = x.to(torch.bfloat16)
        main = ck_cuda.w4a8_packed_linear(
            align_input(x, self.input_basis, self.align_mode),
            self.packed,
            self.empty_scale,
            self.scale,
            codebook=self.codebook,
            bias=self.bias,
            group_size=16,
            convrot_groupsize=256,
            out_dtype=x.dtype,
        )
        if self.inplace_scale:
            return main.mul_(self.channel_scale)
        return main * self.channel_scale


class INT8RefinerLinear(nn.Module):
    def __init__(self, tensors, device, input_basis=None, *, align_mode: str = "matmul"):
        super().__init__()
        self.register_buffer("input_basis", input_basis)
        self.align_mode = align_mode
        self.register_buffer("weight", tensors["weight"].to(device))
        self.register_buffer("scale", tensors["scale"].to(device))
        bias = tensors.get("bias")
        self.register_buffer("bias", bias.to(device) if bias is not None else None)

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        quant, scale = ck_cuda.quantize_int8_convrot_staged(align_input(rows, self.input_basis, self.align_mode), 256)
        # cuBLAS INT8 requires the token dimension to be aligned.
        count = rows.shape[0]
        pad = max(32, (count + 7) // 8 * 8) - count
        accum = torch._int_mm(F.pad(quant, (0, 0, 0, pad)), self.weight.t())[:count]
        out = accum.float() * scale.reshape(-1, 1) * self.scale
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype).reshape(*x.shape[:-1], self.weight.shape[0])


def nvfp4_runtime_available(device: torch.device) -> tuple[bool, str | None]:
    """Return (available, reason) for Blackwell native NVFP4 execution via comfy_kitchen."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, "CUDA device required for NVFP4"
    cap = torch.cuda.get_device_capability(device)
    if cap < (10, 0):
        return False, f"NVFP4 requires Blackwell SM >= 10.0 (detected SM{cap[0]}{cap[1]})"
    if not getattr(ck_cuda, "_EXT_AVAILABLE", False):
        return False, "comfy_kitchen CUDA extension is unavailable"
    if not getattr(ck_cuda, "_CUBLASLT_AVAILABLE", False):
        return False, "comfy_kitchen cuBLASLt NVFP4 backend is unavailable"
    if not (hasattr(ck_cuda, "quantize_nvfp4") and hasattr(ck_cuda, "scaled_mm_nvfp4")):
        return False, "comfy_kitchen is missing quantize_nvfp4 / scaled_mm_nvfp4"
    try:
        from comfy_kitchen.tensor.w4a8_packed import unpack_w4a8_mma_weight  # noqa: F401
    except Exception as exc:
        return False, f"comfy_kitchen unpack_w4a8_mma_weight unavailable: {exc}"
    return True, None


@torch.no_grad()
def _unpack_w4a8_sylvester_weight(
    tensors: dict,
    codebook: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unpack a W4A8 ConvRot layer directly into its Sylvester Hadamard-256 BF16 weight.

    Unpacks in bounded output-channel slabs so transient VRAM stays small on <= 16 GB GPUs.
    """
    from comfy_kitchen.tensor.w4a8_packed import unpack_w4a8_mma_weight

    packed = tensors["packed"].to(device)
    scale = tensors["scale"].to(device)
    ch_scale = tensors["channel_scale"].to(device)
    in_f = int(tensors["in_features"])
    out_f = int(scale.shape[0])
    qdata, s_rel = unpack_w4a8_mma_weight(packed, out_f, in_f)
    del packed

    row_scale = scale.float() * ch_scale.float()
    out_weight = torch.empty((out_f, in_f), device=device, dtype=torch.bfloat16)
    u_all = qdata.view(torch.uint8)
    slab = 7168
    for start in range(0, out_f, slab):
        end = min(start + slab, out_f)
        rows = end - start
        u = u_all[start:end]
        codes = torch.stack((u & 0x0F, (u >> 4) & 0x0F), dim=-1).to(torch.int32).reshape(rows, in_f)
        vals = codebook[codes].reshape(rows, in_f // 16, 16)
        del codes
        vals.mul_(s_rel[start:end].float().unsqueeze(-1))
        vals = vals.reshape(rows, in_f)
        vals.mul_(row_scale[start:end].unsqueeze(-1))
        out_weight[start:end].copy_(vals.to(torch.bfloat16))
        del vals
    del qdata, s_rel, scale, ch_scale, row_scale

    bias = tensors.get("bias")
    if bias is not None:
        ch_f = tensors["channel_scale"].to(device=device, dtype=torch.float32)
        bias = (bias.to(device=device, dtype=torch.float32) * ch_f).to(torch.bfloat16).contiguous()
    return out_weight, bias


class NVFP4Linear(nn.Module):
    """Blackwell native NVFP4 linear operating in the Sylvester Hadamard-256 basis."""

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        rotate_input: bool = False,
    ):
        super().__init__()
        out_f, in_f = weight_bf16.shape
        self.out_features = out_f
        self.in_features = in_f
        self.rotate_input = bool(rotate_input)
        w_ts = (weight_bf16.abs().amax().float() * _NVFP4_SCALE_DIV).clamp(min=1e-12)
        w_q, w_bs = ck_cuda.quantize_nvfp4(weight_bf16, w_ts)
        self.register_buffer("w_qdata", w_q.contiguous())
        self.register_buffer("w_block_scale", w_bs.contiguous())
        self.register_buffer("w_tensor_scale", w_ts.contiguous())
        self.register_buffer("bias", bias)

    @classmethod
    def from_w4a8_tensors(cls, tensors, codebook, device, *, rotate_input: bool = False):
        weight, bias = _unpack_w4a8_sylvester_weight(tensors, codebook, device)
        mod = cls(weight, bias=bias, rotate_input=rotate_input)
        del weight
        return mod

    @classmethod
    def fuse_qkv_w4a8_tensors(cls, q, k, v, codebook, device, *, rotate_input: bool = False):
        wq, bq = _unpack_w4a8_sylvester_weight(q, codebook, device)
        wk, bk = _unpack_w4a8_sylvester_weight(k, codebook, device)
        wv, bv = _unpack_w4a8_sylvester_weight(v, codebook, device)
        w_qkv = torch.cat((wq, wk, wv), dim=0)
        del wq, wk, wv
        bias = None if bq is None else torch.cat((bq, bk, bv), dim=0)
        del bq, bk, bv
        mod = cls(w_qkv, bias=bias, rotate_input=rotate_input)
        del w_qkv
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        if self.rotate_input:
            x = fused_fwht256_syl_bf16(x)
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.shape[0]
        x_ts = (x_2d.abs().amax().float() * _NVFP4_SCALE_DIV).clamp_(min=1e-12)
        x_q, x_bs = ck_cuda.quantize_nvfp4(x_2d, x_ts, pad_16x=(m % 16 != 0))
        out = ck_cuda.scaled_mm_nvfp4(
            x_q,
            self.w_qdata,
            tensor_scale_a=x_ts,
            tensor_scale_b=self.w_tensor_scale,
            block_scale_a=x_bs,
            block_scale_b=self.w_block_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        if out.shape[0] != m:
            out = out[:m]
        return out.reshape(*x.shape[:-1], self.out_features)


def replace_module(root, name, module):
    parent, _, child = name.rpartition(".")
    root.get_submodule(parent)._modules[child] = module


class _PackedElite:
    def __init__(self, path, device="cuda:0", *, fuse=True, opt=None):
        self.device = torch.device(device)
        if not ck_cuda._EXT_AVAILABLE:
            raise RuntimeError("The CUDA W4A8 extension is required")
        archive = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if (archive["format"], archive["source"]["run"], archive["source"]["ema"]) != (
            self.format_id,
            self.run,
            "power",
        ):
            raise ValueError(f"Expected a {self.layers}-layer EMA archive for {self.run}")
        self.kept = archive["kept_blocks"]
        if (
            len(self.kept),
            archive["architecture"]["num_layers"],
            len(archive["packed"]),
            len(archive["int8"]),
        ) != (self.layers, self.layers, self.layers * 6, 12):
            raise ValueError("Missing packed projections")
        self.skip = list(archive.get("skip_s0", []))
        self.final_step_size_scale = archive.get("final_step_size_scale", 1.0)
        if self.layers == 44:
            ar = archive["autoregressive"]
            recipe = (
                archive["source"]["iteration"],
                self.skip,
                self.final_step_size_scale,
                ar["kv_cache_max_chunks"],
                ar["kv_cache_sink_chunks"],
                ar["prompt_history_chunks"],
                ar["prefix_policy"],
                ar["prefix_anchor_chunks"],
                ar["audio_lookahead_chunks"],
                archive["steps"],
                archive["video_shift"],
                archive["audio_shift"],
            )
            expected = [i for i in range(50) if i not in (6, 9, 14, 15, 18, 24)]
            if recipe != (300, [], 0.85, 7, 2, 5, "A", 7, 2, 3, 4, 3) or self.kept != expected:
                raise ValueError("Expected the 44L v2 lipsync s300 sampling schedule and layer map")
        if any("svd_a" in p or "svd_b" in p for p in archive["packed"].values()):
            raise ValueError("QAT-STE archives must not contain SVD residuals")
        basis = input_alignment(self.device) if self.layers == 44 else None
        self.source = archive["source"]
        self.steps = archive["steps"]
        self.video_shift = archive["video_shift"]
        self.audio_shift = archive["audio_shift"]
        self.config = {
            "training": archive["training"],
            "dmd": {"final_step_size_scale": self.final_step_size_scale},
            "autoregressive": archive["autoregressive"],
        }
        with empty_weights(include_buffers=False):
            dit = MiniMaxH3DiT(**archive["architecture"])
        dit.time_embedder = nn.Identity()
        dit.norm_out = nn.Identity()
        for block in dit.transformer_blocks:
            block.adaln_proj = nn.Identity()
        for name in (*archive["packed"], *archive["int8"]):
            replace_module(dit, name, nn.Identity())
        dit.load_state_dict(archive["dense"], strict=True, assign=True)

        tables = archive["adaln"]
        keys = tables["keys"]
        for block, table in zip(dit.transformer_blocks, tables["blocks"], strict=True):
            block.adaln_proj = DiscreteAdaLNModulation(
                {k: tuple(table[i].unbind(0)) for i, k in enumerate(keys)}
            )
        output = tables["out"]
        norm = nn.RMSNorm(dit.hidden_size, eps=output["eps"], dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(output["norm"])
        dit.norm_out = DiscreteAdaLNOut(
            norm,
            {k: (output["shift"][i], output["scale"][i]) for i, k in enumerate(keys)},
        )
        dit._discrete_adaln = True
        dit.to(self.device)

        codebook = archive["codebook"].to(self.device)
        opt = load_h3_runtime_opt() if opt is None else opt
        use_nvfp4 = bool(opt.h3_nvfp4 and self.layers == 44 and fuse)
        if use_nvfp4:
            ok, reason = nvfp4_runtime_available(self.device)
            if not ok:
                forced = (os.getenv("JOI_H3_352_50SERIES_NVFP4") or "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                if forced:
                    raise RuntimeError(f"NVFP4 requested but unavailable: {reason}")
                print(f"[NVFP4] Unavailable ({reason}); falling back to W4A8 ConvRot", flush=True)
                use_nvfp4 = False

        fast_align = bool((not use_nvfp4) and opt.h3_fast_align and basis is not None and is_d256_fwht_basis(basis))
        inplace_scale = bool(opt.h3_50series_p0)
        cpu_fuse_qkv = bool(fuse and opt.h3_50series_p0)
        base_align_mode = "fwht256" if fast_align else "matmul"
        packed_map = archive["packed"]
        t_quant = time.perf_counter()
        if use_nvfp4:
            # Convert the single shared avatar.pt (Sylvester Hadamard-256 W4A8) on-the-fly
            # into Blackwell native NVFP4 without leaving the Sylvester basis.
            for idx, block in enumerate(dit.transformer_blocks):
                prefix = f"transformer_blocks.{idx}"
                q_key = f"{prefix}.attn.to_q"
                k_key = f"{prefix}.attn.to_k"
                v_key = f"{prefix}.attn.to_v"
                out_key = f"{prefix}.attn.to_out.0"
                ff1_key = f"{prefix}.ff.net.0.proj"
                ff2_key = f"{prefix}.ff.net.2"
                block.attn.to_qkv = NVFP4Linear.fuse_qkv_w4a8_tensors(
                    packed_map[q_key],
                    packed_map[k_key],
                    packed_map[v_key],
                    codebook,
                    self.device,
                    rotate_input=False,
                )
                del block.attn.to_q, block.attn.to_k, block.attn.to_v
                for name, rot_in in ((out_key, True), (ff1_key, False), (ff2_key, False)):
                    replace_module(
                        dit,
                        name,
                        NVFP4Linear.from_w4a8_tensors(
                            packed_map[name],
                            codebook,
                            self.device,
                            rotate_input=rot_in,
                        ),
                    )
            torch.cuda.empty_cache()
        else:
            qkv_handled: set[str] = set()
            if cpu_fuse_qkv:
                for idx, block in enumerate(dit.transformer_blocks):
                    prefix = f"transformer_blocks.{idx}.attn"
                    q_key, k_key, v_key = f"{prefix}.to_q", f"{prefix}.to_k", f"{prefix}.to_v"
                    if q_key in packed_map and k_key in packed_map and v_key in packed_map:
                        block.attn.to_qkv = PackedLinear.fuse_qkv_tensors(
                            packed_map[q_key],
                            packed_map[k_key],
                            packed_map[v_key],
                            codebook,
                            self.device,
                            basis,
                            align_mode=base_align_mode,
                            inplace_scale=inplace_scale,
                        )
                        del block.attn.to_q, block.attn.to_k, block.attn.to_v
                        qkv_handled.update((q_key, k_key, v_key))
            for name, tensors in packed_map.items():
                if name in qkv_handled:
                    continue
                replace_module(
                    dit,
                    name,
                    PackedLinear(
                        tensors,
                        codebook,
                        self.device,
                        basis,
                        align_mode=base_align_mode,
                        inplace_scale=inplace_scale,
                    ),
                )
        for name, tensors in archive["int8"].items():
            replace_module(dit, name, INT8RefinerLinear(tensors, self.device, basis, align_mode=base_align_mode))
        self.dit = dit.eval()
        self.fast_align = fast_align
        self.use_nvfp4 = use_nvfp4
        self.quantization = "NVFP4 FWHT256" if use_nvfp4 else "W4A8 ConvRot"
        set_backend(default_backend_preference())

        if not fuse:
            return
        if use_nvfp4:
            dit.fused_w4a8_ops = (
                fused_rmsnorm_adaln_fwht256_bf16,
                fused_gated_res_rmsnorm_adaln_fwht256_bf16,
                fused_swiglu_fwht256_bf16,
            )
            if (
                sum(isinstance(m, NVFP4Linear) for m in dit.modules()),
                sum(isinstance(m, INT8RefinerLinear) for m in dit.modules()),
            ) != (self.layers * 4, 12):
                raise RuntimeError("Incomplete NVFP4/INT8 fusion")
            print(
                "Loaded",
                self.source,
                self.kept,
                f"NVFP4 FWHT256 fused projections={self.layers * 4} refiner INT8=12 "
                f"(on-the-fly convert {time.perf_counter() - t_quant:.2f}s)",
                flush=True,
            )
            return
        for block in dit.transformer_blocks:
            attn = block.attn
            if not hasattr(attn, "to_qkv"):
                attn.to_qkv = PackedLinear.fuse_qkv(attn.to_q, attn.to_k, attn.to_v)
                del attn.to_q, attn.to_k, attn.to_v
            if fast_align:
                # Fused norm1/residual_norm/swiglu output directly in the aligned FWHT-256 basis.
                attn.to_qkv.align_mode = "prealigned"
                block.ff.net[0].proj.align_mode = "prealigned"
                block.ff.net[2].align_mode = "prealigned"
        dit.fused_w4a8_ops = (
            (
                fused_rmsnorm_adaln_align_bf16,
                fused_gated_res_rmsnorm_adaln_align_bf16,
                fused_swiglu_align_bf16,
            )
            if fast_align
            else (
                fused_rmsnorm_adaln_bf16,
                fused_gated_res_rmsnorm_adaln_bf16,
                fused_swiglu_bf16,
            )
        )
        if (
            sum(isinstance(m, PackedLinear) for m in dit.modules()),
            sum(isinstance(m, INT8RefinerLinear) for m in dit.modules()),
        ) != (self.layers * 4, 12):
            raise RuntimeError("Incomplete W4A8/INT8 fusion")
        align_tag = " fast_align=FWHT256" if fast_align else ""
        print(
            "Loaded",
            self.source,
            self.kept,
            f"W4A8 fused projections={self.layers * 4} refiner INT8=12{align_tag}",
            flush=True,
        )


class Packed44(_PackedElite):
    layers = 44
    format_id = FORMAT44
    run = RUN44
