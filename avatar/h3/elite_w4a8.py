# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
"""Run packed Elite-44L QAT projections on the CUDA INT8 kernels."""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from comfy_kitchen.backends import cuda as ck_cuda
from .utils import empty_weights
from .attention import attention_varlen, default_backend_preference, set_backend
from .fused_triton_ops import (
    fused_gated_add,
    fused_gated_res_rmsnorm_adaln_bf16,
    fused_qk_norm_rope,
    fused_rmsnorm_adaln_bf16,
    fused_swiglu_bf16,
)
from .h3_fast_engine import FastH3Engine, H3BlockWithKVCache
from .h3_quant_runtime import DiscreteAdaLNModulation, DiscreteAdaLNOut
from .model import MiniMaxH3DiT


ELITE_MODELS = {
    "elite_from_c1s250_s400_w4a8": "w4a8_elite_44l_from_c1s250",
}
FORMAT = "elite44l_svdquant_w4a8_mma_ck_convrot_v2"


class W4A8SVDLinear(nn.Module):
    def __init__(self, tensors, codebook, device):
        super().__init__()
        for name, value in tensors.items():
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
            for name in ("packed", "scale", "channel_scale", "svd_a")
        }
        tensors["svd_b"] = torch.block_diag(q.svd_b, k.svd_b, v.svd_b)
        if q.bias is not None:
            tensors["bias"] = torch.cat([proj.bias for proj in parts])
        return cls(tensors, q.codebook, q.packed.device)

    def forward(self, x):
        x = x.to(torch.bfloat16)
        main = ck_cuda.w4a8_packed_linear(
            x, self.packed, self.empty_scale, self.scale,
            codebook=self.codebook, bias=self.bias,
            group_size=16, convrot_groupsize=256, out_dtype=x.dtype,
        )
        residual = F.linear(F.linear(x, self.svd_a), self.svd_b)
        return main * self.channel_scale + residual


class INT8RefinerLinear(nn.Module):
    def __init__(self, tensors, device):
        super().__init__()
        self.register_buffer("weight", tensors["weight"].to(device))
        self.register_buffer("scale", tensors["scale"].to(device))
        bias = tensors.get("bias")
        self.register_buffer("bias", bias.to(device) if bias is not None else None)

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
        quant, scale = ck_cuda.quantize_int8_convrot_staged(rows, 256)
        # cuBLAS INT8 requires the token dimension to be aligned.
        count = rows.shape[0]
        pad = max(32, (count + 7) // 8 * 8) - count
        accum = torch._int_mm(F.pad(quant, (0, 0, 0, pad)), self.weight.t())[:count]
        out = accum.float() * scale.reshape(-1, 1) * self.scale
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype).reshape(*x.shape[:-1], self.weight.shape[0])


def _replace(root, name, module):
    parent, _, child = name.rpartition(".")
    root.get_submodule(parent)._modules[child] = module


class EliteW4A8Engine:
    def __init__(self, variant: str, checkpoint: Path, device: str, *, required_format: str | None = None):
        self.variant = variant
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Elite W4A8 requires a CUDA device and the packed INT8 kernels")
        self.path = checkpoint
        archive = torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
        if required_format is not None and archive.get("format") != required_format:
            raise ValueError(f"Elite CUDA Graph inference requires the corrected v2 weights. Re-download {self.path.name}")
        if archive["source"]["run"] != ELITE_MODELS[variant]:
            raise ValueError(f"Incorrect packed model for {variant}: {self.path}")
        if (archive["architecture"]["num_layers"], archive["source"]["iteration"]) != (44, 400):
            raise ValueError(f"Expected the Elite-44L iter400 checkpoint in {self.path}")
        if (len(archive["packed"]), len(archive["int8"])) != (264, 12):
            raise ValueError(f"Incomplete W4A8 backbone or INT8 refiner in {self.path}")

        self.source = archive["source"]
        self.skip = archive["skip_s0"]
        self.steps = archive["steps"]
        self.video_shift = archive["video_shift"]
        self.audio_shift = archive["audio_shift"]
        self.config = {"training": archive["training"], "autoregressive": archive["autoregressive"]}
        with empty_weights(include_buffers=False):
            dit = MiniMaxH3DiT(**archive["architecture"])
        dit.time_embedder = nn.Identity()
        dit.norm_out = nn.Identity()
        for block in dit.transformer_blocks:
            block.adaln_proj = nn.Identity()
        for name in (*archive["packed"], *archive["int8"]):
            _replace(dit, name, nn.Identity())
        dit.load_state_dict(archive["dense"], strict=True, assign=True)

        tables = archive["adaln"]
        keys = tables["keys"]
        for block, table in zip(dit.transformer_blocks, tables["blocks"], strict=True):
            block.adaln_proj = DiscreteAdaLNModulation({k: tuple(table[i].unbind(0)) for i, k in enumerate(keys)})
        output = tables["out"]
        norm = nn.RMSNorm(dit.hidden_size, eps=output["eps"], dtype=torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(output["norm"])
        dit.norm_out = DiscreteAdaLNOut(norm, {k: (output["shift"][i], output["scale"][i]) for i, k in enumerate(keys)})
        dit._discrete_adaln = True
        dit.to(self.device)

        codebook = archive["codebook"].to(self.device)
        for name, tensors in archive["packed"].items():
            _replace(dit, name, W4A8SVDLinear(tensors, codebook, self.device))
        for name, tensors in archive["int8"].items():
            _replace(dit, name, INT8RefinerLinear(tensors, self.device))
        self.dit = dit.eval()
        set_backend(default_backend_preference())
        print(
            f"[Elite W4A8] {self.source['run']} iter{self.source['iteration']} ({self.source['ema']} EMA), "
            f"44 blocks, 264 packed W4A8 CUDA INT8 projections, 12 INT8 refiner projections, "
            f"rank-16 SVD residual, skip_s0={self.skip}",
            flush=True,
        )


class EliteW4A8Block(H3BlockWithKVCache):
    def __init__(self, orig_block, device):
        super().__init__(orig_block, device)
        self.qkv = W4A8SVDLinear.fuse_qkv(orig_block.attn.to_q, orig_block.attn.to_k, orig_block.attn.to_v)
        self.out_proj = orig_block.attn.to_out[0]
        self.ff1 = orig_block.ff.net[0].proj
        self.ff2 = orig_block.ff.net[2]

    def attend(self, qkv, rope, k_cache, v_cache, metadata):
        write_positions, cu_q, cu_k = metadata
        qkv = qkv.view(-1, 3, self.heads, self.head_dim)
        q, k = fused_qk_norm_rope(qkv, self, rope)
        k_cache, v_cache = k_cache[0], v_cache[0]
        k_cache.index_copy_(0, write_positions, k)
        v_cache.index_copy_(0, write_positions, qkv[:, 2])
        return attention_varlen(
            q, k_cache, v_cache, cu_q, cu_k, q.shape[0], k_cache.shape[0],
            softmax_scale=self.softmax_scale, causal=False,
        ).reshape(-1, self.inner_dim)

    def forward(self, hs, mods, indices, rope, k_cache, v_cache, metadata):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
        norm = fused_rmsnorm_adaln_bf16(hs, self.norm1_w, scale_msa, shift_msa, indices, self.norm1_eps)
        attended = self.attend(self.qkv(norm), rope, k_cache, v_cache, metadata)
        hs, norm = fused_gated_res_rmsnorm_adaln_bf16(
            hs, self.out_proj(attended), gate_msa, self.norm2_w, scale_mlp, shift_mlp, indices, self.norm2_eps,
        )
        return fused_gated_add(hs, self.ff2(fused_swiglu_bf16(self.ff1(norm))), gate_mlp, indices)


class EliteW4A8GraphEngine(FastH3Engine):
    """Packed CUDA INT8 projections with fused Triton and a replayable FlashAttention KV cache."""

    graph_warmup_runs = 1

    def __init__(self, variant: str, checkpoint: Path, device: str):
        nn.Module.__init__(self)
        if not ck_cuda._EXT_AVAILABLE:
            raise RuntimeError(f"Elite W4A8 requires the Comfy Kitchen CUDA extension: {ck_cuda._EXT_ERROR}")
        packed = EliteW4A8Engine(variant, checkpoint, device, required_format=FORMAT)
        ar = packed.config["autoregressive"]
        training = packed.config["training"]
        if (packed.steps, ar["chunk_size"], ar["audio_lookahead_chunks"]) != (3, 5, 2):
            raise ValueError("The Elite CUDA Graph runtime requires 3 denoising steps, chunk size 5 and 2 audio lookahead chunks")
        if (training["imgvid_cond_noise_aug"], training["audio_cond_noise_aug"]) != (0.999, 1.0):
            raise ValueError("The Elite CUDA Graph runtime requires the published anchor conditioning schedule")
        self.device = packed.device
        self.variant = variant
        self.skip_s0 = frozenset(packed.skip)
        self._configure_dit(packed.dit, EliteW4A8Block, video_shift=packed.video_shift, refiner_dtype=None)
        del packed
        torch.cuda.empty_cache()

    def _attention_metadata(self, seq_len, kv):
        # Graph replays read the current history length and write just the new tokens.
        offsets = kv.cache_seqlens.new_zeros((2, 2))
        offsets[0, 1].fill_(seq_len)
        torch.add(kv.cache_seqlens, seq_len, out=offsets[1, 1:])
        positions = torch.arange(seq_len, device=self.device) + kv.cache_seqlens
        return positions, offsets[0], offsets[1]
