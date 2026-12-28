"""Probe the CUDA kernels with one real checkpoint layer, before running the full encoders."""
import argparse
import os
from pathlib import Path

import torch

from avatar.h3.attention import (
    attention,
    attention_varlen,
    attention_with_kvcache,
    default_backend_preference,
    get_backend,
    set_backend,
    use_kv_varlen,
    varlen_backend_name,
)
from avatar.h3.elite_w4a8 import FORMAT, INT8RefinerLinear, W4A8SVDLinear
from avatar.h3.fused_triton_ops import fused_swiglu_bf16
from scripts import live_fp8_kv
from scripts.profiles import CHECKPOINT_NAME


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("COMFY_KITCHEN_INT4_INT8_WEIGHT_CHUNK_N", "8192")
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name} / SM{props.major}{props.minor} / PyTorch {torch.__version__} / CUDA {torch.version.cuda}")
    path = args.model_root / CHECKPOINT_NAME
    archive = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if archive["format"] != FORMAT:
        parser.error("Expected a v2 Elite-44L W4A8 checkpoint")
    device = "cuda:0"
    torch.manual_seed(42)
    qkv = W4A8SVDLinear.fuse_qkv(*[
        W4A8SVDLinear(archive["packed"][f"transformer_blocks.0.attn.to_{name}"],
                       archive["codebook"].to(device), device)
        for name in "qkv"
    ])
    x = torch.randn(128, qkv.svd_a.shape[-1], device=device, dtype=torch.bfloat16)
    set_backend(default_backend_preference())
    q, k, v = qkv(x).reshape(128, 3, 56, 128).unbind(1)
    cu = torch.tensor([0, len(q)], device=device, dtype=torch.int32)
    att = attention_varlen(q, k, v, cu, cu, len(q), len(k))
    fixed = attention(q[None].transpose(1, 2), k[None].transpose(1, 2), v[None].transpose(1, 2)).transpose(1, 2)
    refiner = INT8RefinerLinear(archive["int8"]["token_refiner.refiner_blocks.0.attn.to_q"], device)
    refined = refiner(x)
    activated = fused_swiglu_bf16(torch.cat((x, x), dim=-1))
    for label, tensor in (
        (f"{varlen_backend_name()} varlen", att),
        (f"{get_backend()} fixed", fixed),
        ("INT8", refined),
        ("Triton", activated),
    ):
        if not torch.isfinite(tensor).all().item() or not torch.count_nonzero(tensor).item():
            raise RuntimeError(f"{label} returned invalid activations")
    torch.testing.assert_close(att, fixed[0], rtol=0.02, atol=0.02)
    # Verify padded-buffer Triton append_bf16 + attention_varlen parity against attention_with_kvcache.
    kv_buf = torch.randn((2, 1, 256, 56, 128), device=device, dtype=torch.bfloat16)
    kv_ref = kv_buf.clone()
    meta = torch.tensor([64, 0, 0], device=device, dtype=torch.int32)
    live_fp8_kv.append_bf16(k, v, kv_buf, meta)
    cu_q = torch.tensor([0, len(q)], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 64 + len(q)], device=device, dtype=torch.int32)
    att_vl = attention_varlen(q, kv_buf[0, 0], kv_buf[1, 0], cu_q, cu_k, len(q), 256)
    att_kv = attention_with_kvcache(q[None], kv_ref[0], kv_ref[1], k=k[None], v=v[None], cache_seqlens=meta[:1])[0]
    torch.testing.assert_close(att_vl, att_kv, rtol=0.02, atol=0.02)
    print(
        f"Packed W4A8, INT8 refiner, {get_backend()} (varlen={varlen_backend_name()}, kv_varlen={use_kv_varlen()}) "
        "and Triton smoke checks passed."
    )


if __name__ == "__main__":
    main()
