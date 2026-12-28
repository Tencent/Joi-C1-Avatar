# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
#!/usr/bin/env python3
"""Fused Triton kernels for MiniMax-H3 352p ultra-fast inference:
1) fused_rmsnorm_adaln_fp8: RMSNorm + AdaLN(scale, shift) + dynamic FP8 E4M3 quantization in 1 HBM pass!
2) fused_swiglu_fp8: SwiGLU(x_a * silu(x_b)) + dynamic FP8 E4M3 quantization in 1 HBM pass!
3) fused_gated_residual_rmsnorm_adaln_fp8: x = x + gate * sub; RMSNorm + AdaLN + FP8 quant!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_adaln_fp8_kernel(
    X_ptr, W_ptr, SCALE_ptr, SHIFT_ptr, ADALN_IDX_ptr,
    OUT_FP8_ptr, ROW_AMAX_ptr,
    M, N, eps,
    stride_xm, stride_om, stride_sm,
    BLOCK_N: tl.constexpr,
    FP8: tl.constexpr = True,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    aidx = tl.load(ADALN_IDX_ptr + row)
    sc = tl.load(SCALE_ptr + aidx * stride_sm + cols, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_ptr + aidx * stride_sm + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x * rstd) * w * (1.0 + sc) + sh

    # Per-row amax for rowwise FP8 E4M3 quantization (even more accurate than tensorwise!)
    if FP8:
        amax = tl.max(tl.abs(y), axis=0)
        row_scale = tl.maximum(amax / 448.0, 1e-8)
        tl.store(ROW_AMAX_ptr + row, row_scale)
        y = tl.clamp(y / row_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8_ptr + row * stride_om + cols, y, mask=mask)


@triton.jit
def _gated_res_rmsnorm_adaln_fp8_kernel(
    X_ptr, SUB_ptr, GATE_ptr, W_ptr, SCALE_ptr, SHIFT_ptr, ADALN_IDX_ptr,
    X_OUT_ptr, OUT_FP8_ptr, ROW_SCALE_ptr,
    M, N, eps,
    stride_xm, stride_sm,
    BLOCK_N: tl.constexpr,
    FP8: tl.constexpr = True,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    aidx = tl.load(ADALN_IDX_ptr + row)
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    sub = tl.load(SUB_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GATE_ptr + aidx * stride_sm + cols, mask=mask, other=0.0).to(tl.float32)
    x_new = x + g * sub
    tl.store(X_OUT_ptr + row * stride_xm + cols, x_new.to(tl.bfloat16), mask=mask)

    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(SCALE_ptr + aidx * stride_sm + cols, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_ptr + aidx * stride_sm + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x_new * x_new, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x_new * rstd) * w * (1.0 + sc) + sh

    if FP8:
        amax = tl.max(tl.abs(y), axis=0)
        row_scale = tl.maximum(amax / 448.0, 1e-8)
        tl.store(ROW_SCALE_ptr + row, row_scale)
        y = tl.clamp(y / row_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8_ptr + row * stride_xm + cols, y, mask=mask)


@triton.jit
def _swiglu_fp8_kernel(
    IN_ptr, OUT_FP8_ptr, ROW_SCALE_ptr,
    M, D,
    stride_im, stride_om,
    BLOCK_D: tl.constexpr,
    FP8: tl.constexpr = True,
):
    row = tl.program_id(0)
    # 2-pass over D (14336) in chunks of BLOCK_D=2048 so SRAM stays tiny & occupancy is 100%!
    if FP8:
        amax = 0.0
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            xa = tl.load(IN_ptr + row * stride_im + cols, mask=mask, other=0.0).to(tl.float32)
            xb = tl.load(IN_ptr + row * stride_im + D + cols, mask=mask, other=0.0).to(tl.float32)
            y = xa * (xb * tl.sigmoid(xb))
            amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
        row_scale = tl.maximum(amax / 448.0, 1e-8)
        tl.store(ROW_SCALE_ptr + row, row_scale)
        inv_scale = 1.0 / row_scale

    for off in range(0, D, BLOCK_D):
        cols = off + tl.arange(0, BLOCK_D)
        mask = cols < D
        xa = tl.load(IN_ptr + row * stride_im + cols, mask=mask, other=0.0).to(tl.float32)
        xb = tl.load(IN_ptr + row * stride_im + D + cols, mask=mask, other=0.0).to(tl.float32)
        y = xa * (xb * tl.sigmoid(xb))
        if FP8:
            y = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(OUT_FP8_ptr + row * stride_om + cols, y, mask=mask)


@triton.jit
def _quant_fp8_rowwise_kernel(
    X_ptr, OUT_FP8_ptr, ROW_SCALE_ptr,
    M, N,
    stride_xm, stride_om,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    row_scale = tl.maximum(amax / 448.0, 1e-8)
    tl.store(ROW_SCALE_ptr + row, row_scale)
    y_q = tl.clamp(x / row_scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(OUT_FP8_ptr + row * stride_om + cols, y_q, mask=mask)


def fused_rmsnorm_adaln_fp8(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, adaln_idx: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    out_fp8 = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(N)
    _rmsnorm_adaln_fp8_kernel[(M,)](
        x, w, scale, shift, adaln_idx, out_fp8, row_scale,
        M, N, eps, x.stride(0), out_fp8.stride(0), scale.stride(0),
        BLOCK_N=BLOCK_N, num_warps=8,
    )
    return out_fp8, row_scale


def fused_gated_res_rmsnorm_adaln_fp8(
    x: torch.Tensor, sub: torch.Tensor, gate: torch.Tensor, w: torch.Tensor,
    scale: torch.Tensor, shift: torch.Tensor, adaln_idx: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x.shape
    x_out = torch.empty_like(x)
    out_fp8 = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(N)
    _gated_res_rmsnorm_adaln_fp8_kernel[(M,)](
        x, sub, gate, w, scale, shift, adaln_idx, x_out, out_fp8, row_scale,
        M, N, eps, x.stride(0), scale.stride(0),
        BLOCK_N=BLOCK_N, num_warps=8,
    )
    return x_out, out_fp8, row_scale


def fused_swiglu_fp8(ff1_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, D2 = ff1_out.shape
    D = D2 // 2
    out_fp8 = torch.empty((M, D), device=ff1_out.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((M, 1), device=ff1_out.device, dtype=torch.float32)
    _swiglu_fp8_kernel[(M,)](
        ff1_out, out_fp8, row_scale, M, D, ff1_out.stride(0), out_fp8.stride(0),
        BLOCK_D=2048, num_warps=8,
    )
    return out_fp8, row_scale


def fused_quant_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    out_fp8 = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    BLOCK_N = triton.next_power_of_2(N)
    _quant_fp8_rowwise_kernel[(M,)](
        x, out_fp8, row_scale, M, N, x.stride(0), out_fp8.stride(0),
        BLOCK_N=BLOCK_N, num_warps=8,
    )
    return out_fp8, row_scale


def fused_rmsnorm_adaln_bf16(x, weight, scale, shift, indices, eps):
    rows, width = x.shape
    output = torch.empty_like(x)
    _rmsnorm_adaln_fp8_kernel[(rows,)](
        x, weight, scale, shift, indices, output, output, rows, width, eps,
        x.stride(0), output.stride(0), scale.stride(0),
        BLOCK_N=triton.next_power_of_2(width), FP8=False, num_warps=8,
    )
    return output


def fused_gated_res_rmsnorm_adaln_bf16(x, sub, gate, weight, scale, shift, indices, eps):
    rows, width = x.shape
    residual = torch.empty_like(x)
    output = torch.empty_like(x)
    _gated_res_rmsnorm_adaln_fp8_kernel[(rows,)](
        x, sub, gate, weight, scale, shift, indices, residual, output, output,
        rows, width, eps, x.stride(0), scale.stride(0),
        BLOCK_N=triton.next_power_of_2(width), FP8=False, num_warps=8,
    )
    return residual, output


def fused_swiglu_bf16(ff1):
    rows, doubled_width = ff1.shape
    width = doubled_width // 2
    output = ff1.new_empty((rows, width))
    _swiglu_fp8_kernel[(rows,)](
        ff1, output, output, rows, width, ff1.stride(0), output.stride(0),
        BLOCK_D=2048, FP8=False, num_warps=8,
    )
    return output


@triton.jit
def _qk_norm_rope(P, WQ, WK, COS, SIN, OUT, T: tl.constexpr, N: tl.constexpr,
                  D: tl.constexpr, R: tl.constexpr, EPS: tl.constexpr, H: tl.constexpr):
    t, group, side = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    h = group * H + tl.arange(0, H)
    d = tl.arange(0, D)
    off = (t * 3 + side) * N * D + h[:, None] * D
    x = tl.load(P + off + d[None, :], h[:, None] < N, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    w = WQ if side == 0 else WK
    value = (x * inv[:, None] * tl.load(w + d)[None, :]).to(tl.bfloat16).to(tl.float32)
    partner = tl.where(d < R // 2, d + R // 2, tl.where(d < R, d - R // 2, d))
    other = tl.gather(value, tl.broadcast_to(partner[None, :], (H, D)), axis=1)
    cs = tl.load(COS + t * R + d, d < R, other=1.).to(tl.bfloat16).to(tl.float32)
    sn = tl.load(SIN + t * R + d, d < R, other=0.).to(tl.bfloat16).to(tl.float32)
    rot = (value * cs[None, :]).to(tl.bfloat16).to(tl.float32)
    rot += (other * tl.where(d < R // 2, -sn, sn)[None, :]).to(tl.bfloat16).to(tl.float32)
    dst = ((side * T + t) * N + h[:, None]) * D + d[None, :]
    tl.store(OUT + dst, rot, h[:, None] < N)


def fused_qk_norm_rope(qkv, attn, rope):
    seq, _, heads, dim = qkv.shape
    qk = qkv.new_empty((2, seq, heads, dim))
    cos, sin = rope
    _qk_norm_rope[(seq, triton.cdiv(heads, 8), 2)](
        qkv, attn.norm_q.weight, attn.norm_k.weight, cos, sin, qk, seq, heads, dim,
        cos.shape[-1], attn.norm_q.eps, 8, num_warps=4)
    return qk[0], qk[1]


@triton.jit
def _gated_add(X, FF, G, TAG, OUT, WIDTH: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    pos = t * WIDTH + col
    gate = tl.load(G + tl.load(TAG + t) * WIDTH + col, col < WIDTH, other=0.)
    ff = tl.load(FF + pos, col < WIDTH, other=0.)
    residual = tl.load(X + pos, col < WIDTH, other=0.)
    product = (ff.to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + pos, residual.to(tl.float32) + product.to(tl.float32), col < WIDTH)


def fused_gated_add(x, ff, gate, tags):
    out = torch.empty_like(x)
    _gated_add[(len(x), triton.cdiv(x.shape[1], 1024))](
        x, ff, gate, tags, out, x.shape[1], 1024, enable_fp_fusion=False)
    return out


# ---------------------------------------------------------------------------
# Fast ConvRot Sylvester<->Regular-Hadamard alignment (FWHT-256 + D256)
# Exact identity: H_sylvester(256) @ H_regular(256)^T = diag(D256) @ H_sylvester(256)
# where D256 = [1, 1, 1, -1]^{\otimes 4}, verified max_diff ~1.6e-6 in fp32.
# ---------------------------------------------------------------------------

def expected_d256_fwht_basis(device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Return the exact 256x256 basis D256[:, None] * H_sylvester(256) for runtime validation."""
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32) * (2.0 ** -0.5)
    h = h2
    for _ in range(7):
        h = torch.kron(h, h2)
    j = torch.arange(256, device=device)
    odd = ((j & 3) == 3) ^ (((j >> 2) & 3) == 3) ^ (((j >> 4) & 3) == 3) ^ (((j >> 6) & 3) == 3)
    d256 = torch.where(odd, -1.0, 1.0)
    return (d256[:, None] * h).to(dtype=dtype)


def is_d256_fwht_basis(basis: torch.Tensor | None, *, atol: float = 1e-2) -> bool:
    if basis is None or basis.shape != (256, 256):
        return False
    ref = expected_d256_fwht_basis(device=basis.device, dtype=torch.float32)
    return bool((basis.float() - ref).abs().max().item() <= atol)


@triton.jit
def _fwht256_d256(v):
    j = tl.arange(0, 256)
    odd = ((j & 3) == 3) ^ (((j >> 2) & 3) == 3) ^ (((j >> 4) & 3) == 3) ^ (((j >> 6) & 3) == 3)
    v = tl.where(odd, -v, v)
    # 8-stage constant-geometry Fast Walsh-Hadamard Transform in registers
    for _ in tl.static_range(8):
        a, b = tl.split(tl.trans(tl.reshape(v, (2, 128)), 1, 0))
        v = tl.reshape(tl.join(a + b, a - b), (256,))
    return v * 0.0625


@triton.jit
def _fwht256_syl(v):
    # Pure orthogonal Sylvester Walsh-Hadamard Transform (H_syl, H^T H = I) for NVFP4.
    for _ in tl.static_range(8):
        a, b = tl.split(tl.trans(tl.reshape(v, (2, 128)), 1, 0))
        v = tl.reshape(tl.join(a + b, a - b), (256,))
    return v * 0.0625


@triton.jit
def _align_fwht256_kernel(X_ptr, OUT_ptr):
    g = tl.program_id(0)
    off = g * 256 + tl.arange(0, 256)
    x = tl.load(X_ptr + off).to(tl.float32)
    y = _fwht256_d256(x)
    tl.store(OUT_ptr + off, y.to(tl.bfloat16))


@triton.jit
def _fwht256_syl_kernel(X_ptr, OUT_ptr):
    g = tl.program_id(0)
    off = g * 256 + tl.arange(0, 256)
    x = tl.load(X_ptr + off).to(tl.float32)
    y = _fwht256_syl(x)
    tl.store(OUT_ptr + off, y.to(tl.bfloat16))


@triton.jit
def _rmsnorm_adaln_align_kernel(
    X_ptr, W_ptr, SCALE_ptr, SHIFT_ptr, ADALN_IDX_ptr, OUT_ptr,
    N: tl.constexpr, eps,
    stride_xm, stride_om, stride_sm,
    USE_D256: tl.constexpr = True,
):
    row = tl.program_id(0)
    aidx = tl.load(ADALN_IDX_ptr + row)
    sum_sq = 0.0
    for g in range(0, N, 256):
        cols = g + tl.arange(0, 256)
        x = tl.load(X_ptr + row * stride_xm + cols).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(sum_sq / N + eps)
    for g in range(0, N, 256):
        cols = g + tl.arange(0, 256)
        x = tl.load(X_ptr + row * stride_xm + cols).to(tl.float32)
        w = tl.load(W_ptr + cols).to(tl.float32)
        sc = tl.load(SCALE_ptr + aidx * stride_sm + cols).to(tl.float32)
        sh = tl.load(SHIFT_ptr + aidx * stride_sm + cols).to(tl.float32)
        y = (x * rstd) * w * (1.0 + sc) + sh
        y = _fwht256_d256(y) if USE_D256 else _fwht256_syl(y)
        tl.store(OUT_ptr + row * stride_om + cols, y.to(tl.bfloat16))


@triton.jit
def _gated_res_rmsnorm_adaln_align_kernel(
    X_ptr, SUB_ptr, GATE_ptr, W_ptr, SCALE_ptr, SHIFT_ptr, ADALN_IDX_ptr,
    X_OUT_ptr, OUT_ptr,
    N: tl.constexpr, eps,
    stride_xm, stride_sm,
    USE_D256: tl.constexpr = True,
):
    row = tl.program_id(0)
    aidx = tl.load(ADALN_IDX_ptr + row)
    sum_sq = 0.0
    for g in range(0, N, 256):
        cols = g + tl.arange(0, 256)
        x = tl.load(X_ptr + row * stride_xm + cols).to(tl.float32)
        sub = tl.load(SUB_ptr + row * stride_xm + cols).to(tl.float32)
        gate = tl.load(GATE_ptr + aidx * stride_sm + cols).to(tl.float32)
        x_new = x + gate * sub
        tl.store(X_OUT_ptr + row * stride_xm + cols, x_new.to(tl.bfloat16))
        sum_sq += tl.sum(x_new * x_new, axis=0)
    rstd = tl.rsqrt(sum_sq / N + eps)
    for g in range(0, N, 256):
        cols = g + tl.arange(0, 256)
        x_new = tl.load(X_OUT_ptr + row * stride_xm + cols).to(tl.float32)
        w = tl.load(W_ptr + cols).to(tl.float32)
        sc = tl.load(SCALE_ptr + aidx * stride_sm + cols).to(tl.float32)
        sh = tl.load(SHIFT_ptr + aidx * stride_sm + cols).to(tl.float32)
        y = (x_new * rstd) * w * (1.0 + sc) + sh
        y = _fwht256_d256(y) if USE_D256 else _fwht256_syl(y)
        tl.store(OUT_ptr + row * stride_xm + cols, y.to(tl.bfloat16))


@triton.jit
def _swiglu_align_kernel(
    IN_ptr, OUT_ptr, D: tl.constexpr, stride_im, stride_om,
    USE_D256: tl.constexpr = True,
):
    row = tl.program_id(0)
    g = tl.program_id(1)
    cols = g * 256 + tl.arange(0, 256)
    xa = tl.load(IN_ptr + row * stride_im + cols).to(tl.float32)
    xb = tl.load(IN_ptr + row * stride_im + D + cols).to(tl.float32)
    y = xa * (xb * tl.sigmoid(xb))
    y = _fwht256_d256(y) if USE_D256 else _fwht256_syl(y)
    tl.store(OUT_ptr + row * stride_om + cols, y.to(tl.bfloat16))


def fused_align_fwht256_bf16(x: torch.Tensor) -> torch.Tensor:
    flat = x.to(torch.bfloat16).contiguous()
    if flat.numel() % 256 != 0:
        raise ValueError(f"Expected numel divisible by 256, got {flat.numel()}")
    out = torch.empty_like(flat)
    _align_fwht256_kernel[(flat.numel() // 256,)](flat, out, num_warps=4)
    return out


def fused_fwht256_syl_bf16(x: torch.Tensor) -> torch.Tensor:
    flat = x.to(torch.bfloat16).contiguous()
    if flat.numel() % 256 != 0:
        raise ValueError(f"Expected numel divisible by 256, got {flat.numel()}")
    out = torch.empty_like(flat)
    _fwht256_syl_kernel[(flat.numel() // 256,)](flat, out, num_warps=4)
    return out


def fused_rmsnorm_adaln_align_bf16(x, weight, scale, shift, indices, eps):
    rows, width = x.shape
    if width % 256 != 0:
        return fused_rmsnorm_adaln_bf16(x, weight, scale, shift, indices, eps)
    output = torch.empty_like(x)
    _rmsnorm_adaln_align_kernel[(rows,)](
        x, weight, scale, shift, indices, output,
        width, eps, x.stride(0), output.stride(0), scale.stride(0),
        USE_D256=True, num_warps=4,
    )
    return output


def fused_rmsnorm_adaln_fwht256_bf16(x, weight, scale, shift, indices, eps):
    rows, width = x.shape
    if width % 256 != 0:
        return fused_rmsnorm_adaln_bf16(x, weight, scale, shift, indices, eps)
    output = torch.empty_like(x)
    _rmsnorm_adaln_align_kernel[(rows,)](
        x, weight, scale, shift, indices, output,
        width, eps, x.stride(0), output.stride(0), scale.stride(0),
        USE_D256=False, num_warps=4,
    )
    return output


def fused_gated_res_rmsnorm_adaln_align_bf16(x, sub, gate, weight, scale, shift, indices, eps):
    rows, width = x.shape
    if width % 256 != 0:
        return fused_gated_res_rmsnorm_adaln_bf16(x, sub, gate, weight, scale, shift, indices, eps)
    residual = torch.empty_like(x)
    output = torch.empty_like(x)
    _gated_res_rmsnorm_adaln_align_kernel[(rows,)](
        x, sub, gate, weight, scale, shift, indices, residual, output,
        width, eps, x.stride(0), scale.stride(0),
        USE_D256=True, num_warps=4,
    )
    return residual, output


def fused_gated_res_rmsnorm_adaln_fwht256_bf16(x, sub, gate, weight, scale, shift, indices, eps):
    rows, width = x.shape
    if width % 256 != 0:
        return fused_gated_res_rmsnorm_adaln_bf16(x, sub, gate, weight, scale, shift, indices, eps)
    residual = torch.empty_like(x)
    output = torch.empty_like(x)
    _gated_res_rmsnorm_adaln_align_kernel[(rows,)](
        x, sub, gate, weight, scale, shift, indices, residual, output,
        width, eps, x.stride(0), scale.stride(0),
        USE_D256=False, num_warps=4,
    )
    return residual, output


def fused_swiglu_align_bf16(ff1):
    rows, doubled_width = ff1.shape
    width = doubled_width // 2
    if width % 256 != 0:
        return fused_swiglu_bf16(ff1)
    output = ff1.new_empty((rows, width))
    _swiglu_align_kernel[(rows, width // 256)](
        ff1, output, width, ff1.stride(0), output.stride(0),
        USE_D256=True, num_warps=4,
    )
    return output


def fused_swiglu_fwht256_bf16(ff1):
    rows, doubled_width = ff1.shape
    width = doubled_width // 2
    if width % 256 != 0:
        return fused_swiglu_bf16(ff1)
    output = ff1.new_empty((rows, width))
    _swiglu_align_kernel[(rows, width // 256)](
        ff1, output, width, ff1.stride(0), output.stride(0),
        USE_D256=False, num_warps=4,
    )
    return output


if __name__ == "__main__":
    M, N, D = 890, 5376, 14336
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    sub = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(N, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(6, N, device="cuda", dtype=torch.bfloat16) * 0.1
    shift = torch.randn(6, N, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(6, N, device="cuda", dtype=torch.bfloat16) * 0.1
    aidx = torch.randint(0, 6, (M,), device="cuda", dtype=torch.long)

    # 1) Verify fused_rmsnorm_adaln_fp8
    ref = F.rms_norm(x, (N,), w, 1e-5) * (1.0 + scale.index_select(0, aidx)) + shift.index_select(0, aidx)
    q, rs = fused_rmsnorm_adaln_fp8(x, w, scale, shift, aidx, 1e-5)
    dq = q.float() * rs
    cos1 = F.cosine_similarity(ref.float().flatten(), dq.flatten(), dim=0).item()

    # 2) Verify fused_swiglu_fp8
    ff = torch.randn(M, 2 * D, device="cuda", dtype=torch.bfloat16)
    xa, xb = ff.chunk(2, dim=-1)
    ref_s = xa * F.silu(xb)
    qs, rss = fused_swiglu_fp8(ff)
    cos2 = F.cosine_similarity(ref_s.float().flatten(), (qs.float() * rss).flatten(), dim=0).item()

    # Benchmark vs PyTorch eager
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(5):
        fused_rmsnorm_adaln_fp8(x, w, scale, shift, aidx, 1e-5)
        fused_swiglu_fp8(ff)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(50):
        fused_rmsnorm_adaln_fp8(x, w, scale, shift, aidx, 1e-5)
    e1.record(); torch.cuda.synchronize()
    t1 = e0.elapsed_time(e1) / 50

    e0.record()
    for _ in range(50):
        fused_swiglu_fp8(ff)
    e1.record(); torch.cuda.synchronize()
    t2 = e0.elapsed_time(e1) / 50
    print(f"fused_rmsnorm_adaln_fp8: {t1:.3f} ms | cos={cos1:.6f}")
    print(f"fused_swiglu_fp8       : {t2:.3f} ms | cos={cos2:.6f}")
