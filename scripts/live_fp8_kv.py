# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""FP8 storage with a single shared BF16 staging area for FlashAttention."""

import triton
import triton.language as tl


@triton.jit
def _expand(
    P,
    SCALE,
    OUT,
    META,
    COS,
    SIN,
    CAP: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0)
    side = tl.program_id(1)
    used = tl.load(META) * HEADS * D
    if block * B < used:
        x = block * B + tl.arange(0, B)
        stride = CAP * HEADS * D
        scale = tl.load(SCALE + side * CAP * HEADS + x // D, x < used, other=1.0).to(tl.float32)
        value = tl.load(P + side * stride + x, x < used, other=0.0).to(tl.float32) * scale
        first = tl.load(META + 1) * HEADS * D
        end = tl.load(META + 2) * HEADS * D
        if (side == 0) & (block * B < end) & ((block + 1) * B > first):
            col = x % D
            rotate = (x >= first) & (x < end) & (col < R)
            partner = tl.where(col < R // 2, x + R // 2, x - R // 2)
            other = tl.load(P + partner, rotate, other=0.0).to(tl.float32) * scale
            cs = tl.load(COS + col, col < R, other=1.0)
            sn = tl.load(SIN + col, col < R, other=0.0)
            value = tl.where(rotate, value * cs + tl.where(col < R // 2, -other, other) * sn, value)
        tl.store(OUT + side * stride + x, value, x < used)


@triton.jit
def _pack(
    K,
    V,
    P,
    SCALE,
    META,
    CAP: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    H: tl.constexpr,
):
    t = tl.program_id(0)
    heads = tl.program_id(1) * H + tl.arange(0, H)
    side = tl.program_id(2)
    offsets = heads[:, None] * D + tl.arange(0, D)[None, :]
    if side == 0:
        value = tl.load(K + t * KS + offsets, heads[:, None] < HEADS, other=0.0).to(tl.float32)
    else:
        value = tl.load(V + t * VS + offsets, heads[:, None] < HEADS, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 1) / 448.0, 1.0e-7)
    # Round once to the scale that will be used to decode this head.
    scale = scale.to(tl.float16).to(tl.float32)
    row = (side * CAP + tl.load(META) + t) * HEADS
    tl.store(
        P + row * D + offsets,
        tl.clamp(value / scale[:, None], -448.0, 448.0).to(tl.float8e4nv),
        heads[:, None] < HEADS,
    )
    tl.store(SCALE + row + heads, scale, heads < HEADS)


@triton.jit
def _append_bf16(
    K,
    V,
    OUT,
    META,
    CAP: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    H: tl.constexpr,
):
    t = tl.program_id(0)
    heads = tl.program_id(1) * H + tl.arange(0, H)
    side = tl.program_id(2)
    offsets = heads[:, None] * D + tl.arange(0, D)[None, :]
    if side == 0:
        value = tl.load(K + t * KS + offsets, heads[:, None] < HEADS, other=0.0)
    else:
        value = tl.load(V + t * VS + offsets, heads[:, None] < HEADS, other=0.0)
    row = (side * CAP + tl.load(META) + t) * HEADS
    tl.store(OUT + row * D + offsets, value.to(OUT.dtype.element_ty), heads[:, None] < HEADS)


def expand(cache, scales, scratch, meta, rotation):
    _, _, capacity, heads, dim = cache.shape
    cos, sin = rotation
    _expand[(triton.cdiv(capacity * heads * dim, 2048), 2)](
        cache, scales, scratch, meta, cos, sin, capacity, heads, dim, cos.numel(), 2048, num_warps=8
    )


def pack(k, v, cache, scales, meta):
    _, _, capacity, heads, dim = cache.shape
    _pack[(len(k), triton.cdiv(heads, 8), 2)](
        k, v, cache, scales, meta, capacity, heads, dim, k.stride(0), v.stride(0), 8, num_warps=4
    )


def append_bf16(k, v, out, meta):
    """Append current-chunk ``(k, v)`` into BF16 KV staging buffer at dynamic offset ``meta[0]`` (CUDA-Graph safe)."""
    _, _, capacity, heads, dim = out.shape
    if k.stride(1) != dim or k.stride(2) != 1:
        k = k.contiguous()
    if v.stride(1) != dim or v.stride(2) != 1:
        v = v.contiguous()
    _append_bf16[(len(k), triton.cdiv(heads, 8), 2)](
        k, v, out, meta, capacity, heads, dim, k.stride(0), v.stride(0), 8, num_warps=4
    )
