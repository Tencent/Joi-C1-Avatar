# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
from __future__ import annotations

import importlib
import os

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

flex_attention = torch.compile(flex_attention, dynamic=True, fullgraph=True)

KERNEL_IMPORTS = (
    ("flash_attention_4", "flash_attn.cute", "flash_attn_func"),
    ("flash_attention_3", "flash_attn_interface", "flash_attn_func"),
    ("flash_attention_2", "flash_attn", "flash_attn_func"),
    ("sage_attention", "sageattention", "sageattn"),
    ("xformers", "xformers.ops", "memory_efficient_attention"),
)
BACKEND_ORDER = tuple(name for name, _, _ in KERNEL_IMPORTS) + ("sdpa",)
FLASH_BACKENDS = ("flash_attention_4", "flash_attention_3", "flash_attention_2")
FORWARD_ONLY = {"sage_attention"}

BACKEND_SKIP_REASONS: dict[str, str] = {}
KVCACHE_KERNELS: dict[str, object] = {}
VARLEN_KERNELS: dict[str, object] = {}


def _device_capability(device: torch.device | int | None = None) -> tuple[int, int] | None:
    if device is not None:
        dev = torch.device(device) if not isinstance(device, int) else torch.device("cuda", device)
        if dev.type != "cuda":
            return None
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return None


def _backend_supported_on_capability(name: str, capability: tuple[int, int] | None) -> bool:
    if capability is None:
        return True
    if name == "flash_attention_4":
        # CuTe DSL FA4 kernels target Hopper (SM90) and Blackwell (SM100/SM120+).
        return capability >= (9, 0)
    if name == "flash_attention_3":
        # FA3 WGMMA kernels are Hopper-only (SM90); SM89 (4090) and SM100+ must fall back.
        return capability == (9, 0)
    if name == "flash_attention_2":
        return capability >= (8, 0)
    return True


def _unwrap_output(out):
    return out[0] if isinstance(out, tuple) else out


def load_kernels():
    kernels = {}
    BACKEND_SKIP_REASONS.clear()
    KVCACHE_KERNELS.clear()
    VARLEN_KERNELS.clear()
    for name, module, attr in KERNEL_IMPORTS:
        try:
            imported = importlib.import_module(module)
            func = getattr(imported, attr)
        except (ImportError, OSError, AttributeError, RuntimeError) as error:
            # Optional higher-version backends (e.g., flash_attn.cute needing cuda/cutlass DSL
            # inside flash_attn 2.8.x) must skip cleanly instead of blocking FA3/FA2/SDPA fallback.
            BACKEND_SKIP_REASONS[name] = f"{type(error).__name__}: {error}"
            continue
        kernels[name] = func
        if name in FLASH_BACKENDS:
            kv_fn = getattr(imported, "flash_attn_with_kvcache", None)
            if callable(kv_fn):
                KVCACHE_KERNELS[name] = kv_fn
            vl_fn = getattr(imported, "flash_attn_varlen_func", None)
            if callable(vl_fn):
                VARLEN_KERNELS[name] = vl_fn
    kernels["sdpa"] = F.scaled_dot_product_attention
    return kernels


KERNELS = load_kernels()


def available_backends(
    *,
    require_backward: bool = False,
    capability: tuple[int, int] | None | object = ...,
) -> tuple[str, ...]:
    cap = _device_capability() if capability is ... else capability
    return tuple(
        name
        for name in BACKEND_ORDER
        if name in KERNELS
        and (not require_backward or name not in FORWARD_ONLY)
        and _backend_supported_on_capability(name, cap)
    )


def resolve_backend(
    name: str = "auto",
    *,
    require_backward: bool = False,
    capability: tuple[int, int] | None | object = ...,
) -> str:
    cap = _device_capability() if capability is ... else capability
    if name == "auto":
        return available_backends(require_backward=require_backward, capability=cap)[0]
    if name not in BACKEND_ORDER:
        raise ValueError(f"unknown attention backend {name!r}; choose auto or {', '.join(BACKEND_ORDER)}")
    if require_backward and name in FORWARD_ONLY:
        raise RuntimeError(f"attention backend {name!r} does not implement backward and cannot be used for training")
    if name not in KERNELS:
        reason = BACKEND_SKIP_REASONS.get(name, "not installed locally")
        raise RuntimeError(f"attention backend {name!r} is unavailable ({reason})")
    if not _backend_supported_on_capability(name, cap):
        raise RuntimeError(
            f"attention backend {name!r} is not supported on SM{cap[0]}{cap[1]}; "
            f"compatible backends: {', '.join(available_backends(require_backward=require_backward, capability=cap))}"
        )
    return name


def default_backend_preference() -> str:
    return os.getenv("JOI_ATTENTION_BACKEND", "auto").strip() or "auto"


backend = resolve_backend(default_backend_preference())


def get_backend() -> str:
    return backend


def set_backend(name: str = "auto", *, require_backward: bool = False) -> str:
    global backend
    backend = resolve_backend(name, require_backward=require_backward)
    return backend


def _preferred_flash_order(capability: tuple[int, int] | None) -> tuple[str, ...]:
    if backend in FLASH_BACKENDS:
        start = FLASH_BACKENDS.index(backend)
        order = FLASH_BACKENDS[start:]
    elif backend == "sdpa":
        return ()
    else:
        order = FLASH_BACKENDS
    return tuple(name for name in order if _backend_supported_on_capability(name, capability))


def kvcache_backend_name(capability: tuple[int, int] | None | object = ...) -> str:
    cap = _device_capability() if capability is ... else capability
    for name in _preferred_flash_order(cap):
        if name in KVCACHE_KERNELS:
            return name
    return "sdpa"


def varlen_backend_name(capability: tuple[int, int] | None | object = ...) -> str:
    cap = _device_capability() if capability is ... else capability
    for name in _preferred_flash_order(cap):
        if name in VARLEN_KERNELS:
            return name
    return "sdpa"


def use_kv_varlen(
    mode: str | None = None,
    *,
    capability: tuple[int, int] | None | object = ...,
) -> bool:
    """Select varlen prefill attention over split-KV decode attention when a Flash varlen kernel is available.

    Controlled by ``JOI_H3_KV_VARLEN=auto|1|0`` (default ``auto``):
      - ``auto``: enabled on RTX 4090 (SM89), Hopper (SM90), and RTX 50-series (SM120)
        whenever a FlashAttention varlen kernel (FA4/FA3/FA2) is active; falls back cleanly
        to ``attention_with_kvcache`` when running on SDPA or if no varlen kernel is installed.
      - ``0`` / ``false`` / ``off``: force legacy ``attention_with_kvcache``.
      - ``1`` / ``true`` / ``on``: force ``attention_varlen`` path.
    """
    raw = os.getenv("JOI_H3_KV_VARLEN", "auto") if mode is None else mode
    val = (raw or "auto").strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    if val != "auto":
        raise ValueError(f"JOI_H3_KV_VARLEN must be 'auto', '0', or '1', got {raw!r}")
    return varlen_backend_name(capability=capability) != "sdpa"


def cast_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # RMSNorm may leave Q/K in FP32. Fused kernels need one low-precision dtype.
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else v.dtype
    return tuple(tensor.to(dtype) for tensor in (q, k, v))


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | BlockMask | None = None,
    scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Q/K/V and output use [batch, heads, sequence, head_dim]."""
    if isinstance(attn_mask, BlockMask):
        q, k, v = cast_qkv(q, k, v)
        return flex_attention(q, k, v, block_mask=attn_mask, scale=scale)

    # Audio VAE runs in FP32 without autocast. Keep its attention output FP32.
    use_sdpa = (
        backend == "sdpa"
        or attn_mask is not None
        or q.device.type != "cuda"
        or (not torch.is_autocast_enabled() and q.dtype == k.dtype == v.dtype == torch.float32)
        or (is_causal and backend in {"sage_attention", "xformers"})
    )
    if use_sdpa:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale, is_causal=is_causal)

    if backend != "sage_attention":
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))

    q, k, v = cast_qkv(q, k, v)
    kernel = KERNELS[backend]
    if backend.startswith("flash_attention_"):
        out = _unwrap_output(kernel(q, k, v, softmax_scale=scale, causal=is_causal))
    elif backend == "sage_attention":
        out = _unwrap_output(kernel(q, k, v, sm_scale=scale))
    else:
        out = _unwrap_output(kernel(q, k, v, scale=scale))
    return out if backend == "sage_attention" else out.transpose(1, 2)


def attention_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """KV-cache attention with FA4 -> FA3 -> FA2 -> SDPA fallback.

    Inputs/outputs follow FlashAttention layout: [batch, seqlen, heads, head_dim].
    """
    cap = _device_capability(q.device)
    if q.device.type == "cuda":
        for name in _preferred_flash_order(cap):
            fn = KVCACHE_KERNELS.get(name)
            if fn is None:
                continue
            return _unwrap_output(
                fn(
                    q,
                    k_cache,
                    v_cache,
                    k=k,
                    v=v,
                    cache_seqlens=cache_seqlens,
                    softmax_scale=softmax_scale,
                    causal=causal,
                )
            )
    # SDPA fallback (supports both static cache_seqlens and CUDA-graph-friendly tensor masks).
    bsz, q_len, _, _ = q.shape
    max_kv = k_cache.shape[1]
    if cache_seqlens is None:
        seqlens = torch.full((bsz,), max_kv, device=q.device, dtype=torch.int64)
    elif isinstance(cache_seqlens, int):
        seqlens = torch.full((bsz,), cache_seqlens, device=q.device, dtype=torch.int64)
    else:
        seqlens = cache_seqlens.to(device=q.device, dtype=torch.int64).reshape(-1)
        if seqlens.numel() == 1 and bsz > 1:
            seqlens = seqlens.expand(bsz)
    if k is not None and v is not None:
        k_len = k.shape[1]
        pos = torch.arange(k_len, device=q.device, dtype=torch.int64)
        for b in range(bsz):
            idx = seqlens[b] + pos
            k_cache[b].index_copy_(0, idx, k[b].to(k_cache.dtype))
            v_cache[b].index_copy_(0, idx, v[b].to(v_cache.dtype))
        total_lens = seqlens + k_len
    else:
        total_lens = seqlens
    kv_pos = torch.arange(max_kv, device=q.device, dtype=torch.int64).unsqueeze(0)
    valid = kv_pos < total_lens.unsqueeze(1)  # [B, max_kv]
    if causal:
        q_pos = (total_lens - q_len).unsqueeze(1) + torch.arange(q_len, device=q.device, dtype=torch.int64).unsqueeze(0)
        mask = valid.unsqueeze(1) & (kv_pos.unsqueeze(1) <= q_pos.unsqueeze(2))
        attn_mask = mask.unsqueeze(1)
    else:
        attn_mask = valid[:, None, None, :]
    q_t, k_t, v_t = cast_qkv(q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2))
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=softmax_scale)
    return out.transpose(1, 2)


def attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Varlen attention with FA4 -> FA3 -> FA2 -> SDPA fallback.

    Inputs/outputs follow FlashAttention varlen layout: [total_tokens, heads, head_dim].
    """
    cap = _device_capability(q.device)
    if q.device.type == "cuda":
        for name in _preferred_flash_order(cap):
            fn = VARLEN_KERNELS.get(name)
            if fn is None:
                continue
            return _unwrap_output(
                fn(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    softmax_scale=softmax_scale,
                    causal=causal,
                )
            )
    # SDPA fallback over variable-length packed sequences.
    num_seqs = int(cu_seqlens_q.numel()) - 1
    if num_seqs == 1:
        q_len = q.shape[0]
        k_cap = k.shape[0]
        k_pos = torch.arange(k_cap, device=q.device, dtype=torch.int64)
        valid = k_pos < cu_seqlens_k[1].to(torch.int64)
        if causal:
            q_pos = torch.arange(q_len, device=q.device, dtype=torch.int64).unsqueeze(1)
            mask = valid.unsqueeze(0) & (k_pos.unsqueeze(0) <= q_pos)
            attn_mask = mask[None, None]
        else:
            attn_mask = valid[None, None, None, :]
        q_t, k_t, v_t = cast_qkv(q.unsqueeze(0).transpose(1, 2), k.unsqueeze(0).transpose(1, 2), v.unsqueeze(0).transpose(1, 2))
        return F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=softmax_scale).transpose(1, 2)[0]
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    outputs = []
    for qs, qe, ks, ke in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:]):
        q_t, k_t, v_t = cast_qkv(
            q[qs:qe].unsqueeze(0).transpose(1, 2),
            k[ks:ke].unsqueeze(0).transpose(1, 2),
            v[ks:ke].unsqueeze(0).transpose(1, 2),
        )
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=softmax_scale, is_causal=causal)
        outputs.append(out.transpose(1, 2)[0])
    return torch.cat(outputs, dim=0)
