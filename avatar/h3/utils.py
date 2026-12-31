# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
"""Shared helpers."""

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
class SplitSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        ctx.length = tensor.shape[0]
        size = dist.get_world_size(group)
        rows = (ctx.length + size - 1) // size
        start = dist.get_rank(group) * rows
        local = tensor[start : start + rows]
        # Copy only the local rows; a contiguous view would retain the full input storage.
        return F.pad(local, (0, 0) * (tensor.ndim - 1) + (0, rows - local.shape[0]))

    @staticmethod
    def backward(ctx, grad):
        size = dist.get_world_size(ctx.group)
        full = grad.new_empty((grad.shape[0] * size, *grad.shape[1:]))
        dist.all_gather_into_tensor(full, grad.contiguous(), group=ctx.group)
        # Replicated embeddings receive one full gradient after the output gather's SUM.
        return full[: ctx.length].div_(size), None


class GatherSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        full = tensor.new_empty((tensor.shape[0] * dist.get_world_size(group), *tensor.shape[1:]))
        dist.all_gather_into_tensor(full, tensor.contiguous(), group=group)
        return full

    @staticmethod
    def backward(ctx, grad):
        local = grad.new_empty((grad.shape[0] // dist.get_world_size(ctx.group), *grad.shape[1:]))
        # DDP/FSDP average parameter gradients over both data and sequence ranks.
        dist.reduce_scatter_tensor(local, grad.contiguous(), group=ctx.group)
        return local, None


class AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        tensor = tensor.contiguous()
        output = torch.empty_like(tensor)
        dist.all_to_all_single(output, tensor, group=group)
        return output

    @staticmethod
    def backward(ctx, grad):
        return AllToAll.apply(grad, ctx.group), None


class SequenceParallel:
    """Sequence layout for one forward; safe to retain during checkpoint recomputation."""

    def __init__(self, group: dist.ProcessGroup | None, length: int):
        self.group = group
        self.length = length
        self.size = dist.get_world_size(group) if group is not None else 1
        self.rows = (length + self.size - 1) // self.size

    def split(self, tensor: torch.Tensor) -> torch.Tensor:
        return SplitSequence.apply(tensor, self.group) if self.size > 1 else tensor

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        return GatherSequence.apply(tensor, self.group)[: self.length] if self.size > 1 else tensor

    def to_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return tensor
        rows, heads, dim = tensor.shape
        tensor = tensor.reshape(rows, self.size, heads // self.size, dim).transpose(0, 1).contiguous()
        tensor = AllToAll.apply(tensor, self.group)
        # Padding exists only for equal-size communication, never inside attention or caches.
        return tensor.flatten(0, 1)[: self.length]

    def to_sequence(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return tensor
        tensor = F.pad(tensor, (0, 0, 0, 0, 0, self.rows * self.size - self.length))
        tensor = tensor.reshape(self.size, self.rows, *tensor.shape[1:]).contiguous()
        tensor = AllToAll.apply(tensor, self.group)
        return tensor.transpose(0, 1).flatten(1, 2)


def to_device(value: Any, device: torch.device | str) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(to_device(item, device) for item in value)
    return value


def prepare_anchors(
    sample: Mapping[str, Any],
    visual_aug: float,
    audio_aug: float,
    *,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    anchors = {}
    for key, strength in (("visual_anchor", visual_aug), ("audio_anchor", audio_aug)):
        if key in sample:
            anchor = sample[key].to(device=device, dtype=torch.float32)
            if strength < 1.0:
                noise = torch.randn(anchor.shape, device=anchor.device, dtype=anchor.dtype, generator=generator)
                anchor = strength * anchor + (1.0 - strength) * noise
            anchors[key] = anchor
    return anchors


def load_safetensors(path: str | Path, key_filter: Callable[[str], bool] | None = None) -> dict[str, torch.Tensor]:
    """Read one safetensors file or shard directory on CPU (parallel across shards)."""
    from concurrent.futures import ThreadPoolExecutor

    path = Path(path)
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"expected a safetensors file, got {path}")
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob("*.safetensors")) or sorted(path.rglob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors found under {path}")
    else:
        raise FileNotFoundError(path)

    def _read_one(file: Path) -> tuple[Path, dict[str, torch.Tensor]]:
        part: dict[str, torch.Tensor] = {}
        with safe_open(file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key_filter is not None and not key_filter(key):
                    continue
                part[key] = handle.get_tensor(key)
        return file, part

    state: dict[str, torch.Tensor] = {}
    if len(files) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(files))) as pool:
            parts = list(pool.map(_read_one, files))
    else:
        parts = [_read_one(files[0])]
    for file, part in parts:
        for key, tensor in part.items():
            if key in state:
                raise ValueError(f"duplicate tensor key {key!r} in {file}")
            state[key] = tensor
    return state


_EMPTY_WEIGHTS_LOCK = threading.Lock()
_EMPTY_WEIGHTS_TLS = threading.local()
_ORIG_REGISTER_PARAMETER = None
_ORIG_REGISTER_BUFFER = None


def _install_empty_weights_hooks() -> None:
    global _ORIG_REGISTER_PARAMETER, _ORIG_REGISTER_BUFFER
    if _ORIG_REGISTER_PARAMETER is not None:
        return
    with _EMPTY_WEIGHTS_LOCK:
        if _ORIG_REGISTER_PARAMETER is not None:
            return
        orig_param = torch.nn.Module.register_parameter
        orig_buffer = torch.nn.Module.register_buffer

        def _tls_register_parameter(self, name, param):
            orig_param(self, name, param)
            if param is not None and getattr(_EMPTY_WEIGHTS_TLS, "param_depth", 0) > 0:
                existing = self._parameters[name]
                if existing is not None and not existing.is_meta:
                    param_cls = type(existing)
                    kwargs = dict(existing.__dict__)
                    kwargs["requires_grad"] = param.requires_grad
                    self._parameters[name] = param_cls(existing.to("meta"), **kwargs)

        def _tls_register_buffer(self, name, tensor, persistent=True):
            orig_buffer(self, name, tensor, persistent=persistent)
            if tensor is not None and getattr(_EMPTY_WEIGHTS_TLS, "buffer_depth", 0) > 0:
                existing = self._buffers[name]
                if existing is not None and not existing.is_meta:
                    self._buffers[name] = existing.to("meta")

        torch.nn.Module.register_parameter = _tls_register_parameter
        torch.nn.Module.register_buffer = _tls_register_buffer
        _ORIG_REGISTER_PARAMETER = orig_param
        _ORIG_REGISTER_BUFFER = orig_buffer


@contextmanager
def empty_weights(*, include_buffers: bool = False):
    """Thread-local empty-weight initialization safe under concurrent model loading."""
    _install_empty_weights_hooks()
    prev_p = getattr(_EMPTY_WEIGHTS_TLS, "param_depth", 0)
    prev_b = getattr(_EMPTY_WEIGHTS_TLS, "buffer_depth", 0)
    _EMPTY_WEIGHTS_TLS.param_depth = prev_p + 1
    if include_buffers:
        _EMPTY_WEIGHTS_TLS.buffer_depth = prev_b + 1
    try:
        yield
    finally:
        _EMPTY_WEIGHTS_TLS.param_depth = prev_p
        _EMPTY_WEIGHTS_TLS.buffer_depth = prev_b


def has_meta_tensors(module: torch.nn.Module) -> bool:
    return any(t.is_meta for t in module.parameters()) or any(t.is_meta for t in module.buffers())
