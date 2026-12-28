"""Automatic high-RAM resident BF16 text encoding, projection fusion and NUMA placement."""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Mapping

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # Allow stdlib-only `bootstrap.py plan` / `/healthz` without torch.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

_GIB = 1024**3
# 50-layer BF16 Qwen3-VL-32B requires ~47-48 GiB resident in RAM (with fused QKV/GateUp).
# Auto-enable only on high-RAM hosts (>= 96 GB kits, reporting ~90-95+ GiB usable) that also
# have >= 60 GiB currently available (respecting Linux cgroup caps), leaving safe OS/CUDA headroom.
AUTO_RESIDENT_MIN_TOTAL_GIB = 90.0
AUTO_RESIDENT_MIN_AVAIL_GIB = 60.0


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="ascii").strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        return val if val > 0 else None
    except (OSError, ValueError):
        return None


def _clamp_cgroup_memory(host_total: int, host_avail: int) -> tuple[int, int]:
    """Clamp host RAM by active Linux cgroup v2/v1 memory limits when inside a container."""
    # cgroup v2
    cg2_max = _read_int_file(Path("/sys/fs/cgroup/memory.max"))
    if cg2_max is not None and cg2_max < host_total:
        total = min(host_total, cg2_max)
        cg2_cur = _read_int_file(Path("/sys/fs/cgroup/memory.current"))
        avail = min(host_avail, max(0, cg2_max - cg2_cur)) if cg2_cur is not None else min(host_avail, total)
        return total, avail
    # cgroup v1
    cg1_max = _read_int_file(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    if cg1_max is not None and cg1_max < host_total:
        total = min(host_total, cg1_max)
        cg1_cur = _read_int_file(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
        avail = min(host_avail, max(0, cg1_max - cg1_cur)) if cg1_cur is not None else min(host_avail, total)
        return total, avail
    return host_total, host_avail


def detect_host_memory() -> tuple[int | None, int | None]:
    """Return ``(total_bytes, available_bytes)`` for the current host/container without requiring torch."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
        except Exception:
            pass
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
                    if ":" not in line:
                        continue
                    key, rest = line.split(":", 1)
                    parts = rest.strip().split()
                    if parts and parts[0].isdigit():
                        vals[key] = int(parts[0]) * 1024
                if "MemTotal" in vals:
                    total = vals["MemTotal"]
                    if "MemAvailable" in vals:
                        avail = vals["MemAvailable"]
                    else:
                        avail = vals.get("MemFree", 0) + vals.get("Buffers", 0) + vals.get("Cached", 0)
                    return _clamp_cgroup_memory(total, avail)
            except OSError:
                pass
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        return None, None


def should_auto_resident(total_bytes: int | None, available_bytes: int | None) -> bool:
    """Return True when the host/container has enough total & free RAM for ~48 GiB resident BF16 Qwen."""
    if total_bytes is None or available_bytes is None:
        return False
    return (
        total_bytes >= int(AUTO_RESIDENT_MIN_TOTAL_GIB * _GIB)
        and available_bytes >= int(AUTO_RESIDENT_MIN_AVAIL_GIB * _GIB)
    )


def _env_tristate(source: Mapping[str, str], name: str, default: str = "auto") -> str:
    raw = source.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val == "auto":
        return "auto"
    if val in ("1", "true", "yes", "on"):
        return "on"
    if val in ("0", "false", "no", "off"):
        return "off"
    raise ValueError(f"{name} must be 'auto', '0', or '1', got {raw!r}")


def _env_bool(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = source.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (0/1/true/false), got {raw!r}")


def _cpu_list(value):
    cpus = set()
    for entry in value.strip().split(","):
        bounds = entry.split("-")
        cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return cpus


def _bind_node(node):
    root = Path("/sys/devices/system")
    allowed = os.sched_getaffinity(0)
    local = _cpu_list((root / "node" / f"node{node}" / "cpulist").read_text()) & allowed
    selected, seen = set(), set()
    for cpu in sorted(local):
        if cpu in seen:
            continue
        siblings = root / "cpu" / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        seen.update(_cpu_list(siblings.read_text()) if siblings.exists() else {cpu})
        selected.add(cpu)
    if not selected:
        raise ValueError("Requested NUMA node has no allowed physical CPUs")
    os.sched_setaffinity(0, selected)
    library = ctypes.CDLL("libnuma.so.1", use_errno=True)
    bind = library.set_mempolicy
    bind.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong)
    bind.restype = ctypes.c_int
    width = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * (node // width + 1))()
    mask[node // width] = 1 << (node % width)
    if bind(2, mask, len(mask) * width):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def resolve_qwen_cpu_plan(
    env: Mapping[str, str] | None = None,
    *,
    memory_bytes: tuple[int | None, int | None] | None = None,
) -> dict[str, Any]:
    """Resolve Qwen CPU resident/fusion settings as a JSON-serializable dict (works without torch)."""
    source = os.environ if env is None else env
    mode = _env_tristate(source, "JOI_QWEN_RESIDENT", "auto")
    total_b, avail_b = detect_host_memory() if memory_bytes is None else memory_bytes
    if mode == "on":
        resident = True
    elif mode == "off":
        resident = False
    else:
        resident = should_auto_resident(total_b, avail_b)
    fused = _env_bool(source, "JOI_QWEN_FUSED", resident)
    probe = getattr(getattr(torch, "cpu", None), "_is_avx512_bf16_supported", None) if torch is not None else None
    fast_bf16 = bool(probe is not None and probe())
    raw_dtype = (source.get("JOI_QWEN_CPU_DTYPE") or "").strip().lower()
    dtype_name = raw_dtype if raw_dtype else ("bf16" if resident or fast_bf16 else "fp32")
    if dtype_name not in ("bf16", "fp32"):
        raise ValueError(f"JOI_QWEN_CPU_DTYPE must be 'bf16' or 'fp32', got {dtype_name!r}")
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    raw_threads = (source.get("JOI_QWEN_THREADS") or "").strip()
    default_threads = 32 if resident else 8
    threads = min(allowed, max(1, int(raw_threads) if raw_threads else default_threads))
    raw_node = (source.get("JOI_QWEN_NUMA_NODE") or "").strip()
    numa_node = None if (not raw_node or raw_node.lower() in ("none", "off", "auto")) else int(raw_node)
    return {
        "resident": resident,
        "resident_mode": mode,
        "fused": fused,
        "dtype": dtype_name,
        "threads": threads,
        "numa_node": numa_node,
        "total_ram_gib": round(total_b / _GIB, 2) if total_b is not None else None,
        "available_ram_gib": round(avail_b / _GIB, 2) if avail_b is not None else None,
        "auto_min_total_gib": AUTO_RESIDENT_MIN_TOTAL_GIB,
        "auto_min_avail_gib": AUTO_RESIDENT_MIN_AVAIL_GIB,
    }


@dataclass(frozen=True)
class PromptCPUConfig:
    resident: bool
    fused: bool
    threads: int
    numa_node: int | None
    dtype: Any
    resident_mode: str = "auto"
    total_ram_gib: float | None = None
    available_ram_gib: float | None = None

    @classmethod
    def from_environment(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        memory_bytes: tuple[int | None, int | None] | None = None,
    ):
        plan = resolve_qwen_cpu_plan(env, memory_bytes=memory_bytes)
        if torch is None:
            dtype: Any = plan["dtype"]
        else:
            dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[plan["dtype"]]
        return cls(
            resident=plan["resident"],
            fused=plan["fused"],
            threads=plan["threads"],
            numa_node=plan["numa_node"],
            dtype=dtype,
            resident_mode=plan["resident_mode"],
            total_ram_gib=plan["total_ram_gib"],
            available_ram_gib=plan["available_ram_gib"],
        )

    def to_dict(self) -> dict[str, Any]:
        dtype_name = (
            "bf16"
            if (torch is not None and self.dtype == torch.bfloat16) or self.dtype == "bf16"
            else "fp32"
        )
        return {
            "resident": self.resident,
            "resident_mode": self.resident_mode,
            "fused": self.fused,
            "dtype": dtype_name,
            "threads": self.threads,
            "numa_node": self.numa_node,
            "total_ram_gib": self.total_ram_gib,
            "available_ram_gib": self.available_ram_gib,
            "auto_min_total_gib": AUTO_RESIDENT_MIN_TOTAL_GIB,
            "auto_min_avail_gib": AUTO_RESIDENT_MIN_AVAIL_GIB,
        }

    def initialize(self):
        if self.numa_node is not None:
            try:
                _bind_node(self.numa_node)
            except (OSError, ValueError, AttributeError) as error:
                log.warning("NUMA placement unavailable: %s", error)
        allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else self.threads
        effective_threads = min(self.threads, allowed)
        if torch is not None:
            torch.set_num_threads(effective_threads)
        log.info(
            "Qwen CPU encoder: resident=%s (mode=%s, ram_total=%sGiB, ram_avail=%sGiB) "
            "fused=%s dtype=%s threads=%d numa=%s",
            self.resident,
            self.resident_mode,
            self.total_ram_gib,
            self.available_ram_gib,
            self.fused,
            self.dtype,
            effective_threads,
            self.numa_node,
        )


def _join(layers):
    sizes = tuple(layer.weight.shape[0] for layer in layers)
    weight = torch.cat([layer.weight.detach() for layer in layers])
    for layer, part in zip(layers, weight.split(sizes), strict=True):
        layer.weight = nn.Parameter(part, requires_grad=False)
    return weight, sizes


@dataclass(frozen=True)
class FusedWeights:
    qkv: Any
    qkv_sizes: tuple[int, ...]
    gate_up: Any


def fuse_layer(layer):
    with torch.no_grad():
        attn, mlp = layer.self_attn, layer.mlp
        qkv, sizes = _join((attn.q_proj, attn.k_proj, attn.v_proj))
        gate_up, _ = _join((mlp.gate_proj, mlp.up_proj))
        layer.prompt_weights = FusedWeights(qkv, sizes, gate_up)
