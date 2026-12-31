"""Automatic high-RAM resident BF16/W4A16/oneDNN-VNNI text encoding, projection fusion and NUMA TP=2."""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any, Mapping

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:  # Allow stdlib-only `bootstrap.py plan` / `/healthz` without torch.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

_GIB = 1024**3
AUTO_RESIDENT_MIN_TOTAL_GIB = 90.0
AUTO_RESIDENT_MIN_AVAIL_GIB = 60.0
AUTO_RESIDENT_VNNI_BF16_MIN_TOTAL_GIB = 56.0
AUTO_RESIDENT_VNNI_BF16_MIN_AVAIL_GIB = 48.0
AUTO_RESIDENT_VNNI_INT4_MIN_TOTAL_GIB = 36.0
AUTO_RESIDENT_VNNI_INT4_MIN_AVAIL_GIB = 26.0
AUTO_RESIDENT_INT4_MIN_TOTAL_GIB = 28.0
AUTO_RESIDENT_INT4_MIN_AVAIL_GIB = 18.0
_VALID_INT4_GROUPS = (32, 64, 128, 256)
_INT4_CACHE_SCHEMA = "joi-qwen-cpu-int4-v1"
_VNNI_CACHE_SCHEMA = "joi-qwen-cpu-vnni-v1"
_VALID_QUANTS = ("bf16", "int4", "vnni_int4", "vnni_bf16")
_QUANT_ALIASES = {
    "w4a16": "int4",
    "int4pack": "int4",
    "vnni": "vnni_int4",
    "u8_w4down": "vnni_int4",
    "u8_int4": "vnni_int4",
    "u8_bf16down": "vnni_bf16",
    "u8_bf16": "vnni_bf16",
    "vnni_lossless": "vnni_bf16",
}
_ONEDNN_U8S8_OK: bool | None = None
_DEFAULT_MAX_THREADS = 48
_MPOL_BIND = 2
_MPOL_INTERLEAVE = 3
_VALID_CPU_KERNELS = ("auto", "amd_zen3", "aten")


def int4_cpu_available() -> bool:
    if torch is None:
        return False
    return bool(
        hasattr(torch.ops.aten, "_weight_int4pack_mm_for_cpu")
        and hasattr(torch.ops.aten, "_convert_weight_to_int4pack_for_cpu")
    )


def _cpu_has_avx512_vnni() -> bool:
    """Check /proc/cpuinfo for avx512_vnni / avx512_bf16 / amx_bf16 so AVX2-only AMD Zen2/Zen3 stays on int4."""
    if sys.platform != "linux":
        return True
    p = Path("/proc/cpuinfo")
    if not p.is_file():
        return True
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags"):
                flags = set(line.split(":", 1)[1].lower().split())
                return bool("avx512_vnni" in flags or "avx512_bf16" in flags or "amx_bf16" in flags)
    except OSError:
        pass
    return True


def onednn_u8s8_cpu_available() -> bool:
    """Probe whether PyTorch oneDNN u8s8 AVX-512 VNNI qlinear ops work on this CPU."""
    global _ONEDNN_U8S8_OK
    if torch is None:
        return False
    if _ONEDNN_U8S8_OK is not None:
        return _ONEDNN_U8S8_OK
    if not _cpu_has_avx512_vnni():
        _ONEDNN_U8S8_OK = False
        return False
    try:
        onednn = getattr(torch.ops, "onednn", None)
        if onednn is None or not hasattr(onednn, "qlinear_prepack") or not hasattr(onednn, "qlinear_pointwise"):
            _ONEDNN_U8S8_OK = False
            return False
        w_int8 = torch.ones((16, 16), dtype=torch.int8)
        wp = torch.ops.onednn.qlinear_prepack(w_int8, None)
        ws = torch.ones((16,), dtype=torch.float32)
        wz = torch.zeros((16,), dtype=torch.int32)
        xq = torch.full((2, 16), 128, dtype=torch.uint8)
        out = torch.ops.onednn.qlinear_pointwise.default(
            xq, 0.01, 128, wp, ws, wz, None, 1.0, 0, torch.bfloat16, "none", [], ""
        )
        _ONEDNN_U8S8_OK = bool(out.shape == (2, 16) and out.dtype == torch.bfloat16 and torch.isfinite(out).all())
    except Exception:
        log.debug("oneDNN u8s8 CPU probe failed; disabling VNNI path", exc_info=True)
        _ONEDNN_U8S8_OK = False
    return _ONEDNN_U8S8_OK


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="ascii").strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        return val if val > 0 else None
    except (OSError, ValueError):
        return None


def cgroup_cpu_quota() -> int | None:
    """Return effective integer CPU quota from Linux cgroup v2/v1, or None if unlimited."""
    if sys.platform != "linux":
        return None
    cg2 = Path("/sys/fs/cgroup/cpu.max")
    if cg2.is_file():
        try:
            parts = cg2.read_text(encoding="ascii").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(math.floor(quota / period)))
        except (OSError, ValueError):
            pass
    quota = _read_int_file(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period = _read_int_file(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    if quota is not None and period is not None and quota > 0 and period > 0:
        return max(1, int(math.floor(quota / period)))
    return None


def _cgroup_cpuset() -> set[int] | None:
    for p in (
        Path("/sys/fs/cgroup/cpuset.cpus.effective"),
        Path("/sys/fs/cgroup/cpuset/cpuset.cpus"),
    ):
        if p.is_file():
            try:
                text = p.read_text(encoding="ascii").strip()
                if text:
                    cpus = _cpu_list(text)
                    if cpus:
                        return cpus
            except (OSError, ValueError):
                pass
    return None


def _allowed_cpus() -> set[int]:
    aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    cg = _cgroup_cpuset()
    if cg is not None and len(cg) > len(aff) and len(aff) <= 4:
        return cg
    return aff


def effective_cpu_count() -> int:
    allowed = len(_allowed_cpus())
    quota = cgroup_cpu_quota()
    return min(allowed, quota) if quota is not None else allowed


def _read_cgroup_stat_field(path: Path, *keys: str) -> int:
    if not path.is_file():
        return 0
    try:
        stats: dict[str, int] = {}
        for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                stats[parts[0]] = int(parts[1])
        for key in keys:
            if key in stats:
                return stats[key]
    except OSError:
        pass
    return 0


def _clamp_cgroup_memory(host_total: int, host_avail: int) -> tuple[int, int]:
    """Clamp host RAM by active Linux cgroup v2/v1 working-set limits (excluding reclaimable page cache)."""
    cg2_max = _read_int_file(Path("/sys/fs/cgroup/memory.max"))
    if cg2_max is not None and cg2_max < host_total:
        total = min(host_total, cg2_max)
        cg2_cur = _read_int_file(Path("/sys/fs/cgroup/memory.current"))
        if cg2_cur is not None:
            reclaimable = _read_cgroup_stat_field(Path("/sys/fs/cgroup/memory.stat"), "inactive_file", "file")
            working_set = max(0, cg2_cur - reclaimable)
            avail = min(host_avail, max(0, cg2_max - working_set))
        else:
            avail = min(host_avail, total)
        return total, avail
    cg1_max = _read_int_file(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    if cg1_max is not None and cg1_max < host_total:
        total = min(host_total, cg1_max)
        cg1_cur = _read_int_file(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
        if cg1_cur is not None:
            reclaimable = _read_cgroup_stat_field(
                Path("/sys/fs/cgroup/memory/memory.stat"),
                "total_inactive_file",
                "inactive_file",
            )
            working_set = max(0, cg1_cur - reclaimable)
            avail = min(host_avail, max(0, cg1_max - working_set))
        else:
            avail = min(host_avail, total)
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


def _auto_ram_thresholds(quant: str) -> tuple[float, float]:
    if quant == "int4":
        return AUTO_RESIDENT_INT4_MIN_TOTAL_GIB, AUTO_RESIDENT_INT4_MIN_AVAIL_GIB
    if quant == "vnni_int4":
        return AUTO_RESIDENT_VNNI_INT4_MIN_TOTAL_GIB, AUTO_RESIDENT_VNNI_INT4_MIN_AVAIL_GIB
    if quant == "vnni_bf16":
        return AUTO_RESIDENT_VNNI_BF16_MIN_TOTAL_GIB, AUTO_RESIDENT_VNNI_BF16_MIN_AVAIL_GIB
    return AUTO_RESIDENT_MIN_TOTAL_GIB, AUTO_RESIDENT_MIN_AVAIL_GIB


def should_auto_resident(total_bytes: int | None, available_bytes: int | None, *, quant: str = "bf16") -> bool:
    """Return True when the host/container has enough total & free RAM for resident CPU Qwen."""
    if total_bytes is None or available_bytes is None:
        return False
    min_total, min_avail = _auto_ram_thresholds(quant)
    return (
        total_bytes >= int(min_total * _GIB)
        and available_bytes >= int(min_avail * _GIB)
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


def _cpu_list(value: str) -> set[int]:
    cpus: set[int] = set()
    for entry in value.strip().split(","):
        entry = entry.strip()
        if not entry:
            continue
        bounds = entry.split("-")
        cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return cpus


def _dedup_physical_cpus(cpus: set[int], sys_root: Path = Path("/sys/devices/system")) -> tuple[int, ...]:
    """Keep one logical CPU per physical core (filtering out SMT hyperthread siblings)."""
    selected: list[int] = []
    seen: set[int] = set()
    for cpu in sorted(cpus):
        if cpu in seen:
            continue
        siblings = sys_root / "cpu" / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        try:
            seen.update(_cpu_list(siblings.read_text()) if siblings.exists() else {cpu})
        except OSError:
            seen.add(cpu)
        selected.append(cpu)
    return tuple(selected)


def _physical_cpus(node: int, sys_root: Path = Path("/sys/devices/system")) -> set[int]:
    allowed = _allowed_cpus()
    local = _cpu_list((sys_root / "node" / f"node{node}" / "cpulist").read_text()) & allowed
    return set(_dedup_physical_cpus(local, sys_root=sys_root))


def _read_cpuinfo_vendor_and_isa(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> tuple[str, str, frozenset[str]]:
    vendor = "other"
    flags: set[str] = set()
    if sys.platform == "linux" or cpuinfo_path != Path("/proc/cpuinfo"):
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    if vendor != "other" or flags:
                        break
                    continue
                if ":" not in line:
                    continue
                key, val = line.split(":", 1)
                key = key.strip().lower()
                val = val.strip()
                if key == "vendor_id":
                    if "intel" in val.lower():
                        vendor = "intel"
                    elif "amd" in val.lower():
                        vendor = "amd"
                elif key == "flags":
                    flags = set(val.lower().split())
                    break
        except OSError:
            pass
    else:
        proc = (platform.processor() or "").lower()
        if "intel" in proc:
            vendor = "intel"
        elif "amd" in proc:
            vendor = "amd"
    if "amx_bf16" in flags:
        isa_tier = "amx"
    elif "avx512_bf16" in flags:
        isa_tier = "avx512_bf16"
    elif {"avx512bw", "avx512vl", "avx512dq"} <= flags:
        isa_tier = "avx512"
    elif "avx2" in flags:
        isa_tier = "avx2"
    else:
        isa_tier = "generic"
    return vendor, isa_tier, frozenset(flags)


@dataclass(frozen=True)
class SocketInfo:
    socket_id: int
    numa_nodes: tuple[int, ...]
    physical_cpus: tuple[int, ...]


@dataclass(frozen=True)
class CpuTopology:
    vendor: str
    isa_tier: str
    sockets: tuple[SocketInfo, ...]
    node_to_socket: dict[int, int]
    node_physical_cpus: dict[int, tuple[int, ...]]
    all_physical_cpus: tuple[int, ...]
    all_numa_nodes: tuple[int, ...]
    flags: frozenset[str] = frozenset()
    arch: str = "x86_64"
    has_avx512_vnni: bool | None = None

    @property
    def supports_avx512_vnni(self) -> bool:
        if self.has_avx512_vnni is not None:
            return self.has_avx512_vnni
        if sys.platform != "linux" and not self.flags:
            return True
        return bool(
            "avx512_vnni" in self.flags
            or "avx512_bf16" in self.flags
            or "amx_bf16" in self.flags
            or self.isa_tier in ("amx", "avx512_bf16")
        )

    @property
    def total_physical_cores(self) -> int:
        return len(self.all_physical_cpus)

    def socket_by_id(self, socket_id: int) -> SocketInfo | None:
        for sock in self.sockets:
            if sock.socket_id == socket_id:
                return sock
        return None


def amd_kernel_cpu_supported(topo: CpuTopology) -> tuple[bool, str]:
    """Verify OS, architecture, and ISA flags required by zen3_w4a16.cpp to prevent SIGILL."""
    if sys.platform != "linux":
        return False, f"unsupported OS {sys.platform!r} (requires Linux)"
    arch = (topo.arch or "").lower()
    if arch not in ("x86_64", "amd64"):
        return False, f"unsupported CPU arch {arch!r} (requires x86_64)"
    required = ("avx2", "fma", "f16c")
    missing = [f for f in required if f not in topo.flags]
    if missing:
        return False, f"missing required CPU ISA flags: {', '.join(missing)}"
    return True, "ok"


def detect_cpu_topology(
    *,
    sys_root: Path = Path("/sys/devices/system"),
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    allowed_cpus: set[int] | None = None,
    arch: str | None = None,
) -> CpuTopology:
    """Detect CPU vendor, ISA tier, sockets (physical_package_id), NUMA nodes, and physical cores."""
    vendor, isa_tier, flags = _read_cpuinfo_vendor_and_isa(cpuinfo_path)
    resolved_arch = (arch if arch is not None else platform.machine()).lower() or "unknown"
    allowed = _allowed_cpus() if allowed_cpus is None else set(allowed_cpus)
    if sys.platform != "linux" and sys_root == Path("/sys/devices/system"):
        all_phys = tuple(sorted(allowed))
        return CpuTopology(
            vendor=vendor,
            isa_tier=isa_tier,
            sockets=(SocketInfo(socket_id=0, numa_nodes=(), physical_cpus=all_phys),),
            node_to_socket={},
            node_physical_cpus={},
            all_physical_cpus=all_phys,
            all_numa_nodes=(),
            flags=flags,
            arch=resolved_arch,
        )

    all_phys = _dedup_physical_cpus(allowed, sys_root=sys_root)
    node_root = sys_root / "node"
    node_phys: dict[int, tuple[int, ...]] = {}
    if node_root.is_dir():
        for entry in sorted(node_root.iterdir(), key=lambda p: p.name):
            name = entry.name
            if not (name.startswith("node") and name[4:].isdigit()):
                continue
            nid = int(name[4:])
            cpulist_file = entry / "cpulist"
            if not cpulist_file.is_file():
                continue
            try:
                local = _cpu_list(cpulist_file.read_text()) & allowed
            except OSError:
                continue
            if local:
                node_phys[nid] = _dedup_physical_cpus(local, sys_root=sys_root)

    def _pkg_id(cpu: int) -> int:
        pkg_file = sys_root / "cpu" / f"cpu{cpu}" / "topology" / "physical_package_id"
        try:
            val = int(pkg_file.read_text().strip())
            return val if val >= 0 else 0
        except (OSError, ValueError):
            return 0

    sock_cpus: dict[int, list[int]] = {}
    for cpu in all_phys:
        sock_cpus.setdefault(_pkg_id(cpu), []).append(cpu)

    sock_nodes: dict[int, list[int]] = {sid: [] for sid in sock_cpus}
    node_to_socket: dict[int, int] = {}
    for nid in sorted(node_phys):
        cpus_n = node_phys[nid]
        if not cpus_n:
            continue
        sid = _pkg_id(cpus_n[0])
        node_to_socket[nid] = sid
        sock_nodes.setdefault(sid, []).append(nid)

    sockets = tuple(
        SocketInfo(
            socket_id=sid,
            numa_nodes=tuple(sorted(sock_nodes.get(sid, ()))),
            physical_cpus=tuple(sorted(sock_cpus.get(sid, ()))),
        )
        for sid in sorted(sock_cpus)
    )
    if not sockets:
        sockets = (SocketInfo(socket_id=0, numa_nodes=(), physical_cpus=all_phys),)
    return CpuTopology(
        vendor=vendor,
        isa_tier=isa_tier,
        sockets=sockets,
        node_to_socket=node_to_socket,
        node_physical_cpus=node_phys,
        all_physical_cpus=all_phys,
        all_numa_nodes=tuple(sorted(node_phys)),
        flags=flags,
        arch=resolved_arch,
    )


@lru_cache(maxsize=1)
def _cached_host_topology() -> CpuTopology:
    return detect_cpu_topology()


def detect_visible_gpu_numa_nodes(
    *,
    dev_root: Path = Path("/dev"),
    proc_nvidia_gpus: Path = Path("/proc/driver/nvidia/gpus"),
    pci_devices_root: Path = Path("/sys/bus/pci/devices"),
) -> tuple[int, ...]:
    """Detect NUMA nodes of container-visible NVIDIA GPUs without initializing CUDA."""
    if sys.platform != "linux" or not proc_nvidia_gpus.is_dir():
        return ()
    visible_minors: set[int] = set()
    try:
        for p in dev_root.glob("nvidia[0-9]*"):
            suffix = p.name[6:]
            if suffix.isdigit():
                visible_minors.add(int(suffix))
    except OSError:
        return ()
    if not visible_minors:
        return ()
    nodes: set[int] = set()
    try:
        for info in sorted(proc_nvidia_gpus.glob("*/information")):
            minor: int | None = None
            for line in info.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("Device Minor:"):
                    try:
                        minor = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        minor = None
                    break
            if minor is None or minor not in visible_minors:
                continue
            bus = info.parent.name
            nn_file = pci_devices_root / bus / "numa_node"
            if nn_file.is_file():
                try:
                    nid = int(nn_file.read_text().strip())
                    if nid >= 0:
                        nodes.add(nid)
                except (OSError, ValueError):
                    pass
    except OSError:
        return ()
    return tuple(sorted(nodes))


def detect_numa_nodes(*, min_physical_cpus: int = 8) -> list[int]:
    if sys.platform != "linux":
        return []
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return []
    nodes: list[int] = []
    for child in sorted(node_root.iterdir()):
        if not child.name.startswith("node") or not child.name[4:].isdigit():
            continue
        idx = int(child.name[4:])
        try:
            if len(_physical_cpus(idx)) >= min_physical_cpus:
                nodes.append(idx)
        except OSError:
            continue
    return nodes


def _apply_memory_policy(nodes: tuple[int, ...], mode: str) -> None:
    if sys.platform != "linux" or not nodes or mode == "none":
        return
    if mode == "bind":
        mpol = _MPOL_BIND
    elif mode == "interleave":
        mpol = _MPOL_INTERLEAVE
    else:
        raise ValueError(f"Unsupported memory policy mode: {mode!r}")
    library = ctypes.CDLL("libnuma.so.1", use_errno=True)
    set_policy = library.set_mempolicy
    set_policy.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong)
    set_policy.restype = ctypes.c_int
    width = 8 * ctypes.sizeof(ctypes.c_ulong)
    max_node = max(nodes)
    mask = (ctypes.c_ulong * (max_node // width + 1))()
    for node in nodes:
        mask[node // width] |= 1 << (node % width)
    if set_policy(mpol, mask, len(mask) * width) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def bind_current_thread_to_socket(
    cpus: tuple[int, ...] | set[int],
    numa_nodes: tuple[int, ...],
) -> None:
    """Pin calling thread to a socket's physical CPUs and NUMA memory policy (bind or interleave)."""
    if sys.platform != "linux":
        return
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
    if numa_nodes:
        mode = "bind" if len(numa_nodes) == 1 else "interleave"
        _apply_memory_policy(tuple(numa_nodes), mode)


def bind_current_thread_to_numa(node: int) -> set[int]:
    selected = _physical_cpus(node)
    if not selected:
        raise ValueError("Requested NUMA node has no allowed physical CPUs")
    os.sched_setaffinity(0, selected)
    _apply_memory_policy((int(node),), "bind")
    return selected


def _bind_node(node: int) -> None:
    bind_current_thread_to_numa(node)


def _select_socket_placement(sock: SocketInfo) -> tuple[str, tuple[int, ...], tuple[int, ...], str, int | None]:
    nodes = sock.numa_nodes
    if len(nodes) == 1:
        mem_policy, single_node = "bind", nodes[0]
    elif len(nodes) > 1:
        mem_policy, single_node = "interleave", None
    else:
        mem_policy, single_node = "none", None
    return f"socket:{sock.socket_id}", sock.physical_cpus, nodes, mem_policy, single_node


def _select_interleave_placement(
    topo: CpuTopology,
) -> tuple[str, tuple[int, ...], tuple[int, ...], str, int | None]:
    nodes = topo.all_numa_nodes
    if len(nodes) > 1:
        mem_policy, single_node = "interleave", None
    elif len(nodes) == 1:
        mem_policy, single_node = "bind", nodes[0]
    else:
        mem_policy, single_node = "none", None
    return "interleave", topo.all_physical_cpus, nodes, mem_policy, single_node


def _resolve_placement(
    topo: CpuTopology,
    *,
    policy_raw: str,
    raw_node: str,
    raw_socket: str,
    isolate_gpu: bool,
    gpu_numa_nodes: tuple[int, ...],
) -> tuple[str, tuple[int, ...], tuple[int, ...], str, int | None]:
    pol = policy_raw.strip().lower() or "auto"
    node_str = raw_node.strip().lower()
    sock_str = raw_socket.strip().lower()

    if pol in ("none", "off") or (pol == "auto" and node_str in ("none", "off")):
        return "none", (), (), "none", None

    if pol.startswith("node:") or (pol == "auto" and node_str and node_str != "auto"):
        target = pol.split(":", 1)[1] if pol.startswith("node:") else node_str
        try:
            nid = int(target)
        except ValueError:
            log.warning("Invalid Qwen NUMA node %r; falling back to auto placement", target)
        else:
            if topo.node_physical_cpus and nid not in topo.node_physical_cpus:
                log.warning(
                    "Requested Qwen NUMA node %d not available on this host (available=%s); falling back to auto",
                    nid, ",".join(map(str, topo.all_numa_nodes)),
                )
            else:
                cpus = topo.node_physical_cpus.get(nid, ())
                return f"node:{nid}", cpus, (nid,), "bind", nid

    if pol.startswith("socket:") or (pol == "auto" and sock_str and sock_str not in ("none", "off", "auto")):
        target = pol.split(":", 1)[1] if pol.startswith("socket:") else sock_str
        try:
            req = int(target)
        except ValueError:
            log.warning("Invalid Qwen socket %r; falling back to auto placement", target)
        else:
            sock = topo.socket_by_id(req) or topo.sockets[req % len(topo.sockets)]
            return _select_socket_placement(sock)

    if pol in ("interleave", "all_physical", "all"):
        return _select_interleave_placement(topo)

    if isolate_gpu and len(topo.sockets) > 1 and gpu_numa_nodes:
        gpu_sockets = {topo.node_to_socket[n] for n in gpu_numa_nodes if n in topo.node_to_socket}
        free_sockets = [s for s in topo.sockets if s.socket_id not in gpu_sockets and s.physical_cpus]
        if free_sockets:
            return _select_socket_placement(free_sockets[0])

    if len(topo.sockets) == 1:
        return _select_socket_placement(topo.sockets[0])

    sock0 = topo.sockets[0]
    if (
        len(sock0.numa_nodes) == 1
        and len(sock0.physical_cpus) >= 32
        and topo.isa_tier in ("amx", "avx512_bf16", "avx512")
    ):
        return _select_socket_placement(sock0)
    return _select_interleave_placement(topo)


def resolve_qwen_cpu_plan(
    env: Mapping[str, str] | None = None,
    *,
    memory_bytes: tuple[int | None, int | None] | None = None,
    topology: CpuTopology | None = None,
    gpu_numa_nodes: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Resolve Qwen CPU resident/fusion/quant/kernel/topology/TP=2 settings as a JSON-serializable dict."""
    source = os.environ if env is None else env
    topo = topology if topology is not None else _cached_host_topology()
    has_vnni_isa = topo.supports_avx512_vnni

    raw_quant = (source.get("JOI_QWEN_CPU_QUANT") or source.get("H3_QWEN_CPU_QUANT") or "").strip().lower()
    quant_mode = _QUANT_ALIASES.get(raw_quant or "auto", raw_quant or "auto")
    if quant_mode not in ("auto",) + _VALID_QUANTS:
        raise ValueError(f"JOI_QWEN_CPU_QUANT must be one of ('auto',) + {_VALID_QUANTS}, got {raw_quant!r}")
    if quant_mode in ("vnni_bf16", "vnni_int4") and torch is not None and not (has_vnni_isa and onednn_u8s8_cpu_available()):
        fallback = "int4" if int4_cpu_available() else "bf16"
        log.warning("JOI_QWEN_CPU_QUANT=%s requested but oneDNN u8s8 unavailable; falling back to %s", quant_mode, fallback)
        quant_mode = fallback
    if quant_mode == "vnni_int4" and torch is not None and not int4_cpu_available():
        quant_mode = "vnni_bf16"
    if quant_mode == "int4" and torch is not None and not int4_cpu_available() and not (topo.vendor == "amd" and amd_kernel_cpu_supported(topo)[0]):
        log.warning("JOI_QWEN_CPU_QUANT=int4 requested but ATen CPU int4pack op is unavailable; falling back to bf16")
        quant_mode = "bf16"

    raw_gs = (source.get("JOI_QWEN_INT4_GROUP_SIZE") or source.get("H3_QWEN_INT4_GROUP_SIZE") or "128").strip()
    int4_group_size = int(raw_gs)
    if int4_group_size not in _VALID_INT4_GROUPS:
        raise ValueError(f"JOI_QWEN_INT4_GROUP_SIZE must be one of {_VALID_INT4_GROUPS}, got {int4_group_size}")

    int4_cache_dir = (source.get("JOI_QWEN_INT4_CACHE_DIR") or source.get("H3_QWEN_INT4_CACHE_DIR") or "").strip()
    vnni_cache_dir = (source.get("JOI_QWEN_VNNI_CACHE_DIR") or source.get("H3_QWEN_VNNI_CACHE_DIR") or "").strip()
    cond_root = (source.get("JOI_CONDITION_CACHE") or "").strip()
    if not int4_cache_dir:
        if cond_root and cond_root.lower() != "off":
            int4_cache_dir = str(Path(cond_root) / "qwen-cpu-int4")
        elif cond_root.lower() != "off":
            int4_cache_dir = str(Path(__file__).resolve().parents[2] / ".cache" / "conditioning" / "qwen-cpu-int4")
    if not vnni_cache_dir:
        if cond_root and cond_root.lower() != "off":
            vnni_cache_dir = str(Path(cond_root) / "qwen-cpu-vnni")
        elif int4_cache_dir:
            vnni_cache_dir = str(Path(int4_cache_dir).with_name("qwen-cpu-vnni"))
        elif cond_root.lower() != "off":
            vnni_cache_dir = str(Path(__file__).resolve().parents[2] / ".cache" / "conditioning" / "qwen-cpu-vnni")

    mode = _env_tristate(source, "JOI_QWEN_RESIDENT", "auto")
    total_b, avail_b = detect_host_memory() if memory_bytes is None else memory_bytes
    if mode == "on":
        resident = True
    elif mode == "off":
        resident = False
    else:
        probe_q = quant_mode if quant_mode != "auto" else "bf16"
        resident = should_auto_resident(total_b, avail_b, quant=probe_q)

    amd_hw_ok, _amd_reason = amd_kernel_cpu_supported(topo)
    if quant_mode == "auto":
        if resident and has_vnni_isa and onednn_u8s8_cpu_available():
            if avail_b is None or avail_b >= int(AUTO_RESIDENT_VNNI_BF16_MIN_AVAIL_GIB * _GIB):
                quant = "vnni_bf16"
            elif int4_cpu_available() and avail_b >= int(AUTO_RESIDENT_VNNI_INT4_MIN_AVAIL_GIB * _GIB):
                quant = "vnni_int4"
            elif int4_cpu_available():
                quant = "int4"
            else:
                quant = "bf16"
        elif resident and (int4_cpu_available() or (topo.vendor == "amd" and amd_hw_ok)):
            quant = "int4"
        else:
            quant = "bf16"
    else:
        quant = quant_mode

    raw_kernel = (source.get("JOI_QWEN_CPU_KERNEL") or source.get("H3_QWEN_CPU_KERNEL") or "auto").strip().lower()
    if raw_kernel not in _VALID_CPU_KERNELS:
        raise ValueError(f"JOI_QWEN_CPU_KERNEL must be one of {_VALID_CPU_KERNELS}, got {raw_kernel!r}")
    if quant != "int4":
        cpu_kernel = "aten"
    elif raw_kernel == "amd_zen3":
        cpu_kernel = "amd_zen3" if amd_hw_ok else "aten"
    elif raw_kernel == "aten":
        cpu_kernel = "aten"
    else:
        cpu_kernel = "amd_zen3" if (topo.vendor == "amd" and topo.isa_tier == "avx2" and amd_hw_ok) else "aten"

    is_quant = quant in ("int4", "vnni_int4", "vnni_bf16")
    fused = _env_bool(source, "JOI_QWEN_FUSED", resident or is_quant)
    probe = getattr(getattr(torch, "cpu", None), "_is_avx512_bf16_supported", None) if torch is not None else None
    fast_bf16 = bool(probe is not None and probe())
    raw_dtype = (source.get("JOI_QWEN_CPU_DTYPE") or "").strip().lower()
    dtype_name = raw_dtype if raw_dtype else ("bf16" if (resident or fast_bf16 or is_quant) else "fp32")
    if dtype_name not in ("bf16", "fp32"):
        raise ValueError(f"JOI_QWEN_CPU_DTYPE must be 'bf16' or 'fp32', got {dtype_name!r}")
    if is_quant:
        dtype_name = "bf16"

    eff_cpus = effective_cpu_count() if topology is None else max(1, topo.total_physical_cores)
    allowed = len(_allowed_cpus()) if topology is None else max(1, topo.total_physical_cores)
    numa_nodes_avail = (
        [nid for nid in topo.all_numa_nodes if len(topo.node_physical_cpus.get(nid, ())) >= 8]
        if topology is not None
        else detect_numa_nodes(min_physical_cpus=8)
    )
    raw_policy = (source.get("JOI_QWEN_CPU_POLICY") or source.get("H3_QWEN_CPU_POLICY") or "auto").strip()
    raw_node = (source.get("JOI_QWEN_NUMA_NODE") or source.get("H3_QWEN_NUMA_NODE") or "").strip()
    raw_socket = (source.get("JOI_QWEN_SOCKET") or source.get("H3_QWEN_SOCKET") or "").strip()
    isolate_gpu = _env_bool(source, "JOI_QWEN_ISOLATE_GPU_SOCKET", False)
    gpu_nodes = detect_visible_gpu_numa_nodes() if gpu_numa_nodes is None else tuple(gpu_numa_nodes)
    placement, cpu_ids, place_nodes, mem_policy, placed_single_node = _resolve_placement(
        topo,
        policy_raw=raw_policy,
        raw_node=raw_node,
        raw_socket=raw_socket,
        isolate_gpu=isolate_gpu,
        gpu_numa_nodes=gpu_nodes,
    )
    numa_node = placed_single_node

    raw_tp = (source.get("JOI_QWEN_NUMA_TP") or source.get("H3_QWEN_NUMA_TP") or "auto").strip().lower()
    if not resident or raw_tp in ("1", "0", "off", "false", "no") or cpu_kernel == "amd_zen3":
        # AMD Zen3 native backend already shards weights across all NUMA nodes inside one process.
        numa_tp = 1
    elif raw_tp in ("auto", "2", "on", "true", "yes"):
        numa_tp = 2 if (len(numa_nodes_avail) >= 2 and eff_cpus >= 16) else 1
    else:
        raise ValueError(f"JOI_QWEN_NUMA_TP must be 'auto', '1', or '2', got {raw_tp!r}")

    if numa_tp == 2:
        r0 = numa_node if (numa_node is not None and numa_node in numa_nodes_avail) else numa_nodes_avail[0]
        r1 = next(n for n in numa_nodes_avail if n != r0)
        tp_nodes: tuple[int, ...] = (r0, r1)
        numa_node = r0
    else:
        tp_nodes = (numa_node,) if numa_node is not None else ()

    raw_threads = (source.get("JOI_QWEN_THREADS") or source.get("H3_QWEN_THREADS") or "").strip()
    if raw_threads:
        threads = min(allowed, max(1, int(raw_threads)))
    elif resident:
        if cpu_ids:
            avail_target = len(cpu_ids)
        elif numa_node is not None and sys.platform == "linux":
            avail_target = len(topo.node_physical_cpus.get(numa_node, ())) or eff_cpus
        else:
            avail_target = eff_cpus
        cap = eff_cpus - 2 if eff_cpus > 4 else eff_cpus
        if cpu_kernel != "amd_zen3" and not raw_threads:
            cap = min(cap, _DEFAULT_MAX_THREADS)
        threads = max(1, min(avail_target, cap))
    else:
        threads = min(allowed, 8)

    if numa_tp == 2:
        def _node_cnt(nid: int) -> int:
            if nid in topo.node_physical_cpus:
                return len(topo.node_physical_cpus[nid])
            return len(_physical_cpus(nid)) if sys.platform == "linux" else eff_cpus // 2
        min_node_phys = min(_node_cnt(tp_nodes[0]), _node_cnt(tp_nodes[1]))
        safe_per_rank = max(1, min(min_node_phys, (eff_cpus - 2 if eff_cpus > 6 else eff_cpus) // 2))
        tp_raw = (source.get("JOI_QWEN_TP_THREADS") or source.get("H3_QWEN_TP_THREADS") or "").strip()
        tp_threads_per_rank = min(min_node_phys, max(1, int(tp_raw))) if tp_raw else safe_per_rank
    else:
        tp_threads_per_rank = threads

    min_total, min_avail = _auto_ram_thresholds(quant)
    return {
        "resident": resident,
        "resident_mode": mode,
        "fused": fused,
        "quant": quant,
        "cpu_vendor": topo.vendor,
        "isa_tier": topo.isa_tier,
        "cpu_kernel": cpu_kernel,
        "placement": placement,
        "cpu_ids": list(cpu_ids),
        "numa_nodes": list(place_nodes),
        "mem_policy": mem_policy,
        "int4_group_size": int4_group_size,
        "int4_cache_dir": int4_cache_dir or None,
        "vnni_cache_dir": vnni_cache_dir or None,
        "dtype": dtype_name,
        "threads": threads,
        "numa_node": numa_node,
        "numa_tp": numa_tp,
        "numa_tp_nodes": list(tp_nodes),
        "tp_threads_per_rank": tp_threads_per_rank,
        "total_ram_gib": round(total_b / _GIB, 2) if total_b is not None else None,
        "available_ram_gib": round(avail_b / _GIB, 2) if avail_b is not None else None,
        "auto_min_total_gib": min_total,
        "auto_min_avail_gib": min_avail,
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
    quant: str = "bf16"
    int4_group_size: int = 128
    int4_cache_dir: str | None = None
    vnni_cache_dir: str | None = None
    numa_tp: int = 1
    numa_tp_nodes: tuple[int, ...] = ()
    tp_threads_per_rank: int = 0
    cpu_vendor: str = "other"
    isa_tier: str = "generic"
    cpu_kernel: str = "aten"
    placement: str = "none"
    cpu_ids: tuple[int, ...] = ()
    numa_nodes: tuple[int, ...] = ()
    mem_policy: str = "none"

    @classmethod
    def from_environment(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        memory_bytes: tuple[int | None, int | None] | None = None,
        topology: CpuTopology | None = None,
        gpu_numa_nodes: tuple[int, ...] | None = None,
    ):
        plan = resolve_qwen_cpu_plan(
            env,
            memory_bytes=memory_bytes,
            topology=topology,
            gpu_numa_nodes=gpu_numa_nodes,
        )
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
            quant=plan["quant"],
            int4_group_size=plan["int4_group_size"],
            int4_cache_dir=plan["int4_cache_dir"],
            vnni_cache_dir=plan["vnni_cache_dir"],
            numa_tp=plan["numa_tp"],
            numa_tp_nodes=tuple(plan["numa_tp_nodes"]),
            tp_threads_per_rank=plan["tp_threads_per_rank"],
            cpu_vendor=plan["cpu_vendor"],
            isa_tier=plan["isa_tier"],
            cpu_kernel=plan["cpu_kernel"],
            placement=plan["placement"],
            cpu_ids=tuple(plan["cpu_ids"]),
            numa_nodes=tuple(plan["numa_nodes"]),
            mem_policy=plan["mem_policy"],
        )

    def to_dict(self) -> dict[str, Any]:
        dtype_name = (
            "bf16"
            if (torch is not None and self.dtype == torch.bfloat16) or self.dtype == "bf16"
            else "fp32"
        )
        min_total, min_avail = _auto_ram_thresholds(self.quant)
        return {
            "resident": self.resident,
            "resident_mode": self.resident_mode,
            "fused": self.fused,
            "quant": self.quant,
            "cpu_vendor": self.cpu_vendor,
            "isa_tier": self.isa_tier,
            "cpu_kernel": self.cpu_kernel,
            "placement": self.placement,
            "cpu_ids": list(self.cpu_ids),
            "numa_nodes": list(self.numa_nodes),
            "mem_policy": self.mem_policy,
            "int4_group_size": self.int4_group_size,
            "int4_cache_dir": self.int4_cache_dir,
            "vnni_cache_dir": self.vnni_cache_dir,
            "dtype": dtype_name,
            "threads": self.threads,
            "numa_node": self.numa_node,
            "numa_tp": self.numa_tp,
            "numa_tp_nodes": list(self.numa_tp_nodes),
            "tp_threads_per_rank": self.tp_threads_per_rank,
            "total_ram_gib": self.total_ram_gib,
            "available_ram_gib": self.available_ram_gib,
            "auto_min_total_gib": min_total,
            "auto_min_avail_gib": min_avail,
        }

    def initialize(self):
        if self.cpu_ids or self.numa_nodes:
            try:
                bind_current_thread_to_socket(self.cpu_ids, self.numa_nodes)
            except (OSError, ValueError, AttributeError) as error:
                log.warning("CPU/NUMA placement unavailable: %s", error)
        elif self.numa_node is not None:
            try:
                _bind_node(self.numa_node)
            except (OSError, ValueError, AttributeError) as error:
                log.warning("NUMA placement unavailable: %s", error)
        allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else self.threads
        target = self.tp_threads_per_rank if self.numa_tp == 2 else self.threads
        effective_threads = min(target, allowed)
        if torch is not None:
            torch.set_num_threads(max(1, effective_threads))
        log.info(
            "Qwen CPU encoder: vendor=%s isa=%s kernel=%s placement=%s resident=%s "
            "(mode=%s, ram_total=%sGiB, ram_avail=%sGiB) fused=%s quant=%s gs=%d dtype=%s "
            "threads=%d tp=%d nodes=%s numa=%s",
            self.cpu_vendor,
            self.isa_tier,
            self.cpu_kernel,
            self.placement,
            self.resident,
            self.resident_mode,
            self.total_ram_gib,
            self.available_ram_gib,
            self.fused,
            self.quant,
            self.int4_group_size,
            self.dtype,
            effective_threads,
            self.numa_tp,
            self.numa_tp_nodes,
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


@dataclass(frozen=True)
class Int4LinearWeights:
    packed: Any
    scales_zeros: Any
    group_size: int


@dataclass(frozen=True)
class Int4TextWeights:
    qkv: Int4LinearWeights
    qkv_sizes: tuple[int, ...]
    o_proj: Int4LinearWeights
    gate_up: Int4LinearWeights
    down_proj: Int4LinearWeights


@dataclass(frozen=True)
class VnniLinearWeights:
    packed: Any
    w_scale: Any
    w_zero: Any


@dataclass(frozen=True)
class HybridVnniTextWeights:
    qkv: VnniLinearWeights
    qkv_sizes: tuple[int, ...]
    o_proj: VnniLinearWeights
    gate_up: VnniLinearWeights
    down_int4: Int4LinearWeights | None = None
    down_bf16: Any = None


def pack_linear_int4(weight, group_size: int = 128, *, row_chunk: int = 2048) -> Int4LinearWeights:
    """Quantize and pack a 2D weight [O, I] for ATen CPU W4A16 `_weight_int4pack_mm_for_cpu`."""
    with torch.no_grad():
        w = weight.detach().cpu()
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")
        out_features, in_features = w.shape
        if in_features % group_size != 0:
            raise ValueError(f"in_features={in_features} is not divisible by group_size={group_size}")
        num_groups = in_features // group_size
        q = torch.empty((out_features, in_features), dtype=torch.int32)
        scales_zeros = torch.empty((num_groups, out_features, 2), dtype=torch.bfloat16)
        for r0 in range(0, out_features, row_chunk):
            r1 = min(out_features, r0 + row_chunk)
            wf = w[r0:r1].float().view(r1 - r0, num_groups, group_size)
            w_min = wf.amin(dim=-1, keepdim=True)
            w_max = wf.amax(dim=-1, keepdim=True)
            scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
            q[r0:r1] = torch.round((wf - w_min) / scale).clamp_(0, 15).to(torch.int32).view(r1 - r0, in_features)
            mid = (w_min + 8.0 * scale).squeeze(-1)
            sc = scale.squeeze(-1)
            scales_zeros[:, r0:r1, 0] = sc.transpose(0, 1).to(torch.bfloat16)
            scales_zeros[:, r0:r1, 1] = mid.transpose(0, 1).to(torch.bfloat16)
        packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(q, 1)
        return Int4LinearWeights(packed=packed.contiguous(), scales_zeros=scales_zeros.contiguous(), group_size=group_size)


def int4_linear(x, weight: Int4LinearWeights):
    """Apply ATen CPU W4A16 int4pack matmul to a 2D or 3D BF16 activation tensor."""
    orig_shape = x.shape[:-1]
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out = torch.ops.aten._weight_int4pack_mm_for_cpu(
        x_2d, weight.packed, weight.group_size, weight.scales_zeros
    )
    return out.reshape(*orig_shape, out.shape[-1])


def quantize_linear_int8(weight) -> tuple[Any, Any]:
    with torch.no_grad():
        w = weight.detach().cpu()
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")
        w_scale = (w.abs().amax(dim=-1).float() / 127.0).clamp(min=1e-8).contiguous()
        w_int8 = torch.round(w.float() / w_scale[:, None]).clamp_(-128, 127).to(torch.int8).contiguous()
        return w_int8, w_scale


def prepack_linear_u8s8(w_int8, w_scale) -> VnniLinearWeights:
    with torch.no_grad():
        w_pre = torch.ops.onednn.qlinear_prepack(w_int8.contiguous(), None)
        return VnniLinearWeights(
            packed=w_pre,
            w_scale=w_scale.contiguous(),
            w_zero=torch.zeros((int(w_scale.shape[0]),), dtype=torch.int32),
        )


def pack_linear_u8s8(weight) -> VnniLinearWeights:
    """Per-channel symmetric int8 weight quant + oneDNN u8s8 VNNI prepack."""
    w_int8, w_scale = quantize_linear_int8(weight)
    return prepack_linear_u8s8(w_int8, w_scale)


def vnni_u8s8_linear(x, weight: VnniLinearWeights):
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    mn_t, mx_t = torch.aminmax(x2)
    mn = min(0.0, float(mn_t))
    mx = max(0.0, float(mx_t))
    sc = max(1e-8, (mx - mn) / 255.0)
    zp = max(0, min(255, int(round(-mn / sc))))
    xq = torch.round(x2.float().mul_(1.0 / sc).add_(zp)).clamp_(0, 255).to(torch.uint8)
    out = torch.ops.onednn.qlinear_pointwise.default(
        xq, sc, zp, weight.packed, weight.w_scale, weight.w_zero, None, 1.0, 0, torch.bfloat16, "none", [], ""
    )
    return out.reshape(*orig_shape, out.shape[-1])


def vnni_down_linear(x, weights: HybridVnniTextWeights, fallback_linear=None):
    if weights.down_int4 is not None:
        return int4_linear(x, weights.down_int4)
    if weights.down_bf16 is not None:
        return F.linear(x, weights.down_bf16)
    if fallback_linear is not None:
        return fallback_linear(x)
    raise RuntimeError("HybridVnniTextWeights has neither down_int4 nor down_bf16")


def _slice_tp_state_weights(state: Mapping[str, Any], tp_world_size: int, tp_rank: int):
    q_w = state["self_attn.q_proj.weight"].detach()
    k_w = state["self_attn.k_proj.weight"].detach()
    v_w = state["self_attn.v_proj.weight"].detach()
    o_w = state["self_attn.o_proj.weight"].detach()
    g_w = state["mlp.gate_proj.weight"].detach()
    u_w = state["mlp.up_proj.weight"].detach()
    d_w = state["mlp.down_proj.weight"].detach()
    if tp_world_size == 1:
        qkv_sizes = (int(q_w.shape[0]), int(k_w.shape[0]), int(v_w.shape[0]))
        return torch.cat((q_w, k_w, v_w), dim=0), qkv_sizes, o_w, torch.cat((g_w, u_w), dim=0), d_w

    def _split(t, dim: int):
        size = t.shape[dim]
        if size % tp_world_size != 0:
            raise ValueError(f"Weight dim {dim} size {size} not divisible by tp={tp_world_size}")
        chunk = size // tp_world_size
        return t.narrow(dim, tp_rank * chunk, chunk).contiguous()

    qs, ks, vs = _split(q_w, 0), _split(k_w, 0), _split(v_w, 0)
    os_ = _split(o_w, 1)
    gs, us = _split(g_w, 0), _split(u_w, 0)
    ds = _split(d_w, 1)
    qkv_sizes = (int(qs.shape[0]), int(ks.shape[0]), int(vs.shape[0]))
    return torch.cat((qs, ks, vs), dim=0), qkv_sizes, os_, torch.cat((gs, us), dim=0), ds


def pack_state_to_int4(state: Mapping[str, Any], group_size: int = 128) -> Int4TextWeights:
    with torch.no_grad():
        qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, 1, 0)
        return Int4TextWeights(
            qkv=pack_linear_int4(qkv_w, group_size),
            qkv_sizes=qkv_sizes,
            o_proj=pack_linear_int4(o_w, group_size),
            gate_up=pack_linear_int4(gu_w, group_size),
            down_proj=pack_linear_int4(d_w, group_size),
        )


def pack_layer_to_int4(layer, group_size: int = 128) -> Int4TextWeights:
    return pack_state_to_int4(layer.state_dict(), group_size=group_size)


def pack_state_to_vnni(
    state: Mapping[str, Any],
    *,
    quant: str = "vnni_bf16",
    group_size: int = 128,
    tp_world_size: int = 1,
    tp_rank: int = 0,
) -> HybridVnniTextWeights:
    with torch.no_grad():
        qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, tp_world_size, tp_rank)
        down_int4 = pack_linear_int4(d_w, group_size) if quant == "vnni_int4" else None
        down_bf16 = d_w.detach().to("cpu", dtype=torch.bfloat16, copy=True).contiguous() if quant == "vnni_bf16" else None
        return HybridVnniTextWeights(
            qkv=pack_linear_u8s8(qkv_w),
            qkv_sizes=qkv_sizes,
            o_proj=pack_linear_u8s8(o_w),
            gate_up=pack_linear_u8s8(gu_w),
            down_int4=down_int4,
            down_bf16=down_bf16,
        )


def save_int4_layer(path: Path, weights: Int4TextWeights, norms: Mapping[str, Any] | None = None) -> None:
    from safetensors.torch import save_file

    tensors = {
        "qkv_p": weights.qkv.packed,
        "qkv_sz": weights.qkv.scales_zeros,
        "o_p": weights.o_proj.packed,
        "o_sz": weights.o_proj.scales_zeros,
        "gu_p": weights.gate_up.packed,
        "gu_sz": weights.gate_up.scales_zeros,
        "dn_p": weights.down_proj.packed,
        "dn_sz": weights.down_proj.scales_zeros,
    }
    if norms:
        for k, v in norms.items():
            tensors[f"norm__{k}"] = v.detach().to("cpu", torch.bfloat16, copy=True).contiguous()
    meta = {
        "schema": _INT4_CACHE_SCHEMA,
        "group_size": str(weights.qkv.group_size),
        "qkv_sizes": ",".join(map(str, weights.qkv_sizes)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_int4_layer(path: Path, expected_gs: int) -> tuple[Int4TextWeights, dict[str, Any]] | None:
    from safetensors import safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
            if meta.get("schema") != _INT4_CACHE_SCHEMA or int(meta.get("group_size", "0")) != expected_gs:
                return None
            qkv_sizes = tuple(int(x) for x in meta["qkv_sizes"].split(","))
            get = lambda name: h.get_tensor(name).to("cpu", copy=True).contiguous()
            w4 = Int4TextWeights(
                qkv=Int4LinearWeights(get("qkv_p"), get("qkv_sz"), expected_gs),
                qkv_sizes=qkv_sizes,
                o_proj=Int4LinearWeights(get("o_p"), get("o_sz"), expected_gs),
                gate_up=Int4LinearWeights(get("gu_p"), get("gu_sz"), expected_gs),
                down_proj=Int4LinearWeights(get("dn_p"), get("dn_sz"), expected_gs),
            )
            norms = {k.removeprefix("norm__"): get(k) for k in h.keys() if k.startswith("norm__")}
            return w4, norms
    except Exception:
        log.warning("Failed reading cached int4 Qwen layer %s; will rebuild", path, exc_info=True)
        return None


def save_vnni_layer(
    path: Path,
    state: Mapping[str, Any],
    *,
    quant: str,
    group_size: int,
    norms: Mapping[str, Any] | None = None,
) -> HybridVnniTextWeights:
    """Quantize a layer state to strided int8 + down_proj, save to safetensors, and return prepacked VNNI weights."""
    from safetensors.torch import save_file

    qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, 1, 0)
    qkv_i8, qkv_s = quantize_linear_int8(qkv_w)
    o_i8, o_s = quantize_linear_int8(o_w)
    gu_i8, gu_s = quantize_linear_int8(gu_w)
    down_int4 = pack_linear_int4(d_w, group_size) if quant == "vnni_int4" else None
    down_bf16 = d_w.detach().to("cpu", dtype=torch.bfloat16, copy=True).contiguous() if quant == "vnni_bf16" else None
    tensors: dict[str, Any] = {
        "qkv_i8": qkv_i8, "qkv_s": qkv_s,
        "o_i8": o_i8, "o_s": o_s,
        "gu_i8": gu_i8, "gu_s": gu_s,
    }
    if down_int4 is not None:
        tensors["dn_p"] = down_int4.packed
        tensors["dn_sz"] = down_int4.scales_zeros
    if down_bf16 is not None:
        tensors["dn_bf16"] = down_bf16
    if norms:
        for k, v in norms.items():
            tensors[f"norm__{k}"] = v.detach().to("cpu", torch.bfloat16, copy=True).contiguous()
    meta = {
        "schema": _VNNI_CACHE_SCHEMA,
        "quant": quant,
        "group_size": str(group_size),
        "qkv_sizes": ",".join(map(str, qkv_sizes)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return HybridVnniTextWeights(
        qkv=prepack_linear_u8s8(qkv_i8, qkv_s),
        qkv_sizes=qkv_sizes,
        o_proj=prepack_linear_u8s8(o_i8, o_s),
        gate_up=prepack_linear_u8s8(gu_i8, gu_s),
        down_int4=down_int4,
        down_bf16=down_bf16,
    )


def load_vnni_layer(
    path: Path,
    *,
    expected_quant: str,
    expected_gs: int,
) -> tuple[HybridVnniTextWeights, dict[str, Any]] | None:
    from safetensors import safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
            if (
                meta.get("schema") != _VNNI_CACHE_SCHEMA
                or meta.get("quant") != expected_quant
                or int(meta.get("group_size", "0")) != expected_gs
            ):
                return None
            qkv_sizes = tuple(int(x) for x in meta["qkv_sizes"].split(","))
            keys = set(h.keys())
            get = lambda name: h.get_tensor(name).to("cpu", copy=True).contiguous()

            def _make(prefix: str) -> VnniLinearWeights:
                wi = h.get_tensor(f"{prefix}_i8")
                ws = get(f"{prefix}_s")
                return prepack_linear_u8s8(wi, ws)

            down_int4 = None
            down_bf16 = None
            if expected_quant == "vnni_int4":
                if "dn_p" not in keys or "dn_sz" not in keys:
                    return None
                down_int4 = Int4LinearWeights(get("dn_p"), get("dn_sz"), expected_gs)
            elif expected_quant == "vnni_bf16":
                if "dn_bf16" not in keys:
                    return None
                down_bf16 = get("dn_bf16")
            wv = HybridVnniTextWeights(
                qkv=_make("qkv"),
                qkv_sizes=qkv_sizes,
                o_proj=_make("o"),
                gate_up=_make("gu"),
                down_int4=down_int4,
                down_bf16=down_bf16,
            )
            norms = {k.removeprefix("norm__"): get(k) for k in keys if k.startswith("norm__")}
            return wv, norms
    except Exception:
        log.warning("Failed reading cached VNNI Qwen layer %s; will rebuild", path, exc_info=True)
        return None


def save_tp2_shard_from_state(
    path: Path,
    state: Mapping[str, Any],
    *,
    quant: str,
    group_size: int,
    tp_rank: int,
) -> None:
    """Pack and save one self-contained TP=2 shard layer (strided int8/int4/bf16 + short norm keys)."""
    from safetensors.torch import save_file

    norms = {
        "n1": state["input_layernorm.weight"].detach().to("cpu", torch.bfloat16, copy=True).contiguous(),
        "n2": state["post_attention_layernorm.weight"].detach().to("cpu", torch.bfloat16, copy=True).contiguous(),
        "qn": state["self_attn.q_norm.weight"].detach().to("cpu", torch.bfloat16, copy=True).contiguous(),
        "kn": state["self_attn.k_norm.weight"].detach().to("cpu", torch.bfloat16, copy=True).contiguous(),
    }
    if quant in ("vnni_bf16", "vnni_int4"):
        qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, 2, tp_rank)
        qkv_i8, qkv_s = quantize_linear_int8(qkv_w)
        o_i8, o_s = quantize_linear_int8(o_w)
        gu_i8, gu_s = quantize_linear_int8(gu_w)
        tensors: dict[str, Any] = {
            "qkv_i8": qkv_i8, "qkv_s": qkv_s,
            "o_i8": o_i8, "o_s": o_s,
            "gu_i8": gu_i8, "gu_s": gu_s,
            **norms,
        }
        if quant == "vnni_int4":
            d4 = pack_linear_int4(d_w, group_size)
            tensors["dn_p"] = d4.packed
            tensors["dn_sz"] = d4.scales_zeros
        else:
            tensors["dn_bf16"] = d_w.detach().to("cpu", torch.bfloat16, copy=True).contiguous()
    elif quant == "int4":
        qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, 2, tp_rank)
        w4 = Int4TextWeights(
            qkv=pack_linear_int4(qkv_w, group_size),
            qkv_sizes=qkv_sizes,
            o_proj=pack_linear_int4(o_w, group_size),
            gate_up=pack_linear_int4(gu_w, group_size),
            down_proj=pack_linear_int4(d_w, group_size),
        )
        tensors = {
            "qkv_p": w4.qkv.packed, "qkv_sz": w4.qkv.scales_zeros,
            "o_p": w4.o_proj.packed, "o_sz": w4.o_proj.scales_zeros,
            "gu_p": w4.gate_up.packed, "gu_sz": w4.gate_up.scales_zeros,
            "dn_p": w4.down_proj.packed, "dn_sz": w4.down_proj.scales_zeros,
            **norms,
        }
    else:
        qkv_w, qkv_sizes, o_w, gu_w, d_w = _slice_tp_state_weights(state, 2, tp_rank)
        tensors = {
            "qkv_w": qkv_w.to("cpu", torch.bfloat16, copy=True).contiguous(),
            "o_w": o_w.to("cpu", torch.bfloat16, copy=True).contiguous(),
            "gu_w": gu_w.to("cpu", torch.bfloat16, copy=True).contiguous(),
            "dn_w": d_w.to("cpu", torch.bfloat16, copy=True).contiguous(),
            **norms,
        }
    meta = {
        "schema": _VNNI_CACHE_SCHEMA,
        "quant": quant,
        "group_size": str(group_size),
        "qkv_sizes": ",".join(map(str, qkv_sizes)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_tp2_shard_layer(
    path: Path,
    *,
    expected_quant: str,
    expected_gs: int,
) -> tuple[object, dict[str, Any]] | None:
    from safetensors import safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
            if meta.get("schema") != _VNNI_CACHE_SCHEMA or meta.get("quant") != expected_quant:
                return None
            keys = set(h.keys())
            if not {"n1", "n2", "qn", "kn"}.issubset(keys):
                return None
            get = lambda name: h.get_tensor(name).to("cpu", copy=True).contiguous()
            norms = {k: get(k) for k in ("n1", "n2", "qn", "kn")}
            qkv_sizes = tuple(int(x) for x in meta["qkv_sizes"].split(","))
            if expected_quant in ("vnni_bf16", "vnni_int4"):
                if int(meta.get("group_size", "0")) != expected_gs:
                    return None
                def _make(prefix: str) -> VnniLinearWeights:
                    wi = h.get_tensor(f"{prefix}_i8")
                    ws = get(f"{prefix}_s")
                    return prepack_linear_u8s8(wi, ws)
                down_int4 = Int4LinearWeights(get("dn_p"), get("dn_sz"), expected_gs) if expected_quant == "vnni_int4" else None
                down_bf16 = get("dn_bf16") if expected_quant == "vnni_bf16" else None
                return (
                    HybridVnniTextWeights(
                        qkv=_make("qkv"), qkv_sizes=qkv_sizes,
                        o_proj=_make("o"), gate_up=_make("gu"),
                        down_int4=down_int4, down_bf16=down_bf16,
                    ),
                    norms,
                )
            if expected_quant == "int4":
                if int(meta.get("group_size", "0")) != expected_gs:
                    return None
                return (
                    Int4TextWeights(
                        qkv=Int4LinearWeights(get("qkv_p"), get("qkv_sz"), expected_gs),
                        qkv_sizes=qkv_sizes,
                        o_proj=Int4LinearWeights(get("o_p"), get("o_sz"), expected_gs),
                        gate_up=Int4LinearWeights(get("gu_p"), get("gu_sz"), expected_gs),
                        down_proj=Int4LinearWeights(get("dn_p"), get("dn_sz"), expected_gs),
                    ),
                    norms,
                )
            if expected_quant == "bf16":
                return (get("qkv_w"), qkv_sizes, get("o_w"), get("gu_w"), get("dn_w")), norms
    except Exception:
        log.warning("Failed reading TP=2 shard layer %s", path, exc_info=True)
    return None


def int4_source_fingerprint(
    version_tag: str,
    num_layers: int,
    group_size: int,
    *,
    isa_tier: str | None = None,
) -> str:
    payload: list[Any] = [_INT4_CACHE_SCHEMA, version_tag, num_layers, group_size]
    if isa_tier:
        payload.append(isa_tier)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def vnni_source_fingerprint(
    version_tag: str,
    num_layers: int,
    quant: str,
    group_size: int,
    tp: int = 1,
    *,
    isa_tier: str | None = None,
) -> str:
    payload: list[Any] = [_VNNI_CACHE_SCHEMA, version_tag, num_layers, quant, group_size, tp]
    if isa_tier:
        payload.append(isa_tier)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


@torch.no_grad() if torch is not None else (lambda f: f)
def benchmark_qwen_cpu_backends(
    *,
    seq_len: int = 16,
    hidden_dim: int = 5120,
    ffn_dim: int = 17408,
    group_size: int = 128,
    repeats: int = 3,
    min_cos_vnni: float = 0.985,
    min_cos_int4: float = 0.96,
) -> dict[str, Any]:
    """Probe, verify accuracy/finiteness, and time available Qwen CPU acceleration tiers.

    Returns a JSON-serializable report containing per-backend latency, cosine similarity vs BF16,
    pass/fail reason, recommended environment variables, and an ordered fallback chain.
    """
    if torch is None:
        return {"ok": False, "error": "PyTorch is not installed in the active Python environment"}
    plan = resolve_qwen_cpu_plan()
    cfg = PromptCPUConfig.from_environment()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, cfg.threads))

    gen = torch.Generator().manual_seed(2026)
    x = torch.randn((seq_len, hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.2
    w_qkv = torch.randn((hidden_dim + 2 * 1024, hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.02
    w_gu = torch.randn((2 * ffn_dim, hidden_dim), generator=gen, dtype=torch.bfloat16) * 0.02
    w_dn = torch.randn((hidden_dim, ffn_dim), generator=gen, dtype=torch.bfloat16) * 0.02

    def _run_bf16():
        y1 = F.linear(x, w_qkv)
        gu = F.linear(x, w_gu)
        g, u = gu.chunk(2, dim=-1)
        y2 = F.linear(F.silu(g) * u, w_dn)
        return y1, y2

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())

    def _time_fn(fn):
        out = fn()
        times = []
        for _ in range(max(1, repeats)):
            t0 = perf_counter()
            out = fn()
            times.append((perf_counter() - t0) * 1000.0)
        times.sort()
        return out, times[len(times) // 2]

    candidates: list[dict[str, Any]] = []
    try:
        (ref_qkv, ref_mlp), bf16_ms = _time_fn(_run_bf16)
        candidates.append({
            "name": "bf16",
            "quant": "bf16",
            "kernel": "aten",
            "ok": True,
            "ms_per_layer": round(bf16_ms, 2),
            "est_50l_ms": round(bf16_ms * 50.0, 1),
            "speedup_vs_bf16": 1.0,
            "cos_qkv": 1.0,
            "cos_mlp": 1.0,
        })

        # 1. oneDNN u8s8 VNNI + BF16 down_proj (Intel / AMD Zen4+ AVX-512 VNNI)
        if _cached_host_topology().supports_avx512_vnni and onednn_u8s8_cpu_available():
            try:
                qkv_v = prepack_linear_u8s8(*quantize_linear_int8(w_qkv))
                gu_v = prepack_linear_u8s8(*quantize_linear_int8(w_gu))
                def _run_vnni_bf16():
                    y1 = vnni_u8s8_linear(x, qkv_v)
                    gu = vnni_u8s8_linear(x, gu_v)
                    g, u = gu.chunk(2, dim=-1)
                    y2 = F.linear(F.silu(g) * u, w_dn)
                    return y1, y2
                (y1, y2), ms = _time_fn(_run_vnni_bf16)
                c1, c2 = _cos(y1, ref_qkv), _cos(y2, ref_mlp)
                finite = bool(torch.isfinite(y1).all() and torch.isfinite(y2).all())
                passed = finite and c1 >= min_cos_vnni and c2 >= min_cos_vnni and ms < bf16_ms * 0.95
                candidates.append({
                    "name": "vnni_bf16",
                    "quant": "vnni_bf16",
                    "kernel": "onednn",
                    "ok": passed,
                    "ms_per_layer": round(ms, 2),
                    "est_50l_ms": round(ms * 50.0, 1),
                    "speedup_vs_bf16": round(bf16_ms / max(ms, 1e-6), 2),
                    "cos_qkv": round(c1, 5),
                    "cos_mlp": round(c2, 5),
                    "reason": "ok" if passed else ("slower_than_bf16" if (finite and c1 >= min_cos_vnni and c2 >= min_cos_vnni) else "accuracy_or_nan"),
                })
            except Exception as exc:
                candidates.append({"name": "vnni_bf16", "quant": "vnni_bf16", "kernel": "onednn", "ok": False, "reason": str(exc)})
        else:
            candidates.append({"name": "vnni_bf16", "quant": "vnni_bf16", "kernel": "onednn", "ok": False, "reason": "isa_or_onednn_unavailable"})

        # 2. AMD Zen3 native AVX2+FMA+F16C NUMA-sharded W4A16 backend
        amd_ok, amd_reason = amd_kernel_cpu_supported(_cached_host_topology())
        if amd_ok:
            backend = None
            try:
                from .prompt_cpu_amd import AmdZen3Backend
                backend = AmdZen3Backend(cfg)
                qkv_a = backend.load_sharded_linear(*backend.quantize_pack_tensors(w_qkv, group_size), group_size)
                gu_a = backend.load_sharded_linear(*backend.quantize_pack_tensors(w_gu, group_size), group_size)
                dn_a = backend.load_sharded_linear(*backend.quantize_pack_tensors(w_dn, group_size), group_size)
                def _run_amd():
                    y1 = backend.linear_bf16(x, qkv_a)
                    gu = backend.linear_bf16(x, gu_a)
                    act = backend.silu_mul_bf16(gu)
                    y2 = backend.linear_bf16(act, dn_a)
                    return y1, y2
                (y1, y2), ms = _time_fn(_run_amd)
                c1, c2 = _cos(y1, ref_qkv), _cos(y2, ref_mlp)
                finite = bool(torch.isfinite(y1).all() and torch.isfinite(y2).all())
                passed = finite and c1 >= min_cos_int4 and c2 >= min_cos_int4 and ms < bf16_ms * 0.95
                candidates.append({
                    "name": "amd_zen3_w4a16",
                    "quant": "int4",
                    "kernel": "amd_zen3",
                    "ok": passed,
                    "ms_per_layer": round(ms, 2),
                    "est_50l_ms": round(ms * 50.0, 1),
                    "speedup_vs_bf16": round(bf16_ms / max(ms, 1e-6), 2),
                    "cos_qkv": round(c1, 5),
                    "cos_mlp": round(c2, 5),
                    "shards": backend.n_shards,
                    "threads": backend.total_threads,
                    "reason": "ok" if passed else ("slower_than_bf16" if (finite and c1 >= min_cos_int4 and c2 >= min_cos_int4) else "accuracy_or_nan"),
                })
                for lw in (qkv_a, gu_a, dn_a):
                    lw.free()
            except Exception as exc:
                candidates.append({"name": "amd_zen3_w4a16", "quant": "int4", "kernel": "amd_zen3", "ok": False, "reason": str(exc)})
            finally:
                if backend is not None:
                    backend.close()
        else:
            candidates.append({"name": "amd_zen3_w4a16", "quant": "int4", "kernel": "amd_zen3", "ok": False, "reason": amd_reason})

        # 3. ATen W4A16 int4pack (cross-platform Intel/AMD/Windows fallback)
        if int4_cpu_available():
            try:
                qkv_4 = pack_linear_int4(w_qkv, group_size)
                gu_4 = pack_linear_int4(w_gu, group_size)
                dn_4 = pack_linear_int4(w_dn, group_size)
                def _run_int4():
                    y1 = int4_linear(x, qkv_4)
                    gu = int4_linear(x, gu_4)
                    g, u = gu.chunk(2, dim=-1)
                    y2 = int4_linear(F.silu(g) * u, dn_4)
                    return y1, y2
                (y1, y2), ms = _time_fn(_run_int4)
                c1, c2 = _cos(y1, ref_qkv), _cos(y2, ref_mlp)
                finite = bool(torch.isfinite(y1).all() and torch.isfinite(y2).all())
                passed = finite and c1 >= min_cos_int4 and c2 >= min_cos_int4 and ms < bf16_ms * 0.95
                candidates.append({
                    "name": "aten_int4",
                    "quant": "int4",
                    "kernel": "aten",
                    "ok": passed,
                    "ms_per_layer": round(ms, 2),
                    "est_50l_ms": round(ms * 50.0, 1),
                    "speedup_vs_bf16": round(bf16_ms / max(ms, 1e-6), 2),
                    "cos_qkv": round(c1, 5),
                    "cos_mlp": round(c2, 5),
                    "reason": "ok" if passed else ("slower_than_bf16" if (finite and c1 >= min_cos_int4 and c2 >= min_cos_int4) else "accuracy_or_nan"),
                })
            except Exception as exc:
                candidates.append({"name": "aten_int4", "quant": "int4", "kernel": "aten", "ok": False, "reason": str(exc)})
        else:
            candidates.append({"name": "aten_int4", "quant": "int4", "kernel": "aten", "ok": False, "reason": "aten_int4pack_unavailable"})
    finally:
        torch.set_num_threads(prev_threads)

    passing = [c for c in candidates if c.get("ok")]
    passing.sort(key=lambda c: c["ms_per_layer"])
    best = passing[0] if passing else candidates[0]
    rec_env: dict[str, str] = {
        "JOI_QWEN_CPU_QUANT": best["quant"],
        "JOI_QWEN_CPU_KERNEL": "amd_zen3" if best["kernel"] == "amd_zen3" else "aten",
    }
    if best["kernel"] == "amd_zen3":
        rec_env["JOI_QWEN_NUMA_TP"] = "1"
    elif best["quant"] == "vnni_bf16" and plan.get("numa_tp", 1) == 2:
        rec_env["JOI_QWEN_NUMA_TP"] = "2"
    else:
        rec_env["JOI_QWEN_NUMA_TP"] = "1"

    return {
        "ok": True,
        "cpu_vendor": plan["cpu_vendor"],
        "isa_tier": plan["isa_tier"],
        "threads": cfg.threads,
        "numa_tp_available": plan.get("numa_tp", 1) == 2,
        "numa_tp_nodes": plan.get("numa_tp_nodes", []),
        "resident_auto": plan["resident"],
        "total_ram_gib": plan["total_ram_gib"],
        "available_ram_gib": plan["available_ram_gib"],
        "selected": best,
        "recommended_env": rec_env,
        "fallback_chain": [c["name"] for c in passing] + ["bf16_streaming"],
        "candidates": candidates,
    }
