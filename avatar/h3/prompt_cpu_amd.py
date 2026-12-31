"""AMD Zen 3 / AVX2 native NUMA-sharded W4A16 backend for Qwen3-VL CPU decoding.

Compiles `avatar/h3/csrc/zen3_w4a16.cpp` on demand via g++ (cached on disk by source hash)
with zero PyTorch C++ header or libnuma-dev dependencies. Automatically falls back to
standard ATen `_weight_int4pack_mm_for_cpu` (and then BF16) if compilation, hardware
prerequisites, or runtime self-tests fail.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
from typing import Any, Mapping

import torch

from .prompt_cpu import CpuTopology, PromptCPUConfig, amd_kernel_cpu_supported, detect_cpu_topology

log = logging.getLogger(__name__)
_AMD_W4_SCHEMA = "joi-qwen-amd-nr8-v1"
_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "zen3_w4a16.cpp"
_NORM_KEYS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)


def _candidate_so_cache_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env in ("JOI_QWEN_INT4_CACHE_DIR", "H3_QWEN_INT4_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        raw = os.getenv(env, "").strip()
        if raw:
            dirs.append(Path(raw) / "native")
    cond = os.getenv("JOI_CONDITION_CACHE", "").strip()
    if cond and cond.lower() != "off":
        dirs.append(Path(cond) / "qwen-cpu-int4" / "native")
    dirs.append(Path(__file__).resolve().parents[2] / ".cache" / "conditioning" / "qwen-cpu-int4" / "native")
    dirs.append(Path(tempfile.gettempdir()) / "joi-qwen-amd-native")
    return dirs


def _select_writable_cache_dir() -> Path | None:
    for cand in _candidate_so_cache_dirs():
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".write_probe.{os.getpid()}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return None


@lru_cache(maxsize=1)
def _load_native_lib() -> ctypes.CDLL | None:
    topo = detect_cpu_topology()
    ok, reason = amd_kernel_cpu_supported(topo)
    if not ok:
        log.debug("AMD Zen3 W4A16 native kernel disabled (%s); falling back to ATen int4pack", reason)
        return None
    if not _CSRC_PATH.is_file():
        log.warning("AMD Zen3 W4A16 source %s missing; falling back to ATen int4pack", _CSRC_PATH)
        return None
    cxx = shutil.which("g++")
    if not cxx:
        log.warning("AMD Zen3 W4A16 native kernel disabled: g++ not found in PATH; falling back to ATen int4pack")
        return None
    try:
        src_bytes = _CSRC_PATH.read_bytes()
        ver_out = subprocess.check_output([cxx, "--version"], text=True, stderr=subprocess.DEVNULL).splitlines()[0]
        digest = hashlib.sha256(src_bytes + ver_out.encode("utf-8")).hexdigest()[:16]
        so_name = f"zen3_w4a16_{digest}.so"

        so_path: Path | None = None
        for cand in _candidate_so_cache_dirs():
            existing = cand / so_name
            if existing.is_file():
                so_path = existing
                break

        if so_path is None:
            cache_dir = _select_writable_cache_dir()
            if cache_dir is None:
                log.warning("AMD Zen3 W4A16 native kernel disabled: no writable cache directory; falling back to ATen int4pack")
                return None
            so_path = cache_dir / so_name
            started = perf_counter()
            tmp_so = cache_dir / f".zen3_w4a16_{digest}.{os.getpid()}.tmp.so"
            base_flags = [
                cxx, "-O3", "-std=c++17", "-mavx2", "-mfma", "-mf16c",
                "-shared", "-fPIC", "-pthread", str(_CSRC_PATH), "-o", str(tmp_so),
            ]
            last_err = None
            compiled = False
            for extra in (["-mtune=native"], []):
                try:
                    subprocess.run(base_flags[:-4] + extra + base_flags[-4:], check=True, capture_output=True, text=True)
                    compiled = True
                    break
                except subprocess.CalledProcessError as exc:
                    last_err = (exc.stderr or exc.stdout or str(exc)).strip()
                    tmp_so.unlink(missing_ok=True)
            if not compiled:
                log.warning(
                    "Failed compiling AMD Zen3 W4A16 kernel with %s (%s); falling back to ATen int4pack",
                    cxx, (last_err or "unknown error")[-400:],
                )
                return None
            try:
                os.replace(tmp_so, so_path)
            finally:
                tmp_so.unlink(missing_ok=True)
            log.info("Compiled AMD Zen3 W4A16 kernel %s in %.2fs", so_path.name, perf_counter() - started)

        lib = ctypes.CDLL(str(so_path))
        lib.amd_pool_create.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.amd_pool_create.restype = ctypes.c_void_p
        lib.amd_pool_destroy.argtypes = [ctypes.c_void_p]
        lib.amd_pool_destroy.restype = None
        lib.amd_probe_numa_mbind.argtypes = [ctypes.c_int]
        lib.amd_probe_numa_mbind.restype = ctypes.c_int

        lib.amd_w4nr8_quantize_pack_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.amd_w4nr8_quantize_pack_bf16.restype = None

        lib.amd_w4nr8_load_sharded.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        lib.amd_w4nr8_load_sharded.restype = ctypes.c_void_p

        lib.amd_w4nr8_free.argtypes = [ctypes.c_void_p]
        lib.amd_w4nr8_free.restype = None

        lib.amd_w4nr8_mm_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.amd_w4nr8_mm_bf16.restype = None

        lib.amd_rmsnorm_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.amd_rmsnorm_bf16.restype = None

        lib.amd_silu_mul_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.amd_silu_mul_bf16.restype = None

        lib.amd_qk_norm_rope_cat_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
        lib.amd_qk_norm_rope_cat_bf16.restype = None

        lib.amd_sdpa_causal_gqa_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.amd_sdpa_causal_gqa_bf16.restype = None

        # Tiny runtime self-test (<0.1 ms) to verify ABI & AVX2/FMA execution before exposing library
        probe_x = torch.ones((1, 16), dtype=torch.bfloat16)
        probe_w = torch.ones((16,), dtype=torch.bfloat16)
        probe_y = torch.empty_like(probe_x)
        lib.amd_rmsnorm_bf16(probe_x.data_ptr(), probe_w.data_ptr(), probe_y.data_ptr(), 1, 16, 1e-6)
        if not torch.isfinite(probe_y).all():
            log.warning("AMD Zen3 W4A16 native kernel self-test produced non-finite output; falling back to ATen int4pack")
            return None
        return lib
    except Exception:
        log.warning("AMD Zen3 W4A16 native kernel unavailable; falling back to ATen int4pack", exc_info=True)
        return None


def amd_kernel_available() -> bool:
    return _load_native_lib() is not None


class AmdW4Linear:
    """Native NUMA-sharded W4A16 linear weight handle backed by 2MB hugepages."""

    __slots__ = ("_lib", "handle", "out_features", "in_features", "group_size", "nbytes")

    def __init__(self, lib: ctypes.CDLL, handle: int, out_features: int, in_features: int, group_size: int, nbytes: int):
        self._lib = lib
        self.handle = handle
        self.out_features = out_features
        self.in_features = in_features
        self.group_size = group_size
        self.nbytes = nbytes

    def free(self) -> None:
        h = self.handle
        if h:
            self.handle = 0
            self._lib.amd_w4nr8_free(h)

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


@dataclass(frozen=True)
class AmdW4TextWeights:
    qkv: AmdW4Linear
    qkv_sizes: tuple[int, ...]
    o_proj: AmdW4Linear
    gate_up: AmdW4Linear
    down_proj: AmdW4Linear

    def free(self) -> None:
        for lw in (self.qkv, self.o_proj, self.gate_up, self.down_proj):
            lw.free()


class AmdZen3Backend:
    """Owns the persistent NUMA-pinned futex worker pool and sharding plan for one PromptEncoder."""

    def __init__(self, cpu_config: PromptCPUConfig, topology: CpuTopology | None = None):
        lib = _load_native_lib()
        if lib is None:
            raise RuntimeError("AMD Zen3 native library failed to load")
        self.lib = lib
        topo = topology if topology is not None else detect_cpu_topology()
        self.numa_nodes, self.cpus_per_shard, self.threads_per_shard = self._build_shard_plan(cpu_config, topo)
        self.n_shards = len(self.numa_nodes)
        self.total_threads = self.n_shards * self.threads_per_shard
        flat_cpus = [c for grp in self.cpus_per_shard for c in grp]
        cpu_arr = (ctypes.c_int * len(flat_cpus))(*flat_cpus)
        self.pool = lib.amd_pool_create(self.n_shards, cpu_arr, self.threads_per_shard)
        if not self.pool:
            raise RuntimeError(
                f"amd_pool_create failed (shards={self.n_shards}, threads={self.total_threads}; check pids.max/ulimit)"
            )
        self._node_arr = (ctypes.c_int * self.n_shards)(*self.numa_nodes)
        self._weights: list[AmdW4TextWeights] = []
        mbind_ok = True
        if self.numa_nodes and self.numa_nodes[0] >= 0:
            probe_rc = lib.amd_probe_numa_mbind(self.numa_nodes[0])
            mbind_ok = probe_rc == 1
            if not mbind_ok:
                log.warning(
                    "AMD Zen3 NUMA mbind(MPOL_BIND) denied/unavailable (rc=%d, e.g. container seccomp); "
                    "continuing with 2MB hugepages + OS default NUMA placement",
                    probe_rc,
                )
        log.info(
            "AMD Zen3 W4A16 backend ready: shards=%d numa_nodes=%s mbind_ok=%s threads=%d (%d/shard)",
            self.n_shards,
            ",".join(map(str, self.numa_nodes)),
            mbind_ok,
            self.total_threads,
            self.threads_per_shard,
        )

    @staticmethod
    def _build_shard_plan(
        cpu_config: PromptCPUConfig, topo: CpuTopology
    ) -> tuple[tuple[int, ...], list[list[int]], int]:
        nodes = cpu_config.numa_nodes
        allowed_phys = set(cpu_config.cpu_ids) if cpu_config.cpu_ids else set(topo.all_physical_cpus)
        if not nodes:
            cpus = sorted(allowed_phys)
            if not cpus:
                t = max(1, cpu_config.threads)
                return (-1,), [[-1] * t], t
            t = max(1, min(cpu_config.threads, len(cpus)))
            return (-1,), [cpus[:t]], t

        per_node: list[tuple[int, list[int]]] = []
        for nid in nodes:
            ncpus = [c for c in topo.node_physical_cpus.get(nid, ()) if c in allowed_phys]
            if ncpus:
                per_node.append((nid, ncpus))
        if not per_node:
            cpus = sorted(allowed_phys)
            t = max(1, min(cpu_config.threads, len(cpus))) if cpus else max(1, cpu_config.threads)
            return (-1,), [cpus[:t] if cpus else [-1] * t], t

        n_shards = len(per_node)
        min_avail = min(len(ncpus) for _, ncpus in per_node)
        target_per_shard = max(1, min(min_avail, (cpu_config.threads + n_shards - 1) // n_shards))
        while target_per_shard > 1 and target_per_shard * n_shards > cpu_config.threads + (n_shards // 2):
            target_per_shard -= 1
        final_nodes = tuple(nid for nid, _ in per_node)
        final_cpus = [ncpus[:target_per_shard] for _, ncpus in per_node]
        return final_nodes, final_cpus, target_per_shard

    def register_weights(self, w: AmdW4TextWeights) -> None:
        self._weights.append(w)

    def quantize_pack_tensors(
        self, weight_bf16: torch.Tensor, group_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = weight_bf16.detach().to(device="cpu", dtype=torch.bfloat16, copy=False).contiguous()
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if out_f % 8 != 0 or in_f % group_size != 0 or group_size % 4 != 0:
            raise ValueError(f"Incompatible shape ({out_f}, {in_f}) for AMD NR=8 gs={group_size}")
        ng = in_f // group_size
        q_packed = torch.empty((out_f // 8, ng, group_size // 2, 8), dtype=torch.uint8)
        scales = torch.empty((out_f // 8, ng, 8), dtype=torch.float16)
        biases = torch.empty((out_f // 8, ng, 8), dtype=torch.float16)
        self.lib.amd_w4nr8_quantize_pack_bf16(
            self.pool,
            w.data_ptr(),
            q_packed.data_ptr(),
            scales.data_ptr(),
            biases.data_ptr(),
            out_f,
            in_f,
            group_size,
        )
        return q_packed, scales, biases

    def load_sharded_linear(
        self, q_packed: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int
    ) -> AmdW4Linear:
        q = q_packed.contiguous()
        s = scales.contiguous()
        b = biases.contiguous()
        out_f = int(q.shape[0]) * 8
        in_f = int(q.shape[1]) * group_size
        handle = self.lib.amd_w4nr8_load_sharded(
            q.data_ptr(), s.data_ptr(), b.data_ptr(),
            out_f, in_f, group_size, self.n_shards, self._node_arr,
        )
        if not handle:
            raise RuntimeError(f"amd_w4nr8_load_sharded failed for shape ({out_f}, {in_f})")
        nbytes = (
            q.numel() * q.element_size()
            + s.numel() * s.element_size()
            + b.numel() * b.element_size()
        )
        return AmdW4Linear(self.lib, handle, out_f, in_f, group_size, nbytes)

    def linear_bf16(
        self, x: torch.Tensor, weight: AmdW4Linear, *, out: torch.Tensor | None = None, add_residual: bool = False
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16 or not x_2d.is_contiguous():
            x_2d = x_2d.to(torch.bfloat16).contiguous()
        M = int(x_2d.shape[0])
        if out is None:
            if add_residual:
                raise ValueError("add_residual=True requires an output tensor")
            y_2d = torch.empty((M, weight.out_features), dtype=torch.bfloat16)
        else:
            y_2d = out.reshape(M, weight.out_features)
            if y_2d.dtype != torch.bfloat16 or not y_2d.is_contiguous():
                raise ValueError("out must be contiguous bfloat16")
        self.lib.amd_w4nr8_mm_bf16(
            self.pool, weight.handle, x_2d.data_ptr(), y_2d.data_ptr(), M, 1 if add_residual else 0
        )
        return out if out is not None else y_2d.reshape(*orig_shape, weight.out_features)

    def rmsnorm_bf16(self, x: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16 or not x_2d.is_contiguous():
            x_2d = x_2d.to(torch.bfloat16).contiguous()
        w = weight.detach()
        if w.dtype != torch.bfloat16 or not w.is_contiguous():
            w = w.to(torch.bfloat16).contiguous()
        out = torch.empty_like(x_2d)
        self.lib.amd_rmsnorm_bf16(
            x_2d.data_ptr(), w.data_ptr(), out.data_ptr(), int(x_2d.shape[0]), int(x_2d.shape[1]), float(eps)
        )
        return out.reshape(orig_shape)

    def silu_mul_bf16(self, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape[:-1]
        gu_2d = gate_up.reshape(-1, gate_up.shape[-1])
        if gu_2d.dtype != torch.bfloat16 or not gu_2d.is_contiguous():
            gu_2d = gu_2d.to(torch.bfloat16).contiguous()
        M = int(gu_2d.shape[0])
        I = int(gu_2d.shape[1]) // 2
        out = torch.empty((M, I), dtype=torch.bfloat16)
        self.lib.amd_silu_mul_bf16(self.pool, gu_2d.data_ptr(), out.data_ptr(), M, I)
        return out.reshape(*orig_shape, I)

    def qk_norm_rope_cat_bf16(
        self,
        qkv: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        keys_prefix: torch.Tensor,
        values_prefix: torch.Tensor,
        *,
        n_prefix: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_c = qkv.contiguous()
        M = int(qkv_c.shape[1])
        cos_c = cos.reshape(M, head_dim).to(torch.bfloat16).contiguous()
        sin_c = sin.reshape(M, head_dim).to(torch.bfloat16).contiguous()
        qn = q_norm_w.detach().to(torch.bfloat16).contiguous()
        kn = k_norm_w.detach().to(torch.bfloat16).contiguous()
        kp = keys_prefix.contiguous()
        vp = values_prefix.contiguous()
        k_pref_stride = int(kp.shape[2])

        q_out = torch.empty((1, n_heads, M, head_dim), dtype=torch.bfloat16)
        k_out = torch.empty((1, n_kv_heads, n_prefix + M, head_dim), dtype=torch.bfloat16)
        v_out = torch.empty((1, n_kv_heads, n_prefix + M, head_dim), dtype=torch.bfloat16)
        self.lib.amd_qk_norm_rope_cat_bf16(
            self.pool,
            qkv_c.data_ptr(), qn.data_ptr(), kn.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(),
            kp.data_ptr(), vp.data_ptr(),
            q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
            M, n_heads, n_kv_heads, head_dim, n_prefix, k_pref_stride, float(eps),
        )
        return q_out, k_out, v_out

    def sdpa_causal_gqa_bf16(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        n_prefix: int,
    ) -> torch.Tensor:
        H, M, D = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        KV = int(k.shape[1])
        out = torch.empty((1, M, H * D), dtype=torch.bfloat16)
        self.lib.amd_sdpa_causal_gqa_bf16(
            self.pool,
            q.contiguous().data_ptr(),
            k.contiguous().data_ptr(),
            v.contiguous().data_ptr(),
            out.data_ptr(),
            M, H, KV, D, int(n_prefix),
        )
        return out

    def close(self) -> None:
        for w in self._weights:
            w.free()
        self._weights.clear()
        pool = getattr(self, "pool", 0)
        if pool:
            self.pool = 0
            self.lib.amd_pool_destroy(pool)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def amd_source_fingerprint(version_tag: str, num_layers: int, group_size: int) -> str:
    return hashlib.sha256(
        json.dumps([_AMD_W4_SCHEMA, version_tag, num_layers, group_size], separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]


def save_amd_layer(
    path: Path,
    tensors: dict[str, torch.Tensor],
    norms: Mapping[str, torch.Tensor],
    group_size: int,
    qkv_sizes: tuple[int, ...],
) -> None:
    from safetensors.torch import save_file

    merged = dict(tensors)
    for k, v in norms.items():
        merged[f"norm::{k}"] = v.detach().to("cpu", torch.bfloat16, copy=True).contiguous()
    meta = {
        "schema": _AMD_W4_SCHEMA,
        "group_size": str(group_size),
        "qkv_sizes": ",".join(map(str, qkv_sizes)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        save_file(merged, str(tmp), metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_amd_layer(
    path: Path,
    backend: AmdZen3Backend,
    expected_gs: int,
) -> tuple[AmdW4TextWeights, dict[str, torch.Tensor]] | None:
    from safetensors import safe_open

    if not path.is_file():
        return None
    try:
        with safe_open(str(path), framework="pt", device="cpu") as h:
            meta = h.metadata() or {}
            if meta.get("schema") != _AMD_W4_SCHEMA or int(meta.get("group_size", "0")) != expected_gs:
                return None
            qkv_sizes = tuple(int(x) for x in meta["qkv_sizes"].split(","))
            load = lambda prefix: backend.load_sharded_linear(
                h.get_tensor(f"{prefix}_q"),
                h.get_tensor(f"{prefix}_s"),
                h.get_tensor(f"{prefix}_b"),
                expected_gs,
            )
            w4 = AmdW4TextWeights(
                qkv=load("qkv"),
                qkv_sizes=qkv_sizes,
                o_proj=load("o"),
                gate_up=load("gu"),
                down_proj=load("dn"),
            )
            norms = {
                key[len("norm::"):]: h.get_tensor(key).to("cpu", torch.bfloat16, copy=True)
                for key in h.keys()
                if key.startswith("norm::")
            }
            if not set(_NORM_KEYS).issubset(norms):
                w4.free()
                return None
            return w4, norms
    except Exception:
        log.warning("Failed reading cached AMD W4A16 layer %s; will rebuild", path, exc_info=True)
        return None


def pack_state_to_amd(
    backend: AmdZen3Backend,
    state: Mapping[str, Any],
    group_size: int = 128,
) -> tuple[AmdW4TextWeights, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Quantize and NUMA-shard one Qwen3-VL layer state dict into AMD Zen3 W4A16."""
    q_w = state["self_attn.q_proj.weight"].detach()
    k_w = state["self_attn.k_proj.weight"].detach()
    v_w = state["self_attn.v_proj.weight"].detach()
    qkv_sizes = (int(q_w.shape[0]), int(k_w.shape[0]), int(v_w.shape[0]))
    qkv_t = backend.quantize_pack_tensors(torch.cat((q_w, k_w, v_w), dim=0), group_size)
    o_t = backend.quantize_pack_tensors(state["self_attn.o_proj.weight"].detach(), group_size)
    gu_t = backend.quantize_pack_tensors(
        torch.cat((state["mlp.gate_proj.weight"].detach(), state["mlp.up_proj.weight"].detach()), dim=0),
        group_size,
    )
    dn_t = backend.quantize_pack_tensors(state["mlp.down_proj.weight"].detach(), group_size)
    w4 = AmdW4TextWeights(
        qkv=backend.load_sharded_linear(*qkv_t, group_size),
        qkv_sizes=qkv_sizes,
        o_proj=backend.load_sharded_linear(*o_t, group_size),
        gate_up=backend.load_sharded_linear(*gu_t, group_size),
        down_proj=backend.load_sharded_linear(*dn_t, group_size),
    )
    norms = {k: state[k].detach().to("cpu", torch.bfloat16, copy=True) for k in _NORM_KEYS if k in state}
    disk_tensors = {
        "qkv_q": qkv_t[0], "qkv_s": qkv_t[1], "qkv_b": qkv_t[2],
        "o_q": o_t[0], "o_s": o_t[1], "o_b": o_t[2],
        "gu_q": gu_t[0], "gu_s": gu_t[1], "gu_b": gu_t[2],
        "dn_q": dn_t[0], "dn_s": dn_t[1], "dn_b": dn_t[2],
    }
    return w4, norms, disk_tensors


def amd_decode_layer(
    backend: AmdZen3Backend,
    layer,
    w4: AmdW4TextWeights,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    keys_prefix: torch.Tensor,
    values_prefix: torch.Tensor,
    *,
    n_prefix: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute one Qwen3-VL decoder layer using AMD Zen3 NUMA-sharded W4A16 & fused AVX2 ops."""
    attn = layer.self_attn
    z = backend.rmsnorm_bf16(x, layer.input_layernorm.weight)
    qkv = backend.linear_bf16(z, w4.qkv)
    q, k, v = backend.qk_norm_rope_cat_bf16(
        qkv,
        attn.q_norm.weight,
        attn.k_norm.weight,
        cos,
        sin,
        keys_prefix,
        values_prefix,
        n_prefix=n_prefix,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
    )
    out = backend.sdpa_causal_gqa_bf16(q, k, v, n_prefix=n_prefix)
    backend.linear_bf16(out, w4.o_proj, out=x, add_residual=True)

    z = backend.rmsnorm_bf16(x, layer.post_attention_layernorm.weight)
    gu = backend.linear_bf16(z, w4.gate_up)
    act = backend.silu_mul_bf16(gu)
    backend.linear_bf16(act, w4.down_proj, out=x, add_residual=True)
    return x, k, v
