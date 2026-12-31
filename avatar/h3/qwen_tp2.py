"""Zero-hang 2-socket NUMA TP=2 coordinator and Socket-1 worker for joi-avatar CPU Qwen decoding."""

from __future__ import annotations

import argparse
import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import logging
import mmap
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Event, Lock
from time import monotonic, perf_counter, sleep

import numpy as np
import torch
import torch.nn.functional as F

from .prompt_cpu import (
    HybridVnniTextWeights,
    Int4TextWeights,
    bind_current_thread_to_numa,
    int4_linear,
    load_tp2_shard_layer,
    vnni_down_linear,
    vnni_u8s8_linear,
)

log = logging.getLogger(__name__)

CTRL_READY = 0
CTRL_CMD = 1
CTRL_REQ_SEQ = 2
CTRL_ACK_SEQ = 3
CTRL_ERR = 4
CTRL_CANCEL = 5
CTRL_R0_STEP = 6
CTRL_R1_STEP = 7
CTRL_KV_ID = 8
CTRL_N = 9
CTRL_L = 10
CTRL_COLLECT = 11
CTRL_LAYER_IDX = 12
CTRL_BASE_STEP = 13
CTRL_COUNT = 32

CMD_IDLE = 0
CMD_REGISTER_KV = 1
CMD_DECODE = 2
CMD_SHUTDOWN = 3

MAX_DECODE_L = 512
MAX_COLLECT_L = 256
MAX_KV_LEN = 2048
MAX_KV_SLOTS = 16


class TP2Error(RuntimeError):
    """Raised when TP=2 worker crashes, times out, or reports an error (triggers TP=1 fallback)."""


class TP2Cancelled(Exception):
    """Raised when the active prompt update was cancelled via cancel.is_set()."""


def _align4k(n: int) -> int:
    return ((n + 4095) // 4096) * 4096


def _shm_layout(n_layers: int, hidden_dim: int, kv_heads_shard: int, head_dim: int) -> dict[str, int]:
    off = 0
    ctrl_off = off
    off = _align4k(off + CTRL_COUNT * 8)

    x0_off = off
    x0_elems = MAX_DECODE_L * hidden_dim
    off = _align4k(off + x0_elems * 2)

    cos_off = off
    cs_elems = MAX_DECODE_L * head_dim
    off = _align4k(off + cs_elems * 2)

    sin_off = off
    off = _align4k(off + cs_elems * 2)

    ar0_off = off
    ar_elems = 2 * MAX_DECODE_L * hidden_dim
    off = _align4k(off + ar_elems * 2)

    ar1_off = off
    off = _align4k(off + ar_elems * 2)

    kv_xfer_off = off
    kv_xfer_elems = 2 * kv_heads_shard * MAX_KV_LEN * head_dim
    off = _align4k(off + kv_xfer_elems * 2)

    collect_off = off
    collect_elems = n_layers * 2 * kv_heads_shard * MAX_COLLECT_L * head_dim
    off = _align4k(off + collect_elems * 2)

    return {
        "ctrl_off": ctrl_off,
        "x0_off": x0_off,
        "x0_elems": x0_elems,
        "cos_off": cos_off,
        "sin_off": sin_off,
        "cs_elems": cs_elems,
        "ar0_off": ar0_off,
        "ar1_off": ar1_off,
        "ar_elems": ar_elems,
        "kv_xfer_off": kv_xfer_off,
        "kv_xfer_elems": kv_xfer_elems,
        "collect_off": collect_off,
        "collect_elems": collect_elems,
        "total_bytes": off,
    }


def _pick_shm_path(required_bytes: int) -> Path:
    name = f"joi_avatar_tp2_{os.getpid()}_{secrets.token_hex(6)}.shm"
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir():
        try:
            usage = shutil.disk_usage(shm_dir)
            if usage.free >= required_bytes + 64 * 1024 * 1024:
                return shm_dir / name
        except OSError:
            pass
    return Path(tempfile.gettempdir()) / name


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_qog_linear(x: torch.Tensor, layer_w, which: str) -> torch.Tensor:
    if isinstance(layer_w, HybridVnniTextWeights):
        return vnni_u8s8_linear(x, getattr(layer_w, which))
    if isinstance(layer_w, Int4TextWeights):
        return int4_linear(x, getattr(layer_w, which))
    idx = {"qkv": 0, "o_proj": 2, "gate_up": 3}[which]
    return F.linear(x, layer_w[idx])


def _apply_down_linear(x: torch.Tensor, layer_w) -> torch.Tensor:
    if isinstance(layer_w, HybridVnniTextWeights):
        return vnni_down_linear(x, layer_w)
    if isinstance(layer_w, Int4TextWeights):
        return int4_linear(x, layer_w.down_proj)
    return F.linear(x, layer_w[4])


def _qkv_sizes(layer_w) -> tuple[int, ...]:
    if isinstance(layer_w, (HybridVnniTextWeights, Int4TextWeights)):
        return layer_w.qkv_sizes
    return layer_w[1]


def _set_pdeathsig() -> None:
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM)
    except Exception:
        pass


def _load_shard_layers(shard_dir: Path, n_layers: int, quant: str, group_size: int):
    if quant in ("vnni_bf16", "vnni_int4"):
        out = []
        for i in range(n_layers):
            res = load_tp2_shard_layer(
                shard_dir / f"layer_{i:02d}.safetensors",
                expected_quant=quant,
                expected_gs=group_size,
            )
            if res is None:
                raise RuntimeError(f"Missing or corrupt TP=2 shard layer {i} in {shard_dir}")
            out.append(res)
        return out

    def _load_one(i: int):
        res = load_tp2_shard_layer(
            shard_dir / f"layer_{i:02d}.safetensors",
            expected_quant=quant,
            expected_gs=group_size,
        )
        if res is None:
            raise RuntimeError(f"Missing or corrupt TP=2 shard layer {i} in {shard_dir}")
        return res

    with ThreadPoolExecutor(max_workers=min(16, n_layers), thread_name_prefix="qwen-tp2-load") as pool:
        return list(pool.map(_load_one, range(n_layers)))


class _ShmViews:
    def __init__(self, mm: mmap.mmap, layout: dict[str, int], *, n_layers: int, hidden_dim: int, kv_heads_shard: int, head_dim: int):
        self.mm = mm
        self.ctrl = np.frombuffer(mm, dtype=np.int64, count=CTRL_COUNT, offset=layout["ctrl_off"])
        self.x0 = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["x0_elems"], offset=layout["x0_off"]).view(MAX_DECODE_L, hidden_dim)
        self.cos = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["cs_elems"], offset=layout["cos_off"]).view(MAX_DECODE_L, head_dim)
        self.sin = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["cs_elems"], offset=layout["sin_off"]).view(MAX_DECODE_L, head_dim)
        self.ar0 = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["ar_elems"], offset=layout["ar0_off"]).view(2, MAX_DECODE_L, hidden_dim)
        self.ar1 = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["ar_elems"], offset=layout["ar1_off"]).view(2, MAX_DECODE_L, hidden_dim)
        self.kv_xfer = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["kv_xfer_elems"], offset=layout["kv_xfer_off"]).view(
            2, kv_heads_shard, MAX_KV_LEN, head_dim
        )
        self.collect = torch.frombuffer(mm, dtype=torch.bfloat16, count=layout["collect_elems"], offset=layout["collect_off"]).view(
            n_layers, 2, kv_heads_shard, MAX_COLLECT_L, head_dim
        )


def _forward_tp2_rank(
    *,
    rank: int,
    layers,
    prefix_kv_shard: list[tuple[torch.Tensor, torch.Tensor]],
    x_init: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    n: int,
    L: int,
    q_heads_shard: int,
    kv_heads_shard: int,
    head_dim: int,
    rms_eps: float,
    shm: _ShmViews,
    req_seq: int,
    base_step: int,
    step_timeout_s: float,
    req_deadline: float,
    stop: Event | None,
    proc: subprocess.Popen | None,
    parent_pid: int | None,
    collect_rank1: bool,
    collect_rank0_out: list[tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, int]:
    ctrl = shm.ctrl
    repeats = q_heads_shard // kv_heads_shard
    hidden_dim = x_init.shape[-1]
    cos = cos_2d[:L].view(1, 1, L, head_dim)
    sin = sin_2d[:L].view(1, 1, L, head_dim)
    mask_g = torch.ones((L, n + L), dtype=torch.bool).tril(diagonal=n).repeat(repeats, 1)

    x = x_init[:L].clone()
    step = base_step
    my_step_idx = CTRL_R0_STEP if rank == 0 else CTRL_R1_STEP
    peer_step_idx = CTRL_R1_STEP if rank == 0 else CTRL_R0_STEP
    my_ar = shm.ar0 if rank == 0 else shm.ar1
    peer_ar = shm.ar1 if rank == 0 else shm.ar0

    def _wait_peer(target_step: int) -> None:
        deadline = min(req_deadline, monotonic() + step_timeout_s)
        spins = 0
        while int(ctrl[peer_step_idx]) < target_step:
            if int(ctrl[CTRL_ERR]) != 0:
                raise TP2Error(f"TP=2 peer reported error at step {target_step}")
            if int(ctrl[CTRL_CANCEL]) == req_seq:
                raise TP2Cancelled()
            if stop is not None and stop.is_set():
                ctrl[CTRL_CANCEL] = req_seq
                raise TP2Cancelled()
            spins += 1
            if (spins & 1023) == 0:
                if proc is not None and proc.poll() is not None:
                    raise TP2Error(f"TP=2 worker exited unexpectedly (rc={proc.returncode}) at step {target_step}")
                if parent_pid is not None and os.getppid() != parent_pid:
                    raise TP2Error("TP=2 parent process disappeared")
                if monotonic() > deadline:
                    raise TP2Error(f"TP=2 AllReduce timeout after {step_timeout_s:.2f}s at step {target_step}")
                if spins > 4096:
                    sleep(0.0001)

    def _allreduce(partial_2d: torch.Tensor) -> torch.Tensor:
        nonlocal step
        step += 1
        slot = step & 1
        my_ar[slot, :L].copy_(partial_2d)
        ctrl[my_step_idx] = step
        _wait_peer(step)
        return partial_2d + peer_ar[slot, :L]

    for layer_idx, ((layer_w, norms), (pk, pv)) in enumerate(zip(layers, prefix_kv_shard, strict=True)):
        if stop is not None and stop.is_set():
            ctrl[CTRL_CANCEL] = req_seq
            raise TP2Cancelled()
        if int(ctrl[CTRL_CANCEL]) == req_seq:
            raise TP2Cancelled()
        if int(ctrl[CTRL_ERR]) != 0:
            raise TP2Error("TP=2 peer reported error")

        z = F.rms_norm(x, (hidden_dim,), norms["n1"], rms_eps)
        q, k, v = _apply_qog_linear(z, layer_w, "qkv").split(_qkv_sizes(layer_w), dim=-1)
        q = F.rms_norm(q.view(1, L, q_heads_shard, head_dim), (head_dim,), norms["qn"], rms_eps).transpose(1, 2)
        k = F.rms_norm(k.view(1, L, kv_heads_shard, head_dim), (head_dim,), norms["kn"], rms_eps).transpose(1, 2)
        v = v.view(1, L, kv_heads_shard, head_dim).transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        if collect_rank1 and L <= MAX_COLLECT_L:
            shm.collect[layer_idx, 0, :, :L, :].copy_(k[0])
            shm.collect[layer_idx, 1, :, :L, :].copy_(v[0])
        if collect_rank0_out is not None:
            collect_rank0_out.append((k, v))

        k_full = torch.cat((pk[:, :, :n], k), dim=2)
        v_full = torch.cat((pv[:, :, :n], v), dim=2)
        q_g = q.reshape(1, kv_heads_shard, repeats * L, head_dim)
        out = F.scaled_dot_product_attention(q_g, k_full, v_full, attn_mask=mask_g)
        out = out.reshape(1, q_heads_shard, L, head_dim).transpose(1, 2).reshape(L, -1)

        o_part = _apply_qog_linear(out, layer_w, "o_proj")
        x = x + _allreduce(o_part)

        z = F.rms_norm(x, (hidden_dim,), norms["n2"], rms_eps)
        gate, up = _apply_qog_linear(z, layer_w, "gate_up").chunk(2, dim=-1)
        dn_part = _apply_down_linear(F.silu(gate) * up, layer_w)
        x = x + _allreduce(dn_part)

    return x, step


class QwenTP2Coordinator:
    """Rank-0 coordinator managing the Socket-1 TP=2 helper subprocess with automatic fault recovery."""

    def __init__(
        self,
        *,
        r0_dir: Path,
        r1_dir: Path,
        quant: str,
        group_size: int,
        n_layers: int,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        node0: int,
        node1: int,
        threads_per_rank: int,
        worker_module: str = "avatar.h3.qwen_tp2",
    ):
        self.quant = quant
        self.group_size = group_size
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.q_heads_shard = num_heads // 2
        self.kv_heads_shard = num_kv_heads // 2
        self.head_dim = head_dim
        self.rms_eps = rms_eps
        self.node0 = node0
        self.node1 = node1
        self.threads_per_rank = threads_per_rank
        self.step_timeout_s = max(0.5, float(os.getenv("JOI_QWEN_TP_STEP_TIMEOUT_S", "5.0")))
        self.req_timeout_s = max(2.0, float(os.getenv("JOI_QWEN_TP_REQ_TIMEOUT_S", "30.0")))
        self.boot_timeout_s = max(10.0, float(os.getenv("JOI_QWEN_TP_BOOT_TIMEOUT_S", "90.0")))

        self._lock = Lock()
        self._healthy = False
        self._disabled_reason: str | None = None
        self._proc: subprocess.Popen | None = None
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._shm_path: Path | None = None
        self._shm: _ShmViews | None = None
        self._layers_r0 = None
        self._req_seq = 0
        self._step = 0
        self._next_kv_id = 1
        self._kv_cache: OrderedDict[tuple, tuple[int, list[tuple[torch.Tensor, torch.Tensor]]]] = OrderedDict()

        started = perf_counter()
        layout = _shm_layout(n_layers, hidden_dim, self.kv_heads_shard, head_dim)
        self._shm_path = _pick_shm_path(layout["total_bytes"])
        try:
            self._fd = os.open(str(self._shm_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            os.ftruncate(self._fd, layout["total_bytes"])
            self._mm = mmap.mmap(self._fd, layout["total_bytes"])
            self._shm = _ShmViews(
                self._mm,
                layout,
                n_layers=n_layers,
                hidden_dim=hidden_dim,
                kv_heads_shard=self.kv_heads_shard,
                head_dim=head_dim,
            )

            env = os.environ.copy()
            env.setdefault("OMP_PROC_BIND", "close")
            env.setdefault("OMP_PLACES", "cores")
            env.setdefault("GOMP_SPINCOUNT", "300000")
            env["OMP_NUM_THREADS"] = str(threads_per_rank)

            cmd = [
                sys.executable, "-u", "-m", worker_module,
                "--worker",
                "--shm", str(self._shm_path),
                "--shard-dir", str(r1_dir),
                "--quant", quant,
                "--group-size", str(group_size),
                "--layers", str(n_layers),
                "--hidden-dim", str(hidden_dim),
                "--num-heads", str(num_heads),
                "--num-kv-heads", str(num_kv_heads),
                "--head-dim", str(head_dim),
                "--rms-eps", str(rms_eps),
                "--numa-node", str(node1),
                "--threads", str(threads_per_rank),
                "--step-timeout", str(self.step_timeout_s),
                "--parent-pid", str(os.getpid()),
            ]
            if sys.platform == "linux" and shutil.which("numactl"):
                cmd = ["numactl", f"--cpunodebind={node1}", f"--membind={node1}", *cmd]
            self._proc = subprocess.Popen(cmd, env=env)
            atexit.register(self.close)

            self._layers_r0 = _load_shard_layers(r0_dir, n_layers, quant, group_size)

            deadline = monotonic() + self.boot_timeout_s
            while int(self._shm.ctrl[CTRL_READY]) == 0:
                if self._proc.poll() is not None:
                    raise TP2Error(f"TP=2 worker exited during startup (rc={self._proc.returncode})")
                if monotonic() > deadline:
                    raise TP2Error(f"TP=2 worker did not become ready within {self.boot_timeout_s:.1f}s")
                sleep(0.01)
            if int(self._shm.ctrl[CTRL_READY]) != 1:
                raise TP2Error("TP=2 worker reported initialization failure")

            self._healthy = True
            log.info(
                "Qwen NUMA TP=2 ready (quant=%s nodes=(%d,%d) threads=%d+%d shm=%.1fMiB boot=%.2fs)",
                quant, node0, node1, threads_per_rank, threads_per_rank,
                layout["total_bytes"] / 1024**2, perf_counter() - started,
            )
        except Exception:
            self.close()
            raise

    @property
    def healthy(self) -> bool:
        return bool(self._healthy and self._proc is not None and self._proc.poll() is None)

    def _kv_fingerprint(self, source: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple:
        k0, v0 = source[0]
        kl, vl = source[-1]
        return (id(source), len(source), k0.data_ptr(), v0.data_ptr(), kl.data_ptr(), vl.data_ptr(), int(k0.shape[2]))

    def _wait_ack(self, target_seq: int, timeout_s: float) -> None:
        assert self._shm is not None
        ctrl = self._shm.ctrl
        deadline = monotonic() + timeout_s
        spins = 0
        while int(ctrl[CTRL_ACK_SEQ]) < target_seq:
            if int(ctrl[CTRL_ERR]) != 0:
                raise TP2Error(f"TP=2 worker error while waiting for ack {target_seq}")
            spins += 1
            if (spins & 1023) == 0:
                if self._proc is not None and self._proc.poll() is not None:
                    raise TP2Error(f"TP=2 worker exited (rc={self._proc.returncode}) while waiting for ack {target_seq}")
                if monotonic() > deadline:
                    raise TP2Error(f"TP=2 ack timeout after {timeout_s:.2f}s for seq {target_seq}")
                if spins > 4096:
                    sleep(0.0002)
        if int(ctrl[CTRL_ERR]) != 0:
            raise TP2Error(f"TP=2 worker returned error status for seq {target_seq}")

    def _ensure_kv_registered(self, source: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[int, list[tuple[torch.Tensor, torch.Tensor]]]:
        assert self._shm is not None
        fp = self._kv_fingerprint(source)
        cached = self._kv_cache.get(fp)
        if cached is not None:
            self._kv_cache.move_to_end(fp)
            return cached

        kv_len = int(source[0][0].shape[2])
        if kv_len > MAX_KV_LEN:
            raise TP2Error(f"KV length {kv_len} exceeds TP=2 MAX_KV_LEN={MAX_KV_LEN}")

        kv_id = self._next_kv_id
        self._next_kv_id += 1
        r0_shard: list[tuple[torch.Tensor, torch.Tensor]] = []
        ctrl = self._shm.ctrl
        half = self.kv_heads_shard

        self._req_seq += 1
        seq = self._req_seq
        base_step = max(self._step, int(ctrl[CTRL_R0_STEP]), int(ctrl[CTRL_R1_STEP]))
        self._step = base_step
        ctrl[CTRL_ERR] = 0
        ctrl[CTRL_BASE_STEP] = base_step
        ctrl[CTRL_KV_ID] = kv_id
        ctrl[CTRL_N] = kv_len
        ctrl[CTRL_CMD] = CMD_REGISTER_KV
        ctrl[CTRL_REQ_SEQ] = seq

        for layer_idx, (k, v) in enumerate(source):
            r0_shard.append((k[:, :half].contiguous(), v[:, :half].contiguous()))
            self._shm.kv_xfer[0, :, :kv_len, :].copy_(k[0, half:])
            self._shm.kv_xfer[1, :, :kv_len, :].copy_(v[0, half:])
            self._step += 1
            ctrl[CTRL_LAYER_IDX] = layer_idx
            ctrl[CTRL_R0_STEP] = self._step
            deadline = monotonic() + self.step_timeout_s
            spins = 0
            while int(ctrl[CTRL_R1_STEP]) < self._step:
                if int(ctrl[CTRL_ERR]) != 0:
                    raise TP2Error(f"TP=2 worker error registering KV layer {layer_idx}")
                spins += 1
                if (spins & 1023) == 0:
                    if self._proc is not None and self._proc.poll() is not None:
                        raise TP2Error(f"TP=2 worker died registering KV layer {layer_idx}")
                    if monotonic() > deadline:
                        raise TP2Error(f"TP=2 timeout registering KV layer {layer_idx}")
                    if spins > 4096:
                        sleep(0.0001)

        self._wait_ack(seq, self.step_timeout_s)
        self._kv_cache[fp] = (kv_id, r0_shard)
        while len(self._kv_cache) > MAX_KV_SLOTS:
            self._kv_cache.popitem(last=False)
        return kv_id, r0_shard

    @torch.inference_mode()
    def decode_text(
        self,
        x_3d: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        source: list[tuple[torch.Tensor, torch.Tensor]],
        n: int,
        stop: Event | None = None,
        collect: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor | None:
        L = int(x_3d.shape[1])
        if L <= 0 or L > MAX_DECODE_L or (n + L) > MAX_KV_LEN:
            raise TP2Error(f"Request (n={n}, L={L}) exceeds TP=2 bounds ({MAX_KV_LEN}, {MAX_DECODE_L})")
        if collect is not None and L > MAX_COLLECT_L:
            raise TP2Error(f"Collect L={L} exceeds TP=2 MAX_COLLECT_L={MAX_COLLECT_L}")

        with self._lock:
            if not self.healthy or self._shm is None or self._layers_r0 is None:
                raise TP2Error(f"TP=2 coordinator unavailable ({self._disabled_reason or 'not ready'})")
            if stop is not None and stop.is_set():
                return None

            kv_id, r0_shard = self._ensure_kv_registered(source)
            ctrl = self._shm.ctrl

            x_2d = x_3d[0].to(torch.bfloat16, copy=False).contiguous()
            cos_2d = cos.reshape(L, self.head_dim).to(torch.bfloat16, copy=False).contiguous()
            sin_2d = sin.reshape(L, self.head_dim).to(torch.bfloat16, copy=False).contiguous()
            self._shm.x0[:L].copy_(x_2d)
            self._shm.cos[:L].copy_(cos_2d)
            self._shm.sin[:L].copy_(sin_2d)

            self._req_seq += 1
            seq = self._req_seq
            base_step = max(self._step, int(ctrl[CTRL_R0_STEP]), int(ctrl[CTRL_R1_STEP]))
            self._step = base_step
            ctrl[CTRL_ERR] = 0
            ctrl[CTRL_BASE_STEP] = base_step
            ctrl[CTRL_KV_ID] = kv_id
            ctrl[CTRL_N] = n
            ctrl[CTRL_L] = L
            ctrl[CTRL_COLLECT] = 1 if collect is not None else 0
            ctrl[CTRL_CMD] = CMD_DECODE
            ctrl[CTRL_REQ_SEQ] = seq

            req_deadline = monotonic() + self.req_timeout_s
            r0_new_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if collect is not None else None
            try:
                out_2d, self._step = _forward_tp2_rank(
                    rank=0,
                    layers=self._layers_r0,
                    prefix_kv_shard=r0_shard,
                    x_init=x_2d,
                    cos_2d=cos_2d,
                    sin_2d=sin_2d,
                    n=n,
                    L=L,
                    q_heads_shard=self.q_heads_shard,
                    kv_heads_shard=self.kv_heads_shard,
                    head_dim=self.head_dim,
                    rms_eps=self.rms_eps,
                    shm=self._shm,
                    req_seq=seq,
                    base_step=self._step,
                    step_timeout_s=self.step_timeout_s,
                    req_deadline=req_deadline,
                    stop=stop,
                    proc=self._proc,
                    parent_pid=None,
                    collect_rank1=False,
                    collect_rank0_out=r0_new_kv,
                )
            except TP2Cancelled:
                try:
                    self._wait_ack(seq, min(2.0, self.step_timeout_s))
                except TP2Error:
                    self.disable_and_close("cancel ack timeout")
                return None

            self._wait_ack(seq, self.step_timeout_s)
            if not torch.isfinite(out_2d).all():
                raise TP2Error("TP=2 produced non-finite hidden states")

            if collect is not None and r0_new_kv is not None:
                for layer_idx, ((pk_full, pv_full), (k0_new, v0_new)) in enumerate(
                    zip(source, r0_new_kv, strict=True)
                ):
                    k1_new = self._shm.collect[layer_idx, 0, :, :L, :].unsqueeze(0)
                    v1_new = self._shm.collect[layer_idx, 1, :, :L, :].unsqueeze(0)
                    k_new = torch.cat((k0_new, k1_new), dim=1)
                    v_new = torch.cat((v0_new, v1_new), dim=1)
                    collect.append(
                        (
                            torch.cat((pk_full[:, :, :n], k_new), dim=2),
                            torch.cat((pv_full[:, :, :n], v_new), dim=2),
                        )
                    )
            return out_2d.contiguous()

    def disable_and_close(self, reason: str = "") -> None:
        self._healthy = False
        self._disabled_reason = reason or "disabled"
        self.close()

    def close(self) -> None:
        self._healthy = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if self._shm is not None and proc.poll() is None:
                    self._req_seq += 1
                    self._shm.ctrl[CTRL_CMD] = CMD_SHUTDOWN
                    self._shm.ctrl[CTRL_REQ_SEQ] = self._req_seq
                    proc.wait(timeout=2.0)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
        self._shm = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None
        if self._shm_path is not None:
            try:
                self._shm_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._shm_path = None
        self._layers_r0 = None
        self._kv_cache.clear()


def _run_worker(args) -> int:
    _set_pdeathsig()
    try:
        bind_current_thread_to_numa(args.numa_node)
    except Exception as exc:
        log.warning("TP=2 worker NUMA bind to node %d failed: %s", args.numa_node, exc)
    torch.set_num_threads(max(1, args.threads))

    kv_heads_shard = args.num_kv_heads // 2
    q_heads_shard = args.num_heads // 2
    layout = _shm_layout(args.layers, args.hidden_dim, kv_heads_shard, args.head_dim)
    fd = os.open(args.shm, os.O_RDWR)
    mm = mmap.mmap(fd, layout["total_bytes"])
    shm = _ShmViews(
        mm,
        layout,
        n_layers=args.layers,
        hidden_dim=args.hidden_dim,
        kv_heads_shard=kv_heads_shard,
        head_dim=args.head_dim,
    )
    ctrl = shm.ctrl
    try:
        layers = _load_shard_layers(Path(args.shard_dir), args.layers, args.quant, args.group_size)
        ctrl[CTRL_READY] = 1
    except Exception:
        log.exception("TP=2 worker failed loading shard from %s", args.shard_dir)
        ctrl[CTRL_READY] = -1
        return 1

    kv_store: OrderedDict[int, list[tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()
    req_seen = 0
    parent_pid = args.parent_pid

    try:
        while True:
            while int(ctrl[CTRL_REQ_SEQ]) == req_seen:
                if parent_pid > 0 and os.getppid() != parent_pid:
                    return 0
                sleep(0.0002)

            req_seen = int(ctrl[CTRL_REQ_SEQ])
            cmd = int(ctrl[CTRL_CMD])
            if cmd == CMD_SHUTDOWN:
                ctrl[CTRL_ACK_SEQ] = req_seen
                return 0

            try:
                step = int(ctrl[CTRL_BASE_STEP])
                if cmd == CMD_REGISTER_KV:
                    kv_id = int(ctrl[CTRL_KV_ID])
                    kv_len = int(ctrl[CTRL_N])
                    entry: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for layer_idx in range(args.layers):
                        step += 1
                        deadline = monotonic() + args.step_timeout
                        spins = 0
                        while int(ctrl[CTRL_R0_STEP]) < step:
                            spins += 1
                            if (spins & 1023) == 0:
                                if parent_pid > 0 and os.getppid() != parent_pid:
                                    return 0
                                if monotonic() > deadline:
                                    raise TP2Error(f"Worker timeout waiting for KV layer {layer_idx}")
                                if spins > 4096:
                                    sleep(0.0001)
                        k_local = shm.kv_xfer[0, :, :kv_len, :].unsqueeze(0).clone()
                        v_local = shm.kv_xfer[1, :, :kv_len, :].unsqueeze(0).clone()
                        entry.append((k_local, v_local))
                        ctrl[CTRL_R1_STEP] = step
                    kv_store[kv_id] = entry
                    kv_store.move_to_end(kv_id)
                    while len(kv_store) > MAX_KV_SLOTS:
                        kv_store.popitem(last=False)
                    ctrl[CTRL_ACK_SEQ] = req_seen

                elif cmd == CMD_DECODE:
                    kv_id = int(ctrl[CTRL_KV_ID])
                    n = int(ctrl[CTRL_N])
                    L = int(ctrl[CTRL_L])
                    collect_flag = int(ctrl[CTRL_COLLECT]) == 1
                    prefix_shard = kv_store.get(kv_id)
                    if prefix_shard is None:
                        raise TP2Error(f"Unknown kv_id={kv_id} on TP=2 worker")
                    kv_store.move_to_end(kv_id)
                    with torch.inference_mode():
                        try:
                            _, step = _forward_tp2_rank(
                                rank=1,
                                layers=layers,
                                prefix_kv_shard=prefix_shard,
                                x_init=shm.x0,
                                cos_2d=shm.cos,
                                sin_2d=shm.sin,
                                n=n,
                                L=L,
                                q_heads_shard=q_heads_shard,
                                kv_heads_shard=kv_heads_shard,
                                head_dim=args.head_dim,
                                rms_eps=args.rms_eps,
                                shm=shm,
                                req_seq=req_seen,
                                base_step=step,
                                step_timeout_s=args.step_timeout,
                                req_deadline=monotonic() + max(args.step_timeout * 6.0, 30.0),
                                stop=None,
                                proc=None,
                                parent_pid=parent_pid,
                                collect_rank1=collect_flag,
                                collect_rank0_out=None,
                            )
                        except TP2Cancelled:
                            pass
                    ctrl[CTRL_ACK_SEQ] = req_seen
                else:
                    raise TP2Error(f"Unknown TP=2 command {cmd}")
            except Exception:
                log.exception("TP=2 worker failed on req_seq=%d cmd=%d", req_seen, cmd)
                ctrl[CTRL_ERR] = 1
                ctrl[CTRL_ACK_SEQ] = req_seen
                return 1
    finally:
        try:
            mm.close()
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="joi-avatar Qwen NUMA TP=2 helper worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--shm", required=True)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--quant", required=True)
    parser.add_argument("--group-size", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--num-heads", type=int, required=True)
    parser.add_argument("--num-kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--rms-eps", type=float, required=True)
    parser.add_argument("--numa-node", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--step-timeout", type=float, default=5.0)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args(argv)
    return _run_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
