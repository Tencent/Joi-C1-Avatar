"""Unit & fault-injection tests for joi-avatar oneDNN VNNI hybrid and zero-hang NUMA TP=2."""

import os
from pathlib import Path
import signal
import tempfile
from threading import Event
import time
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from avatar.h3.prompt_cpu import (
    CpuTopology,
    PromptCPUConfig,
    SocketInfo,
    amd_kernel_cpu_supported,
    benchmark_qwen_cpu_backends,
    int4_source_fingerprint,
    onednn_u8s8_cpu_available,
    resolve_qwen_cpu_plan,
    save_tp2_shard_from_state,
    vnni_source_fingerprint,
)
from avatar.h3.qwen_tp2 import MAX_DECODE_L, QwenTP2Coordinator, TP2Error


def _make_layer_state(h: int, heads: int, kv_heads: int, hd: int, inter: int) -> dict[str, torch.Tensor]:
    return {
        "input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "self_attn.q_norm.weight": torch.ones(hd, dtype=torch.bfloat16),
        "self_attn.k_norm.weight": torch.ones(hd, dtype=torch.bfloat16),
        "self_attn.q_proj.weight": torch.randn(heads * hd, h, dtype=torch.bfloat16) * 0.02,
        "self_attn.k_proj.weight": torch.randn(kv_heads * hd, h, dtype=torch.bfloat16) * 0.02,
        "self_attn.v_proj.weight": torch.randn(kv_heads * hd, h, dtype=torch.bfloat16) * 0.02,
        "self_attn.o_proj.weight": torch.randn(h, heads * hd, dtype=torch.bfloat16) * 0.02,
        "mlp.gate_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16) * 0.02,
        "mlp.up_proj.weight": torch.randn(inter, h, dtype=torch.bfloat16) * 0.02,
        "mlp.down_proj.weight": torch.randn(h, inter, dtype=torch.bfloat16) * 0.02,
    }


def _rot(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


@torch.inference_mode()
def _run_bf16_states(states, x_3d, cos, sin, prefix_kv, n, heads, kv_heads, hd):
    x = x_3d.clone()
    L = x.shape[1]
    rep = heads // kv_heads
    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
    mask = torch.ones((L, n + L), dtype=torch.bool).tril(diagonal=n).repeat(rep, 1)
    for st, (pk, pv) in zip(states, prefix_kv, strict=True):
        z = F.rms_norm(x, (x.shape[-1],), st["input_layernorm.weight"], 1e-6)
        q = F.linear(z, st["self_attn.q_proj.weight"])
        k = F.linear(z, st["self_attn.k_proj.weight"])
        v = F.linear(z, st["self_attn.v_proj.weight"])
        q = F.rms_norm(q.view(1, L, heads, hd), (hd,), st["self_attn.q_norm.weight"], 1e-6).transpose(1, 2)
        k = F.rms_norm(k.view(1, L, kv_heads, hd), (hd,), st["self_attn.k_norm.weight"], 1e-6).transpose(1, 2)
        v = v.view(1, L, kv_heads, hd).transpose(1, 2)
        q = q * cos_u + _rot(q) * sin_u
        k = k * cos_u + _rot(k) * sin_u
        k = torch.cat((pk[:, :, :n], k), dim=2)
        v = torch.cat((pv[:, :, :n], v), dim=2)
        out = F.scaled_dot_product_attention(q.reshape(1, kv_heads, rep * L, hd), k, v, attn_mask=mask)
        out = out.reshape(1, heads, L, hd).transpose(1, 2).reshape(1, L, -1)
        x = x + F.linear(out, st["self_attn.o_proj.weight"])
        z = F.rms_norm(x, (x.shape[-1],), st["post_attention_layernorm.weight"], 1e-6)
        g = F.linear(z, st["mlp.gate_proj.weight"])
        u = F.linear(z, st["mlp.up_proj.weight"])
        x = x + F.linear(F.silu(g) * u, st["mlp.down_proj.weight"])
    return x[0]


class JoiAvatarVnniTP2Tests(unittest.TestCase):
    def test_plan_resolution_ram_tiers(self):
        gib = 1024**3
        # High-RAM host -> auto picks resident vnni_bf16 when available
        p_high = resolve_qwen_cpu_plan({"JOI_QWEN_RESIDENT": "auto"}, memory_bytes=(256 * gib, 128 * gib))
        self.assertTrue(p_high["resident"])
        if onednn_u8s8_cpu_available():
            self.assertEqual(p_high["quant"], "vnni_bf16")
        # Low-RAM host -> non-resident bf16, tp=1
        p_low = resolve_qwen_cpu_plan({"JOI_QWEN_RESIDENT": "auto"}, memory_bytes=(16 * gib, 8 * gib))
        self.assertFalse(p_low["resident"])
        self.assertEqual(p_low["numa_tp"], 1)

    def test_intel_and_amd_topology_and_isa_fingerprints(self):
        gib = 1024**3
        amd_topo = CpuTopology(
            vendor="amd",
            isa_tier="avx2",
            sockets=(
                SocketInfo(socket_id=0, numa_nodes=(0, 1), physical_cpus=tuple(range(0, 16))),
                SocketInfo(socket_id=1, numa_nodes=(2, 3), physical_cpus=tuple(range(16, 32))),
            ),
            node_to_socket={0: 0, 1: 0, 2: 1, 3: 1},
            node_physical_cpus={
                0: tuple(range(0, 8)),
                1: tuple(range(8, 16)),
                2: tuple(range(16, 24)),
                3: tuple(range(24, 32)),
            },
            all_physical_cpus=tuple(range(0, 32)),
            all_numa_nodes=(0, 1, 2, 3),
            flags=frozenset({"avx2", "fma", "f16c"}),
            arch="x86_64",
        )
        p_amd = resolve_qwen_cpu_plan(
            {"JOI_QWEN_RESIDENT": "1", "JOI_QWEN_CPU_QUANT": "auto"},
            memory_bytes=(128 * gib, 96 * gib),
            topology=amd_topo,
            gpu_numa_nodes=(),
        )
        self.assertEqual(p_amd["cpu_vendor"], "amd")
        self.assertEqual(p_amd["quant"], "int4")
        self.assertEqual(p_amd["cpu_kernel"], "amd_zen3")
        self.assertEqual(p_amd["numa_tp"], 1)
        self.assertEqual(p_amd["placement"], "interleave")

        # Fallback env forces ATen kernel cleanly on AMD
        p_amd_fb = resolve_qwen_cpu_plan(
            {"JOI_QWEN_RESIDENT": "1", "JOI_QWEN_CPU_QUANT": "int4", "JOI_QWEN_CPU_KERNEL": "aten"},
            memory_bytes=(128 * gib, 96 * gib),
            topology=amd_topo,
            gpu_numa_nodes=(),
        )
        self.assertEqual(p_amd_fb["cpu_kernel"], "aten")

        # Intel 2-socket AMX SNC1 topology keeps socket-0 placement & enables VNNI + TP=2
        intel_topo = CpuTopology(
            vendor="intel",
            isa_tier="amx",
            sockets=(
                SocketInfo(socket_id=0, numa_nodes=(0,), physical_cpus=tuple(range(0, 32))),
                SocketInfo(socket_id=1, numa_nodes=(1,), physical_cpus=tuple(range(32, 64))),
            ),
            node_to_socket={0: 0, 1: 1},
            node_physical_cpus={0: tuple(range(0, 32)), 1: tuple(range(32, 64))},
            all_physical_cpus=tuple(range(0, 64)),
            all_numa_nodes=(0, 1),
            flags=frozenset({"avx2", "fma", "f16c", "avx512_vnni", "avx512_bf16", "amx_bf16"}),
            arch="x86_64",
        )
        p_intel = resolve_qwen_cpu_plan(
            {"JOI_QWEN_RESIDENT": "1", "JOI_QWEN_CPU_QUANT": "auto"},
            memory_bytes=(256 * gib, 128 * gib),
            topology=intel_topo,
            gpu_numa_nodes=(),
        )
        self.assertEqual(p_intel["cpu_vendor"], "intel")
        self.assertEqual(p_intel["cpu_kernel"], "aten")
        self.assertEqual(p_intel["placement"], "socket:0")
        if onednn_u8s8_cpu_available():
            self.assertEqual(p_intel["quant"], "vnni_bf16")
            self.assertEqual(p_intel["numa_tp"], 2)

        # ISA-scoped cache keys stay distinct across Intel AMX vs AMD AVX2
        self.assertNotEqual(
            int4_source_fingerprint("v1", 50, 128, isa_tier="amx"),
            int4_source_fingerprint("v1", 50, 128, isa_tier="avx2"),
        )
        self.assertNotEqual(
            vnni_source_fingerprint("v1", 50, "vnni_bf16", 128, tp=2, isa_tier="amx"),
            vnni_source_fingerprint("v1", 50, "vnni_bf16", 128, tp=2, isa_tier="avx512_bf16"),
        )

    def test_amd_zen3_backend_accuracy_and_cache_roundtrip(self):
        from avatar.h3.prompt_cpu import detect_cpu_topology
        ok, _ = amd_kernel_cpu_supported(detect_cpu_topology())
        if not ok:
            self.skipTest("Host CPU/OS does not support AMD Zen3 AVX2+FMA+F16C native kernel")
        from avatar.h3.prompt_cpu_amd import (
            AmdZen3Backend,
            amd_decode_layer,
            amd_kernel_available,
            load_amd_layer,
            pack_state_to_amd,
            save_amd_layer,
        )
        if not amd_kernel_available():
            self.skipTest("g++ or native AMD Zen3 library unavailable on this host")

        torch.manual_seed(11)
        h, heads, kv_heads, hd, inter, n, L = 256, 8, 2, 32, 512, 16, 10
        st = _make_layer_state(h, heads, kv_heads, hd, inter)
        x = torch.randn(1, L, h, dtype=torch.bfloat16) * 0.5
        inv_f = 1.0 / (1e4 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(n, n + L, dtype=torch.float32)
        ang = torch.cat((torch.outer(pos, inv_f),) * 2, dim=-1)
        cos, sin = ang.cos().to(torch.bfloat16)[None], ang.sin().to(torch.bfloat16)[None]
        pk = torch.randn(1, kv_heads, n, hd, dtype=torch.bfloat16) * 0.3
        pv = torch.randn(1, kv_heads, n, hd, dtype=torch.bfloat16) * 0.3
        ref = _run_bf16_states([st], x, cos, sin, [(pk, pv)], n, heads, kv_heads, hd)

        cfg = PromptCPUConfig.from_environment({"JOI_QWEN_RESIDENT": "1", "JOI_QWEN_THREADS": "4", "JOI_QWEN_NUMA_NODE": "none"})
        backend = AmdZen3Backend(cfg)
        try:
            w4, norms, disk_tensors = pack_state_to_amd(backend, st, group_size=64)
            backend.register_weights(w4)

            class _DummyAttn:
                pass
            class _DummyLayer:
                pass
            layer = _DummyLayer()
            layer.input_layernorm = type("_N", (), {"weight": norms["input_layernorm.weight"]})()
            layer.post_attention_layernorm = type("_N", (), {"weight": norms["post_attention_layernorm.weight"]})()
            layer.self_attn = _DummyAttn()
            layer.self_attn.q_norm = type("_N", (), {"weight": norms["self_attn.q_norm.weight"]})()
            layer.self_attn.k_norm = type("_N", (), {"weight": norms["self_attn.k_norm.weight"]})()

            out_x, k_out, v_out = amd_decode_layer(
                backend, layer, w4, x.clone(), cos, sin, pk, pv,
                n_prefix=n, n_heads=heads, n_kv_heads=kv_heads, head_dim=hd,
            )
            self.assertEqual(tuple(k_out.shape), (1, kv_heads, n + L, hd))
            self.assertEqual(tuple(v_out.shape), (1, kv_heads, n + L, hd))
            cos_sim = F.cosine_similarity(ref.float().flatten(), out_x[0].float().flatten(), dim=0).item()
            self.assertGreater(cos_sim, 0.985)

            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "layer_00.safetensors"
                save_amd_layer(p, disk_tensors, norms, 64, w4.qkv_sizes)
                loaded = load_amd_layer(p, backend, 64)
                self.assertIsNotNone(loaded)
                w4_disk, norms_disk = loaded
                backend.register_weights(w4_disk)
                self.assertEqual(set(norms_disk.keys()), set(norms.keys()))
                out_disk, _, _ = amd_decode_layer(
                    backend, layer, w4_disk, x.clone(), cos, sin, pk, pv,
                    n_prefix=n, n_heads=heads, n_kv_heads=kv_heads, head_dim=hd,
                )
                self.assertTrue(torch.allclose(out_x.float(), out_disk.float(), atol=1e-3, rtol=1e-3))
        finally:
            backend.close()

    def test_benchmark_qwen_cpu_backends_report(self):
        rep = benchmark_qwen_cpu_backends(seq_len=8, hidden_dim=256, ffn_dim=512, group_size=64, repeats=2)
        self.assertTrue(rep["ok"])
        self.assertIn("selected", rep)
        self.assertIn("recommended_env", rep)
        self.assertIn("fallback_chain", rep)
        self.assertIn("bf16", [c["name"] for c in rep["candidates"]])
        self.assertIn("bf16_streaming", rep["fallback_chain"])

    @unittest.skipUnless(onednn_u8s8_cpu_available(), "oneDNN u8s8 not available on this host")
    def test_tp2_accuracy_cancel_and_timeout(self):
        torch.manual_seed(7)
        n_layers, h, heads, kv_heads, hd, inter, n, L = 2, 256, 8, 2, 32, 512, 16, 10
        states = [_make_layer_state(h, heads, kv_heads, hd, inter) for _ in range(n_layers)]
        x = torch.randn(1, L, h, dtype=torch.bfloat16) * 0.5
        inv_f = 1.0 / (1e4 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(n, n + L, dtype=torch.float32)
        ang = torch.cat((torch.outer(pos, inv_f),) * 2, dim=-1)
        cos, sin = ang.cos().to(torch.bfloat16)[None], ang.sin().to(torch.bfloat16)[None]
        prefix_kv = [
            (torch.randn(1, kv_heads, n, hd, dtype=torch.bfloat16) * 0.3,
             torch.randn(1, kv_heads, n, hd, dtype=torch.bfloat16) * 0.3)
            for _ in range(n_layers)
        ]
        ref = _run_bf16_states(states, x, cos, sin, prefix_kv, n, heads, kv_heads, hd)

        old_step = os.environ.get("JOI_QWEN_TP_STEP_TIMEOUT_S")
        os.environ["JOI_QWEN_TP_STEP_TIMEOUT_S"] = "0.6"
        try:
            with tempfile.TemporaryDirectory() as td:
                r0, r1 = Path(td) / "rank0", Path(td) / "rank1"
                for i, st in enumerate(states):
                    save_tp2_shard_from_state(r0 / f"layer_{i:02d}.safetensors", st, quant="vnni_bf16", group_size=64, tp_rank=0)
                    save_tp2_shard_from_state(r1 / f"layer_{i:02d}.safetensors", st, quant="vnni_bf16", group_size=64, tp_rank=1)
                tp2 = QwenTP2Coordinator(
                    r0_dir=r0, r1_dir=r1, quant="vnni_bf16", group_size=64,
                    n_layers=n_layers, hidden_dim=h, num_heads=heads, num_kv_heads=kv_heads,
                    head_dim=hd, rms_eps=1e-6, node0=0, node1=0, threads_per_rank=2,
                    worker_module="avatar.h3.qwen_tp2",
                )
                try:
                    out = tp2.decode_text(x, cos, sin, prefix_kv, n)
                    self.assertIsNotNone(out)
                    self.assertGreater(F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item(), 0.998)
                    # Freeze worker -> timeout fires fast, zero hang
                    os.kill(tp2._proc.pid, signal.SIGSTOP)
                    t0 = time.monotonic()
                    with self.assertRaises(TP2Error):
                        tp2.decode_text(x, cos, sin, prefix_kv, n)
                    self.assertLess(time.monotonic() - t0, 2.5)
                finally:
                    if tp2._proc is not None:
                        try:
                            os.kill(tp2._proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                    tp2.disable_and_close("done")
        finally:
            if old_step is None:
                os.environ.pop("JOI_QWEN_TP_STEP_TIMEOUT_S", None)
            else:
                os.environ["JOI_QWEN_TP_STEP_TIMEOUT_S"] = old_step


if __name__ == "__main__":
    unittest.main()
