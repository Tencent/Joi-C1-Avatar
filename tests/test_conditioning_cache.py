"""CPU regression checks for the shared input preparation and causal caches."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from avatar.conditioning_cache import FeatureCache, TensorLRU, asset_version, key_for, tensor_digest
from avatar.h3.audio_conditioning import AudioStream
from avatar.h3.model import PackedSequenceBuilder
from avatar.h3.prompt_cache import shared_length, text_layer
from avatar.h3.prompt_cpu import fuse_layer
from avatar.h3.pcm_stream import PCMFormat, RollingPCM
from avatar.h3.vae import MiniMaxH3AudioVAE, channel_stats


class CacheTests(unittest.TestCase):
    def test_shared_disk_ram_and_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "config.json"
            model.write_text('{"version":1}')
            version = asset_version(model)
            store = FeatureCache(root / "features", disk_bytes=1024**2, ram_bytes=1024**2, entries=2)
            key = key_for("image", version, "a")
            expected = {"latent": torch.randn(2, 3, dtype=torch.bfloat16)}
            store.write(key, expected)
            self.assertEqual(store.read(key)[1], "ram")
            other = FeatureCache(root / "features", disk_bytes=1024**2, entries=2)
            result, source = other.read(key)
            self.assertEqual(source, "disk")
            self.assertTrue(torch.equal(result["latent"], expected["latent"]))
            other.path(key).write_bytes(b"bad")
            self.assertIsNone(other.read(key))
            store.write(key, expected)
            store.write(key_for("audio", "b"), expected)
            store.write(key_for("prompt", "c"), expected)
            self.assertIsNone(other.read(key))
            model.write_text('{"version":2}')
            self.assertNotEqual(version, asset_version(model))

    def test_tensor_content_and_storage_identity(self):
        source = torch.arange(24).view(2, 3, 4).float()
        self.assertEqual(tensor_digest(source), tensor_digest(source.clone()))
        self.assertNotEqual(tensor_digest(source), tensor_digest(source.view(2, 12)))
        self.assertNotEqual(tensor_digest(source), tensor_digest(source.double()))

    def test_async_write_and_on_demand_disk_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "features"
            store = FeatureCache(root, disk_bytes=8 * 1024**2, ram_bytes=8 * 1024, entries=16)
            k1 = key_for("h3-prefix", "a")
            k2 = key_for("h3-prefix", "b")
            t1 = {"kv0": torch.randint(0, 255, (64, 64), dtype=torch.uint8)}  # 4 KiB
            t2 = {"kv0": torch.randint(0, 255, (64, 96), dtype=torch.uint8)}  # 6 KiB -> evicts k1 from 8 KiB RAM!
            store.write_async(k1, t1)
            self.assertEqual(store.read(k1)[1], "ram")
            store.write_async(k2, t2)
            store.flush()
            # k1 was evicted from bounded RAM LRU -> must reload transparently from disk!
            got1, src1 = store.read(k1)
            self.assertEqual(src1, "disk")
            self.assertTrue(torch.equal(got1["kv0"], t1["kv0"]))

    def test_qwen_cpu_int4_plan_and_linear_roundtrip(self):
        from avatar.h3.prompt_cpu import (
            int4_cpu_available,
            int4_linear,
            load_int4_layer,
            pack_layer_to_int4,
            pack_linear_int4,
            resolve_qwen_cpu_plan,
            save_int4_layer,
        )

        gib = 1024**3
        if int4_cpu_available():
            plan32 = resolve_qwen_cpu_plan({"JOI_QWEN_CPU_QUANT": "int4"}, memory_bytes=(32 * gib, 22 * gib))
            self.assertEqual(plan32["quant"], "int4")
            self.assertTrue(plan32["resident"])
            self.assertEqual(plan32["dtype"], "bf16")
            self.assertEqual(plan32["int4_group_size"], 128)

            torch.manual_seed(0)
            x = torch.randn(1, 5, 128, dtype=torch.bfloat16)
            w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            w4 = pack_linear_int4(w, group_size=64)
            out = int4_linear(x, w4)
            ref = torch.nn.functional.linear(x, w)
            cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
            self.assertGreater(cos, 0.99)

            # Verify per-layer int4 safetensors disk cache roundtrip
            class _BigTinyLayer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.input_layernorm = nn.LayerNorm(128)
                    self.post_attention_layernorm = nn.LayerNorm(128)
                    self.self_attn = nn.Module()
                    self.self_attn.q_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
                    self.self_attn.k_proj = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
                    self.self_attn.v_proj = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
                    self.self_attn.o_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
                    self.self_attn.q_norm = nn.LayerNorm(32)
                    self.self_attn.k_norm = nn.LayerNorm(32)
                    self.mlp = nn.Module()
                    self.mlp.gate_proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
                    self.mlp.up_proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
                    self.mlp.down_proj = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)

            blk = _BigTinyLayer().eval()
            lw4 = pack_layer_to_int4(blk, group_size=64)
            with tempfile.TemporaryDirectory() as folder:
                p = Path(folder) / "layer_00.safetensors"
                save_int4_layer(p, lw4, {"input_layernorm.weight": blk.input_layernorm.weight})
                reloaded, norms = load_int4_layer(p, 64)
                self.assertTrue(torch.equal(reloaded.qkv.packed, lw4.qkv.packed))
                self.assertIn("input_layernorm.weight", norms)


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(16)
        self.post_attention_layernorm = nn.LayerNorm(16)
        self.self_attn = nn.Module()
        for name, width in (("q", 16), ("k", 8), ("v", 8)):
            setattr(self.self_attn, f"{name}_proj", nn.Linear(16, width, bias=False))
        self.self_attn.q_norm = nn.LayerNorm(4)
        self.self_attn.k_norm = nn.LayerNorm(4)
        self.self_attn.o_proj = nn.Linear(16, 16, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(16, 32, bias=False)
        self.mlp.up_proj = nn.Linear(16, 32, bias=False)
        self.mlp.down_proj = nn.Linear(32, 16, bias=False)
        self.mlp.forward = lambda z: self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(z)) * self.mlp.up_proj(z))


class PromptTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_causal_suffix_and_fused_projection(self):
        torch.manual_seed(42)
        layer = TinyLayer().eval()
        value = torch.randn(1, 9, 16)
        angles = torch.randn(1, 9, 4)
        cos, sin = angles.cos(), angles.sin()
        args = dict(heads=4, kv_heads=2, head_dim=4)
        full, _, _ = text_layer(layer, value, cos, sin, **args)
        initial, k, v = text_layer(layer, value[:, :5], cos[:, :5], sin[:, :5], **args)
        fuse_layer(layer)
        suffix, _, _ = text_layer(layer, value[:, 5:], cos[:, 5:], sin[:, 5:], (k, v), **args)
        torch.testing.assert_close(torch.cat((initial, suffix), dim=1), full, rtol=1e-5, atol=2e-6)
        self.assertEqual(shared_length(torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 9])), 2)

    def test_qwen_cpu_auto_resident_and_fused_policy(self):
        from avatar.h3.prompt_cpu import PromptCPUConfig, resolve_qwen_cpu_plan

        gib = 1024**3
        # 1. Consumer 32 GiB and 64 GiB hosts stay streaming by default in auto mode.
        low32 = resolve_qwen_cpu_plan({}, memory_bytes=(32 * gib, 24 * gib))
        self.assertFalse(low32["resident"])
        self.assertEqual(low32["resident_mode"], "auto")
        self.assertFalse(low32["fused"])
        self.assertLessEqual(low32["threads"], 8)

        low64 = resolve_qwen_cpu_plan({}, memory_bytes=(64 * gib, 52 * gib))
        self.assertFalse(low64["resident"])
        self.assertFalse(low64["fused"])

        # 2. High-RAM >= 90 GiB total AND >= 60 GiB available auto-enables resident + BF16 fused + up to 32 threads.
        hi96 = PromptCPUConfig.from_environment({}, memory_bytes=(94 * gib, 72 * gib))
        self.assertTrue(hi96.resident)
        self.assertEqual(hi96.resident_mode, "auto")
        self.assertTrue(hi96.fused)
        self.assertEqual(hi96.dtype, torch.bfloat16)
        self.assertEqual(hi96.total_ram_gib, 94.0)
        self.assertEqual(hi96.available_ram_gib, 72.0)

        # 3. High total RAM under memory pressure (< 60 GiB free, e.g. container/cgroup) stays non-resident.
        pressured = resolve_qwen_cpu_plan({}, memory_bytes=(128 * gib, 45 * gib))
        self.assertFalse(pressured["resident"])
        self.assertFalse(pressured["fused"])

        # 4. Explicit overrides work in both directions, and invalid values fail fast.
        forced_on = PromptCPUConfig.from_environment(
            {"JOI_QWEN_RESIDENT": "1"}, memory_bytes=(64 * gib, 55 * gib)
        )
        self.assertTrue(forced_on.resident)
        self.assertEqual(forced_on.resident_mode, "on")
        self.assertTrue(forced_on.fused)
        self.assertEqual(forced_on.dtype, torch.bfloat16)

        forced_off = PromptCPUConfig.from_environment(
            {"JOI_QWEN_RESIDENT": "0"}, memory_bytes=(256 * gib, 200 * gib)
        )
        self.assertFalse(forced_off.resident)
        self.assertEqual(forced_off.resident_mode, "off")
        self.assertFalse(forced_off.fused)

        with self.assertRaises(ValueError):
            resolve_qwen_cpu_plan({"JOI_QWEN_RESIDENT": "maybe"}, memory_bytes=(128 * gib, 90 * gib))


class AudioTests(unittest.TestCase):
    def test_demand_only_silence_satisfies_pcm_windows(self):
        for rate in (24000, 32000):
            for chunks, tokens in ((2, None), (0, 6)):
                with self.subTest(rate=rate, chunks=chunks, tokens=tokens):
                    stream = RollingPCM(PCMFormat(rate), lookahead_chunks=chunks, lookahead_tokens=tokens)
                    sent = 0
                    for index in range(12):
                        demand = stream.request_window()
                        target = demand["required_until_sample"]
                        self.assertLessEqual(target, demand["allowed_until_sample"])
                        while sent < target:
                            count = min(701, target - sent)
                            stream.append(sent, bytes(2 * count))
                            sent += count
                        frame = stream.prepare()
                        self.assertIsNotNone(frame)
                        self.assertEqual(frame.index, index)
                        self.assertGreaterEqual(frame.encode_stop, frame.stop)
                        if tokens is not None:
                            self.assertEqual(frame.encode_stop - frame.stop, tokens)
                    self.assertLess(stream.original.value.shape[-1], stream.capacity)
                    stream.end(sent)
                    tail = []
                    while (frame := stream.prepare()) is not None:
                        tail.append(frame)
                    self.assertTrue(tail)
                    self.assertTrue(tail[-1].final)

    @torch.inference_mode()
    def test_full_and_incremental_audio(self):
        torch.manual_seed(7)
        model = MiniMaxH3AudioVAE(
            encoder_dim=2, encoder_rates=(2, 2), latent_dim=8, latent_channels=2,
            num_attention_heads=2, decoder_dim=8, decoder_rates=(2,), decoder_kernel_sizes=(4,),
            resblock_kernel_sizes=(3,), resblock_dilation_sizes=((1, 3, 5),),
            latents_mean=(0., 0.), latents_std=(1., 1.),
        ).eval()
        waveform = torch.randn(2, 4 * 160)
        original = model.encode(waveform[:, None]).mode()
        original = (original - channel_stats(model.latents_mean, original)) / channel_stats(model.latents_std, original)
        for layer in model.encoder.modules():
            if hasattr(layer, "weight_g") and hasattr(layer, "weight_v"):
                torch.nn.utils.remove_weight_norm(layer)
        full = model.encode_audio(waveform)
        torch.testing.assert_close(full, original, rtol=0, atol=0)
        cache = TensorLRU(64 * 1024**2, 64)
        results = []
        for trial in range(2):
            stream = AudioStream(model, torch.device("cpu"), cache)
            chunks = []
            for start, stop in ((0, 29), (29, 57), (57, 85), (85, 113), (113, 141), (141, 160)):
                left, right = stream.window_bounds(start, stop)
                window = waveform[:, left:right]
                chunks.append(stream.push_window(window, start, stop, final=right > waveform.shape[-1]))
                if trial:
                    self.assertTrue(stream.last_conv_hit)
            results.append(torch.cat(chunks, dim=-1))
        torch.testing.assert_close(results[0], full, rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.equal(results[0], results[1]))

    def test_token_lookahead_keeps_channels(self):
        shape, audio = (1, 24, 15, 18, 32), (2, 32, 85)
        tags = torch.zeros(8, dtype=torch.long)
        _, *packs = PackedSequenceBuilder.build_ar_inference(
            tags, shape, audio, 5, ref_blocks=[], audio_lookahead_tokens=6,
        )
        self.assertEqual([len(p["lookahead_audio_indices"]) for p in packs], [12, 12, 0])
        with self.assertRaises(ValueError):
            PackedSequenceBuilder.build_ar_inference(
                tags, shape, audio, 5, ref_blocks=[], audio_lookahead_chunks=2, audio_lookahead_tokens=6,
            )

    def test_rolling_pcm_silence_rewind_and_resampler_parity(self):
        import numpy as np

        for rate in (24000, 32000):
            for offset in (0, 1):
                with self.subTest(rate=rate, offset=offset):
                    stream = RollingPCM(
                        PCMFormat(rate), lookahead_chunks=0, lookahead_tokens=6,
                        buffer_seconds=5.0, supports_rewind=True, rewind_chunk_offset=offset,
                    )
                    ref = RollingPCM(PCMFormat(rate), lookahead_chunks=0, lookahead_tokens=6, buffer_seconds=5.0)
                    silence = bytes(2 * (rate * 4))
                    stream.append(0, silence, silence=True, rewind_epoch=0)
                    w0 = stream.prepare()
                    self.assertIsNotNone(w0)
                    self.assertTrue(stream.accept_batch(w0.rewind_seq, 0, 13))
                    w1 = stream.prepare()
                    self.assertIsNotNone(w1)
                    # Roll back to earliest rollback chunk (offset=0 -> chunk 0, offset=1 -> chunk 1).
                    t = np.arange(int(rate * 2.5), dtype=np.float64)
                    speech = (np.sin(2 * np.pi * 440.0 * t / rate) * 12000).astype(np.int16).tobytes()
                    stream.append(0, speech, silence=False, rewind_epoch=1)
                    cred = stream.credit()
                    self.assertEqual(cred["epoch"], 1)
                    rb = stream.consume_rollback()
                    self.assertEqual(rb, offset)
                    eb = cred["epoch_base"]
                    ref.append(0, bytes(2 * eb) + speech)
                    ref.end(eb + int(rate * 2.5))
                    stream.end(int(rate * 2.5), rewind_epoch=1)
                    for idx in range(offset):
                        self.assertIsNotNone(ref.prepare())
                    w_new = stream.prepare()
                    w_ref = ref.prepare()
                    self.assertIsNotNone(w_new)
                    self.assertEqual(w_new.index, offset)
                    self.assertEqual(w_ref.index, offset)
                    diff = (w_new.waveform - w_ref.waveform).abs().max().item()
                    self.assertLessEqual(diff, 1e-6)
                    self.assertTrue(torch.equal(w_new.pcm, w_ref.pcm))

    def test_dis_splice_bridge_and_timeout_fallback(self):
        import time as _time
        from unittest.mock import patch
        import numpy as np
        from avatar.h3 import dis_splice

        anchor = np.zeros((256, 192, 3), dtype=np.uint8)
        anchor[60:180, 50:120] = (180, 120, 80)
        targets = np.zeros((8, 256, 192, 3), dtype=np.uint8)
        for k in range(8):
            targets[k, 60:180, 56 + k : 126 + k] = (180, 120, 80)
        bridged, _, ok = dis_splice.dis_splice_bridge(anchor, targets, count=5, timeout_s=1.0)
        self.assertTrue(ok)
        self.assertEqual(tuple(bridged.shape), targets.shape)
        torch.testing.assert_close(bridged[5:], torch.from_numpy(targets[5:]))

        def slow(*args, **kwargs):
            _time.sleep(0.25)
            return targets

        with patch.object(dis_splice, "_dis_bridge_impl", side_effect=slow):
            res, _, ok2 = dis_splice.dis_splice_bridge(anchor, targets, count=5, timeout_s=0.03)
        self.assertFalse(ok2)
        self.assertIsNone(res)
        cf = dis_splice.linear_crossfade_bridge(anchor, targets, 5)
        self.assertEqual(tuple(cf.shape), targets.shape)

    def test_attention_fa_version_fallback_and_arch_filter(self):
        import types
        from unittest.mock import patch
        import avatar.h3.attention as attn_mod

        def fake_fa4_fn(q, k, v, softmax_scale=None, causal=False):
            return (q.clone(), torch.zeros(1))

        def fake_fa3_fn(q, k, v, softmax_scale=None, causal=False):
            return (q.clone(), torch.zeros(1))

        def fake_fa2_fn(q, k, v, softmax_scale=None, causal=False):
            return q.clone()

        # 1. Missing optional 'cuda' inside flash_attn.cute (flash_attn 2.8.3.post2 case) must fall back to FA2!
        def import_missing_cuda(name):
            if name == "flash_attn.cute":
                err = ModuleNotFoundError("No module named 'cuda'")
                err.name = "cuda"
                raise err
            if name == "flash_attn":
                return types.SimpleNamespace(
                    flash_attn_func=fake_fa2_fn,
                    flash_attn_with_kvcache=lambda *a, **kw: a[0],
                    flash_attn_varlen_func=lambda *a, **kw: a[0],
                )
            err = ModuleNotFoundError(f"No module named '{name}'")
            err.name = name
            raise err

        saved_kernels = dict(attn_mod.KERNELS)
        saved_kv = dict(attn_mod.KVCACHE_KERNELS)
        saved_vl = dict(attn_mod.VARLEN_KERNELS)
        saved_skip = dict(attn_mod.BACKEND_SKIP_REASONS)
        saved_backend = attn_mod.backend
        try:
            with patch.object(attn_mod.importlib, "import_module", side_effect=import_missing_cuda):
                loaded = attn_mod.load_kernels()
            self.assertNotIn("flash_attention_4", loaded)
            self.assertIn("flash_attention_4", attn_mod.BACKEND_SKIP_REASONS)
            self.assertIn("flash_attention_2", loaded)
            self.assertIn("sdpa", loaded)

            # 2. Simulate all FA4/FA3/FA2 installed and check SM capability selection!
            attn_mod.KERNELS = {
                "flash_attention_4": fake_fa4_fn,
                "flash_attention_3": fake_fa3_fn,
                "flash_attention_2": fake_fa2_fn,
                "sdpa": torch.nn.functional.scaled_dot_product_attention,
            }
            attn_mod.KVCACHE_KERNELS = {"flash_attention_3": fake_fa3_fn, "flash_attention_2": fake_fa2_fn}
            attn_mod.VARLEN_KERNELS = {"flash_attention_3": fake_fa3_fn, "flash_attention_2": fake_fa2_fn}

            # SM89 (RTX 4090): skips FA4 and FA3 -> picks FA2 and enables kv_varlen
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(8, 9)), "flash_attention_2")
            self.assertTrue(attn_mod.use_kv_varlen("auto", capability=(8, 9)))

            # SM90 (H800/H100): picks FA4 and enables kv_varlen
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(9, 0)), "flash_attention_4")
            self.assertTrue(attn_mod.use_kv_varlen("auto", capability=(9, 0)))

            # SM90 without FA4: picks FA3 and enables kv_varlen
            attn_mod.KERNELS.pop("flash_attention_4")
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(9, 0)), "flash_attention_3")
            self.assertTrue(attn_mod.use_kv_varlen("auto", capability=(9, 0)))

            # SM120 (RTX 50-series / Blackwell): skips Hopper-only FA3 -> picks FA2 (or FA4 if installed)
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(12, 0)), "flash_attention_2")
            self.assertTrue(attn_mod.use_kv_varlen("auto", capability=(12, 0)))
            attn_mod.KERNELS["flash_attention_4"] = fake_fa4_fn
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(12, 0)), "flash_attention_4")

            # Explicit JOI_H3_KV_VARLEN overrides
            self.assertFalse(attn_mod.use_kv_varlen("0", capability=(8, 9)))
            self.assertFalse(attn_mod.use_kv_varlen("off", capability=(12, 0)))
            with self.assertRaises(ValueError):
                attn_mod.use_kv_varlen("maybe", capability=(8, 9))

            # No FlashAttention at all: falls back cleanly to sdpa and disables kv_varlen in auto mode
            attn_mod.KERNELS = {"sdpa": torch.nn.functional.scaled_dot_product_attention}
            attn_mod.KVCACHE_KERNELS = {}
            attn_mod.VARLEN_KERNELS = {}
            self.assertEqual(attn_mod.resolve_backend("auto", capability=(8, 9)), "sdpa")
            self.assertEqual(attn_mod.kvcache_backend_name(capability=(8, 9)), "sdpa")
            self.assertEqual(attn_mod.varlen_backend_name(capability=(8, 9)), "sdpa")
            self.assertFalse(attn_mod.use_kv_varlen("auto", capability=(8, 9)))
            self.assertFalse(attn_mod.use_kv_varlen("auto", capability=(12, 0)))
            self.assertTrue(attn_mod.use_kv_varlen("1", capability=(8, 9)))

            # 3. Verify SDPA fallback numerical parity for attention_with_kvcache & attention_varlen
            torch.manual_seed(0)
            q = torch.randn(1, 3, 4, 16)
            k_hist = torch.randn(1, 5, 4, 16)
            v_hist = torch.randn(1, 5, 4, 16)
            k_new = torch.randn(1, 3, 4, 16)
            v_new = torch.randn(1, 3, 4, 16)
            k_cache = torch.zeros(1, 12, 4, 16)
            v_cache = torch.zeros(1, 12, 4, 16)
            k_cache[:, :5] = k_hist
            v_cache[:, :5] = v_hist
            out_kv = attn_mod.attention_with_kvcache(
                q, k_cache, v_cache, k=k_new, v=v_new, cache_seqlens=torch.tensor([5], dtype=torch.int32)
            )
            ref_k = torch.cat((k_hist, k_new), dim=1).transpose(1, 2)
            ref_v = torch.cat((v_hist, v_new), dim=1).transpose(1, 2)
            ref_kv = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), ref_k, ref_v).transpose(1, 2)
            torch.testing.assert_close(out_kv, ref_kv, rtol=1e-5, atol=1e-5)

            cu_q = torch.tensor([0, 3], dtype=torch.int32)
            cu_k = torch.tensor([0, 8], dtype=torch.int32)
            out_vl = attn_mod.attention_varlen(q[0], k_cache[0], v_cache[0], cu_q, cu_k, 3, 12)
            torch.testing.assert_close(out_vl, ref_kv[0], rtol=1e-5, atol=1e-5)

            # 4. Verify tuple unwrapping helper
            self.assertTrue(torch.equal(attn_mod._unwrap_output((q, torch.zeros(1))), q))
        finally:
            attn_mod.KERNELS = saved_kernels
            attn_mod.KVCACHE_KERNELS = saved_kv
            attn_mod.VARLEN_KERNELS = saved_vl
            attn_mod.BACKEND_SKIP_REASONS = saved_skip
            attn_mod.backend = saved_backend

    def test_empty_weights_thread_isolation_and_vision_meta_recovery(self):
        """Regression test: concurrent empty_weights never leaks meta tensors across threads,
        RotaryFrequencies._apply handles meta inv_freq, and PromptEncoder._visual self-heals."""
        import threading
        from unittest.mock import patch
        from avatar.h3 import prompt_cache
        from avatar.h3.text_encoder import RotaryFrequencies
        from avatar.h3.utils import empty_weights, has_meta_tensors

        # 1. Interleaved A-enter -> B-enter -> A-exit -> B-exit + normal thread C must stay completely isolated.
        e1, e2, e3, e4 = (threading.Event() for _ in range(4))
        observed = {}

        def thread_a():
            with empty_weights(include_buffers=False), torch.device("cpu"):
                observed["a_inside"] = nn.Linear(4, 4).weight.is_meta
                e1.set()
                e2.wait(timeout=5)
            e3.set()
            observed["a_after"] = nn.Linear(4, 4).weight.is_meta

        def thread_b():
            e1.wait(timeout=5)
            with empty_weights(include_buffers=False), torch.device("cpu"):
                observed["b_inside"] = nn.Linear(4, 4).weight.is_meta
                e2.set()
                e3.wait(timeout=5)
                observed["b_still_inside"] = nn.Linear(4, 4).weight.is_meta
            e4.set()
            observed["b_after"] = nn.Linear(4, 4).weight.is_meta

        def thread_c():
            e1.wait(timeout=5)
            observed["c_normal"] = nn.Linear(4, 4).weight.is_meta

        ta = threading.Thread(target=thread_a)
        tb = threading.Thread(target=thread_b)
        tc = threading.Thread(target=thread_c)
        ta.start(); tb.start(); tc.start()
        ta.join(5); tb.join(5); tc.join(5)
        self.assertTrue(observed["a_inside"])
        self.assertTrue(observed["b_inside"])
        self.assertTrue(observed["b_still_inside"])
        self.assertFalse(observed["c_normal"])
        self.assertFalse(observed["a_after"])
        self.assertFalse(observed["b_after"])
        self.assertFalse(nn.Linear(4, 4).weight.is_meta)

        # 2. RotaryFrequencies._apply recovers even if inv_freq starts on meta.
        with torch.device("meta"):
            rot = RotaryFrequencies(16, 10_000)
        self.assertTrue(rot.inv_freq.is_meta)
        rot.to("cpu", torch.bfloat16)
        self.assertFalse(rot.inv_freq.is_meta)
        self.assertEqual(rot.inv_freq.dtype, torch.float32)

        # 3. PromptEncoder._visual: failed load never leaves meta self.vision, and stale meta self.vision self-heals.
        class TinyVision(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 4)
                self.rotary_pos_emb = RotaryFrequencies(8, 10_000)

            def forward(self, pixels, grid):
                return self.proj(pixels), []

        enc = prompt_cache.PromptEncoder.__new__(prompt_cache.PromptEncoder)
        enc.vision = None
        enc.vision_path = Path("fake.safetensors")
        enc.device = torch.device("cpu")
        enc.dtype = torch.float32
        good_state = {
            "model.visual.proj.weight": torch.eye(4),
            "model.visual.proj.bias": torch.zeros(4),
        }

        with patch.object(prompt_cache, "VisionModel", TinyVision):
            with patch.object(prompt_cache, "load_safetensors", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    enc._visual(torch.ones(2, 4), torch.zeros(1, 3, dtype=torch.long))
            # Must NOT retain a half-built meta model on self.vision!
            self.assertIsNone(enc.vision)

            # Inject a poisoned meta VisionModel and verify _visual discards and reloads cleanly.
            with empty_weights(include_buffers=False):
                enc.vision = TinyVision()
            self.assertTrue(has_meta_tensors(enc.vision))
            with patch.object(prompt_cache, "load_safetensors", return_value=good_state):
                out, _ = enc._visual(torch.ones(2, 4), torch.zeros(1, 3, dtype=torch.long))
            self.assertFalse(has_meta_tensors(enc.vision))
            torch.testing.assert_close(out, torch.ones(2, 4))


if __name__ == "__main__":
    unittest.main()
