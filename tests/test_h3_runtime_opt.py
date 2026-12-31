"""Unit tests for H3 352p runtime optimizations, RTX 50-series low-VRAM / NVFP4 routes, and default-off parity."""

from pathlib import Path
import sys
import types
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from avatar.h3.fused_triton_ops import expected_d256_fwht_basis, is_d256_fwht_basis
from h3_runtime_opt import (
    H3RuntimeOptConfig,
    auto_50series_cuda_pool_gib,
    is_rtx_50_series,
    is_rtx_50_series_le16g,
    load_h3_runtime_opt,
    select_h3_352_route,
)
from profiles import PROFILES, resolve_profile
from realtime_ws import RealtimeMuxer, _AsyncMuxWorker, _dit_text_modules_on_device
from run_realtime_loop import LiveBlocks


class OptConfigTests(unittest.TestCase):
    def test_defaults_are_all_disabled(self):
        opt = load_h3_runtime_opt({})
        self.assertEqual(opt, H3RuntimeOptConfig())
        self.assertFalse(opt.any_enabled())
        self.assertFalse(opt.offload_nonstream)
        self.assertFalse(opt.ws_audio_cpu)
        self.assertIsNone(opt.ws_audio_kv_history)
        self.assertFalse(opt.ws_tight_kv_cap)
        self.assertEqual(opt.ws_prompt_headroom, 512)
        self.assertIsNone(opt.ws_cuda_pool_gib)
        self.assertFalse(opt.ws_async_mux)
        self.assertFalse(opt.h3_fast_align)
        self.assertEqual(tuple(PROFILES), ("sr528", "h3only352", "h3only448", "recavsr720"))
        for removed in ("sr640", "sr640a", "sr720a", "fast", "full"):
            with self.assertRaises(ValueError):
                resolve_profile(removed)

    def test_granular_overrides_and_validation(self):
        custom = load_h3_runtime_opt(
            {
                "JOI_OFFLOAD_NONSTREAM": "1",
                "JOI_WS_AUDIO_CPU": "1",
                "JOI_WS_AUDIO_KV_HISTORY": "8",
                "JOI_WS_TIGHT_KV_CAP": "1",
                "JOI_WS_ASYNC_MUX": "1",
                "JOI_H3_FAST_ALIGN": "1",
                "JOI_WS_CUDA_POOL_GIB": "20.5",
            }
        )
        self.assertTrue(custom.any_enabled())
        self.assertTrue(custom.offload_nonstream)
        self.assertTrue(custom.ws_audio_cpu)
        self.assertEqual(custom.ws_audio_kv_history, 8)
        self.assertTrue(custom.ws_tight_kv_cap)
        self.assertEqual(custom.ws_prompt_headroom, 256)
        self.assertTrue(custom.ws_async_mux)
        self.assertTrue(custom.h3_fast_align)
        self.assertEqual(custom.ws_cuda_pool_gib, 20.5)
        self.assertTrue(custom.to_dict()["h3_fast_align"])

        for bad in (
            {"JOI_OFFLOAD_NONSTREAM": "maybe"},
            {"JOI_WS_AUDIO_KV_HISTORY": "-1"},
            {"JOI_WS_PROMPT_HEADROOM": "-5"},
        ):
            with self.assertRaises(ValueError):
                load_h3_runtime_opt(bad)


class OffloadAndAsyncMuxTests(unittest.TestCase):
    def test_dit_text_modules_offload_context(self):
        dit = types.SimpleNamespace(
            context_embedder=nn.Linear(4, 4),
            token_refiner=nn.Linear(4, 4),
        )
        with _dit_text_modules_on_device(dit, "cpu", offload_after=True):
            self.assertEqual(dit.context_embedder.weight.device.type, "cpu")
        self.assertEqual(dit.token_refiner.weight.device.type, "cpu")

    def test_async_mux_worker_preserves_order_and_pcm_only_chunks(self):
        muxer = RealtimeMuxer(64, 64, audio_rate=24000, audio_channels=1)
        media_items = []
        meta_events = []
        accepted = []

        sess = types.SimpleNamespace(
            session_id="sess-async-unit",
            pcm=types.SimpleNamespace(accept_batch=lambda rw, ci, nf: accepted.append((rw, ci, nf))),
            emit_media=lambda meta, data, end_s, sid: media_items.append((meta, len(data), end_s, sid)),
            emit_event=lambda ev: meta_events.append(ev),
        )
        worker = _AsyncMuxWorker(muxer, sess)
        tail_frags = []
        try:
            # Chunk 0: PCM-only warmup chunk
            worker.submit(None, torch.zeros(1, 8000), 0, 0, 8000)
            # Chunk 1 & 2: 16 frames each
            worker.submit(torch.full((16, 64, 64, 3), 64, dtype=torch.uint8), torch.zeros(1, 16000), 1, 0, 24000)
            worker.submit(torch.full((16, 64, 64, 3), 128, dtype=torch.uint8), torch.zeros(1, 16000), 2, 0, 40000)
            worker.close(drain=True)
            tail_frags = muxer.finish()
        finally:
            muxer._close_current(drop=True)

        self.assertEqual(muxer.frames, 32)
        self.assertGreaterEqual(len(media_items) + len(tail_frags), 2)
        self.assertEqual([ev["chunk_index"] for ev in meta_events], [1, 2])
        self.assertEqual(accepted, [(0, 1, 16), (0, 2, 32)])


class AlignmentBasisTests(unittest.TestCase):
    def test_d256_fwht_basis_matches_sylvester_regular_hadamard(self):
        h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32) * (2.0 ** -0.5)
        h_sylv = h2
        for _ in range(7):
            h_sylv = torch.kron(h_sylv, h2)
        h4_reg = torch.tensor(
            [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
            dtype=torch.float32,
        ) * 0.5
        h_reg = h4_reg
        for _ in range(3):
            h_reg = torch.kron(h_reg, h4_reg)
        expected = h_sylv @ h_reg.T

        basis = expected_d256_fwht_basis("cpu", torch.float32)
        self.assertLess((basis - expected).abs().max().item(), 1e-6)
        self.assertTrue(is_d256_fwht_basis(basis.bfloat16()))
        self.assertFalse(is_d256_fwht_basis(torch.eye(256)))
        self.assertFalse(is_d256_fwht_basis(None))


class RTX50Series352P0Tests(unittest.TestCase):
    def test_gpu_detection_strictly_matches_rtx_50_series(self):
        # RTX 50-series (SM120 / RTX 50xx)
        self.assertTrue(is_rtx_50_series((12, 0), "NVIDIA GeForce RTX 5080"))
        self.assertTrue(is_rtx_50_series((12, 0), "NVIDIA GeForce RTX 5090"))
        self.assertTrue(is_rtx_50_series((12, 0), "NVIDIA GeForce RTX 5070 Ti"))
        self.assertTrue(is_rtx_50_series(None, "NVIDIA GeForce RTX 5080"))
        # Non-50-series GPUs MUST return False (4090 config stays untouched)
        self.assertFalse(is_rtx_50_series((8, 9), "NVIDIA GeForce RTX 4090"))
        self.assertFalse(is_rtx_50_series((8, 9), "NVIDIA GeForce RTX 4080 SUPER"))
        self.assertFalse(is_rtx_50_series((9, 0), "NVIDIA H200"))
        self.assertFalse(is_rtx_50_series((8, 6), "NVIDIA GeForce RTX 3090"))
        self.assertFalse(is_rtx_50_series(None, None))

    def test_4090_unchanged_and_5080_352p_auto_p0(self):
        gib = 2**30
        # RTX 4090 + h3only352: completely unchanged defaults
        opt_4090 = load_h3_runtime_opt(
            {},
            profile="h3only352",
            gpu_capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            gpu_total_bytes=24 * gib,
            is_windows=True,
        )
        self.assertEqual(opt_4090, H3RuntimeOptConfig())
        self.assertFalse(opt_4090.any_enabled())
        self.assertFalse(opt_4090.h3_50series_p0)
        self.assertEqual(opt_4090.h3_live_headroom, 512)
        self.assertIsNone(opt_4090.ws_cuda_pool_gib)

        # RTX 5080 (16 GB Windows) + h3only352: P0 + NVFP4 auto-enabled
        opt_5080_win = load_h3_runtime_opt(
            {},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5080",
            gpu_total_bytes=16 * gib,
            is_windows=True,
        )
        self.assertTrue(opt_5080_win.any_enabled())
        self.assertTrue(opt_5080_win.h3_50series_p0)
        self.assertTrue(opt_5080_win.h3_nvfp4)
        self.assertTrue(opt_5080_win.offload_nonstream)
        self.assertEqual(opt_5080_win.h3_live_headroom, 128)
        self.assertTrue(opt_5080_win.h3_lazy_inputs)
        self.assertTrue(opt_5080_win.h3_steady_graph_only)
        self.assertTrue(opt_5080_win.h3_unpin_prefix_kv)
        self.assertTrue(opt_5080_win.ws_video_cpu)
        self.assertTrue(opt_5080_win.ws_audio_cpu)
        self.assertEqual(opt_5080_win.ws_audio_kv_history, 8)
        self.assertTrue(opt_5080_win.ws_tight_kv_cap)
        self.assertEqual(opt_5080_win.ws_prompt_headroom, 128)
        self.assertEqual(opt_5080_win.ws_cuda_pool_gib, 14.5)
        self.assertFalse(opt_5080_win.h3_fast_align)

        # RTX 5080 (16 GB Linux) + h3only352: Linux pool cap 14.8 GiB
        opt_5080_lin = load_h3_runtime_opt(
            {},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5080",
            gpu_total_bytes=16 * gib,
            is_windows=False,
        )
        self.assertTrue(opt_5080_lin.h3_50series_p0)
        self.assertEqual(opt_5080_lin.ws_cuda_pool_gib, 14.8)

        # RTX 5090 (32 GB Windows) + h3only352: P0 active without choking pool below 21.5 GiB;
        # VRAM > 16 GB stays on W4A8 (h3_nvfp4=False).
        opt_5090 = load_h3_runtime_opt(
            {},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_total_bytes=32 * gib,
            is_windows=True,
        )
        self.assertTrue(opt_5090.h3_50series_p0)
        self.assertFalse(opt_5090.h3_nvfp4)
        self.assertEqual(opt_5090.ws_cuda_pool_gib, 21.5)

    def test_p0_overrides_and_validation(self):
        gib = 2**30
        # Force off on RTX 5080
        forced_off = load_h3_runtime_opt(
            {"JOI_H3_352_50SERIES_P0": "0"},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5080",
            gpu_total_bytes=16 * gib,
            is_windows=True,
        )
        self.assertEqual(forced_off, H3RuntimeOptConfig())

        # Force on on RTX 4090 + custom granular overrides
        forced_on = load_h3_runtime_opt(
            {
                "JOI_H3_352_50SERIES_P0": "1",
                "JOI_H3_LIVE_HEADROOM": "64",
                "JOI_CUDA_POOL_GIB": "13.2",
                "JOI_H3_STEADY_GRAPH_ONLY": "0",
                "JOI_WS_VIDEO_CPU": "0",
            },
            profile="h3only352",
            gpu_capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            gpu_total_bytes=24 * gib,
            is_windows=True,
        )
        self.assertTrue(forced_on.h3_50series_p0)
        self.assertEqual(forced_on.h3_live_headroom, 64)
        self.assertEqual(forced_on.ws_cuda_pool_gib, 13.2)
        self.assertFalse(forced_on.h3_steady_graph_only)
        self.assertFalse(forced_on.ws_video_cpu)
        self.assertTrue(forced_on.h3_lazy_inputs)
        self.assertTrue(forced_on.offload_nonstream)

        self.assertEqual(auto_50series_cuda_pool_gib(None, is_windows=True), 14.5)
        self.assertEqual(auto_50series_cuda_pool_gib(None, is_windows=False), 14.8)

        for bad in (
            {"JOI_H3_352_50SERIES_P0": "maybe"},
            {"JOI_H3_LIVE_HEADROOM": "-1"},
            {"JOI_H3_LAZY_INPUTS": "invalid"},
        ):
            with self.assertRaises(ValueError):
                load_h3_runtime_opt(bad, profile="h3only352")

    def test_live_blocks_steady_graph_length_filtering(self):
        lb = LiveBlocks.__new__(LiveBlocks)
        lb.graph_lengths = frozenset({1270})
        lb.max_graph_lengths = None
        lb._graphed_lengths = set()
        self.assertTrue(lb._can_graph_length(1270))
        self.assertFalse(lb._can_graph_length(1214))
        self.assertFalse(lb._can_graph_length(440))

        lb2 = LiveBlocks.__new__(LiveBlocks)
        lb2.graph_lengths = None
        lb2.max_graph_lengths = 2
        lb2._graphed_lengths = set()
        self.assertTrue(lb2._can_graph_length(1270))
        self.assertTrue(lb2._can_graph_length(1272))
        self.assertTrue(lb2._can_graph_length(1270))
        self.assertFalse(lb2._can_graph_length(440))

        lb3 = LiveBlocks.__new__(LiveBlocks)
        lb3.graph_lengths = None
        lb3.max_graph_lengths = None
        lb3._graphed_lengths = set()
        for seq_len in (1270, 1214, 1158, 440):
            self.assertTrue(lb3._can_graph_length(seq_len))

    def test_taeh3_causal_microbatch_equivalence(self):
        from avatar.h3.live_vae import TAEH3Decoder
        from avatar.h3.taehv.taehv import MemBlock, TGrow

        torch.manual_seed(7)
        dec_layers = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1),
            MemBlock(8, 8),
            TGrow(8, 2),
            MemBlock(8, 8),
            nn.Conv2d(8, 3, 3, padding=1),
        ).eval()

        def _make_stub(microbatch: bool):
            d = TAEH3Decoder.__new__(TAEH3Decoder)
            d.model = types.SimpleNamespace(
                decoder=dec_layers,
                frames_to_trim=1,
                postprocess_output_frames=lambda x: x.clamp(0, 1),
            )
            d.history = {}
            d.microbatch = microbatch
            return d

        full = _make_stub(False)
        mb = _make_stub(True)
        for chunk_t, final in ((3, False), (2, True)):
            lat = torch.randn(1, 4, chunk_t, 8, 8)
            with torch.no_grad():
                x = lat[0].transpose(0, 1)
                ref = full.model.postprocess_output_frames(full._run_decoder(x)[full.model.frames_to_trim:])
                parts = [mb._run_decoder(x[t : t + 1]) for t in range(x.shape[0])]
                got = mb.model.postprocess_output_frames(torch.cat(parts, dim=0)[mb.model.frames_to_trim:])
                if final:
                    full.history.clear()
                    mb.history.clear()
            self.assertLess((ref - got).abs().max().item(), 1e-5)
            self.assertEqual(set(full.history.keys()), set(mb.history.keys()))

    def test_rtx_50_series_le16g_nvfp4_route_and_overrides(self):
        gib = 2**30
        # Strictly matches RTX 50-series with VRAM <= 16 GB
        self.assertTrue(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5080", 16 * gib))
        self.assertTrue(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5080", 16303 * 2**20))
        self.assertTrue(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5070 Ti", 16 * gib))
        self.assertTrue(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5070", 12 * gib))
        # Excludes >16 GB 50-series, non-50-series (even <=16 GB), and unknown VRAM
        self.assertFalse(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5090", 32 * gib))
        self.assertFalse(is_rtx_50_series_le16g((12, 0), "NVIDIA RTX PRO 5000 72GB Blackwell", 72 * gib))
        self.assertFalse(is_rtx_50_series_le16g((12, 0), "NVIDIA GeForce RTX 5080", None))
        self.assertFalse(is_rtx_50_series_le16g((8, 9), "NVIDIA GeForce RTX 4090", 24 * gib))
        self.assertFalse(is_rtx_50_series_le16g((8, 9), "NVIDIA GeForce RTX 4080 SUPER", 16 * gib))

        # Route selection matrix
        r_4090 = select_h3_352_route(
            "h3only352", capability=(8, 9), gpu_name="NVIDIA GeForce RTX 4090", total_memory_bytes=24 * gib, env={}
        )
        self.assertEqual(r_4090["route"], "standard_w4a8")
        self.assertEqual(r_4090["h3_quantization"], "w4a8")
        self.assertFalse(r_4090["h3_nvfp4"])

        r_5080 = select_h3_352_route(
            "h3only352", capability=(12, 0), gpu_name="NVIDIA GeForce RTX 5080", total_memory_bytes=16 * gib, env={}
        )
        self.assertEqual(r_5080["route"], "rtx50_le16g_352p_nvfp4")
        self.assertEqual(r_5080["h3_quantization"], "nvfp4_fwht256")
        self.assertTrue(r_5080["h3_nvfp4"])
        self.assertTrue(r_5080["h3_50series_p0"])

        r_5090 = select_h3_352_route(
            "h3only352", capability=(12, 0), gpu_name="NVIDIA GeForce RTX 5090", total_memory_bytes=32 * gib, env={}
        )
        self.assertEqual(r_5090["route"], "rtx50_gt16g_352p_w4a8")
        self.assertEqual(r_5090["h3_quantization"], "w4a8")
        self.assertFalse(r_5090["h3_nvfp4"])
        self.assertTrue(r_5090["h3_50series_p0"])

        # sr528 uses the exact same 352p H3 backbone -> identical GPU route selection
        r_5080_sr = select_h3_352_route(
            "sr528", capability=(12, 0), gpu_name="NVIDIA GeForce RTX 5080", total_memory_bytes=16 * gib, env={}
        )
        self.assertEqual(r_5080_sr["route"], "rtx50_le16g_352p_nvfp4")
        self.assertTrue(r_5080_sr["h3_nvfp4"])
        self.assertTrue(r_5080_sr["h3_50series_p0"])
        r_4090_sr = select_h3_352_route(
            "sr528", capability=(8, 9), gpu_name="NVIDIA GeForce RTX 4090", total_memory_bytes=24 * gib, env={}
        )
        self.assertEqual(r_4090_sr["route"], "standard_w4a8")
        self.assertFalse(r_4090_sr["h3_nvfp4"])
        self.assertFalse(r_4090_sr["h3_50series_p0"])

        # Explicit overrides
        opt_5080_no_nvfp4 = load_h3_runtime_opt(
            {"JOI_H3_352_50SERIES_NVFP4": "0"},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5080",
            gpu_total_bytes=16 * gib,
        )
        self.assertTrue(opt_5080_no_nvfp4.h3_50series_p0)
        self.assertFalse(opt_5080_no_nvfp4.h3_nvfp4)

        opt_5090_force_nvfp4 = load_h3_runtime_opt(
            {"JOI_H3_352_50SERIES_NVFP4": "1"},
            profile="h3only352",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_total_bytes=32 * gib,
        )
        self.assertTrue(opt_5090_force_nvfp4.h3_nvfp4)

        # Forcing P0 on 4090 must NOT auto-enable NVFP4
        opt_4090_p0 = load_h3_runtime_opt(
            {"JOI_H3_352_50SERIES_P0": "1"},
            profile="h3only352",
            gpu_capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            gpu_total_bytes=24 * gib,
        )
        self.assertTrue(opt_4090_p0.h3_50series_p0)
        self.assertFalse(opt_4090_p0.h3_nvfp4)

        with self.assertRaises(ValueError):
            load_h3_runtime_opt({"JOI_H3_352_50SERIES_NVFP4": "maybe"}, profile="h3only352")

    def test_rtx_5090_recavsr720_route_and_pool_cap(self):
        gib = 2**30
        opt_5090_720 = load_h3_runtime_opt(
            {},
            profile="recavsr720",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_total_bytes=32 * gib,
            is_windows=False,
        )
        self.assertTrue(opt_5090_720.h3_50series_p0)
        self.assertTrue(opt_5090_720.h3_nvfp4)
        self.assertTrue(opt_5090_720.ws_async_mux)
        self.assertEqual(opt_5090_720.ws_cuda_pool_gib, 30.0)

        r_5090_720 = select_h3_352_route(
            "recavsr720",
            capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090",
            total_memory_bytes=32 * gib,
            env={},
            is_windows=False,
        )
        self.assertEqual(r_5090_720["route"], "rtx50_recavsr720_nvfp4")
        self.assertEqual(r_5090_720["h3_quantization"], "nvfp4_fwht256")
        self.assertTrue(r_5090_720["h3_nvfp4"])
        self.assertEqual(r_5090_720["cuda_pool_gib"], 30.0)

        opt_5090_720_overrides = load_h3_runtime_opt(
            {"JOI_H3_352_50SERIES_NVFP4": "0", "JOI_WS_ASYNC_MUX": "0"},
            profile="recavsr720",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090",
            gpu_total_bytes=32 * gib,
            is_windows=False,
        )
        self.assertFalse(opt_5090_720_overrides.h3_nvfp4)
        self.assertFalse(opt_5090_720_overrides.ws_async_mux)

        opt_5090d_win = load_h3_runtime_opt(
            {},
            profile="recavsr720",
            gpu_capability=(12, 0),
            gpu_name="NVIDIA GeForce RTX 5090 D",
            gpu_total_bytes=32 * gib,
            is_windows=True,
        )
        self.assertTrue(opt_5090d_win.h3_nvfp4)
        self.assertFalse(opt_5090d_win.ws_async_mux)
        self.assertEqual(opt_5090d_win.ws_cuda_pool_gib, 30.0)

    def test_rtx_4090_recavsr720_default_lowvram_w4a8_and_square_crop(self):
        from PIL import Image
        from avatar.h3.dataset import DataError, apply_resolution, load_image, square_center_crop_resolution
        from avatar.h3.model import patchify_video, unpatchify_video
        from profiles import (
            default_profile_for_gpu,
            is_rtx_4090,
            is_square_only_mode,
            resolve_profile,
            resolve_recavsr720_mode,
            resolve_video_codec,
            schedule,
            target_latent_hw,
        )
        from run_realtime_loop import _crop_sample_anchor_to_square

        gib = 2**30
        self.assertTrue(is_rtx_4090("NVIDIA GeForce RTX 4090"))
        self.assertTrue(is_rtx_4090("NVIDIA GeForce RTX 4090 D"))
        self.assertFalse(is_rtx_4090("NVIDIA GeForce RTX 5090"))
        self.assertFalse(is_rtx_4090("NVIDIA GeForce RTX 5090 D"))

        # RTX 4090 defaults to recavsr720 with 5090D schedule, nvenc, and square-only mode
        self.assertEqual(default_profile_for_gpu("NVIDIA GeForce RTX 4090", env={}), "recavsr720")
        self.assertEqual(resolve_profile(None, gpu_name="NVIDIA GeForce RTX 4090", env={}), "recavsr720")
        self.assertEqual(resolve_profile("sr528", gpu_name="NVIDIA GeForce RTX 4090", env={}), "sr528")
        self.assertEqual(resolve_recavsr720_mode(gpu_name="NVIDIA GeForce RTX 4090", env={}), "5090d")
        self.assertEqual(resolve_video_codec("recavsr720", gpu_name="NVIDIA GeForce RTX 4090", env={}), "nvenc")
        self.assertTrue(is_square_only_mode("recavsr720", gpu_name="NVIDIA GeForce RTX 4090", env={}))
        self.assertFalse(is_square_only_mode("sr528", gpu_name="NVIDIA GeForce RTX 4090", env={}))
        self.assertFalse(is_square_only_mode("recavsr720", gpu_name="NVIDIA GeForce RTX 5090", env={}))
        self.assertFalse(is_square_only_mode("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={}))
        self.assertFalse(
            is_square_only_mode("recavsr720", gpu_name="NVIDIA GeForce RTX 4090", env={"JOI_SQUARE_ONLY": "0"})
        )
        self.assertEqual(
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 4090", env={}),
            schedule("recavsr720", gpu_name="NVIDIA GeForce RTX 5090 D", env={}),
        )

        # RTX 4090 recavsr720 auto-enables P0 low-VRAM while strictly keeping W4A8 (never SM120 NVFP4)
        opt_4090_win = load_h3_runtime_opt(
            {},
            profile="recavsr720",
            gpu_capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            gpu_total_bytes=24 * gib,
            is_windows=True,
        )
        self.assertTrue(opt_4090_win.h3_50series_p0)
        self.assertFalse(opt_4090_win.h3_nvfp4)
        self.assertTrue(opt_4090_win.offload_nonstream)
        self.assertTrue(opt_4090_win.h3_lazy_inputs)
        self.assertTrue(opt_4090_win.h3_steady_graph_only)
        self.assertTrue(opt_4090_win.h3_unpin_prefix_kv)
        self.assertTrue(opt_4090_win.ws_video_cpu)
        self.assertTrue(opt_4090_win.ws_audio_cpu)
        self.assertEqual(opt_4090_win.ws_cuda_pool_gib, 22.5)
        self.assertFalse(opt_4090_win.ws_async_mux)

        opt_4090_lin = load_h3_runtime_opt(
            {},
            profile="recavsr720",
            gpu_capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            gpu_total_bytes=24 * gib,
            is_windows=False,
        )
        self.assertEqual(opt_4090_lin.ws_cuda_pool_gib, 22.8)
        self.assertTrue(opt_4090_lin.ws_async_mux)

        r_4090_720 = select_h3_352_route(
            "recavsr720",
            capability=(8, 9),
            gpu_name="NVIDIA GeForce RTX 4090",
            total_memory_bytes=24 * gib,
            env={},
            is_windows=False,
        )
        self.assertEqual(r_4090_720["route"], "rtx4090_recavsr720_w4a8")
        self.assertEqual(r_4090_720["h3_quantization"], "w4a8")
        self.assertFalse(r_4090_720["h3_nvfp4"])
        self.assertTrue(r_4090_720["h3_50series_p0"])
        self.assertTrue(r_4090_720["is_rtx_4090"])

        # Short-edge resize to 352 + center square crop for landscape, portrait, and square images
        for src_w, src_h in ((1920, 1080), (1080, 1920), (1024, 1024)):
            choice = square_center_crop_resolution(src_h, src_w, 352)
            self.assertEqual((choice.height, choice.width), (352, 352))
            self.assertEqual(min(choice.resize_height, choice.resize_width), 352)
            img = Image.new("RGB", (src_w, src_h), color=(120, 180, 220))
            out = apply_resolution([img], choice, resample=Image.Resampling.LANCZOS)[0]
            self.assertEqual(out.size, (352, 352))
        with self.assertRaises(DataError):
            square_center_crop_resolution(0, 512, 352)
        with self.assertRaises(DataError):
            square_center_crop_resolution(512, 512, 350)

        # Latent target and cached visual_anchor center-cropping
        self.assertEqual(target_latent_hw(352, 352, 640, force_square=True), (22, 22))
        self.assertEqual(target_latent_hw(352, 640, 352, force_square=True), (22, 22))
        lat = torch.arange(1 * 24 * 1 * 22 * 40, dtype=torch.float32).reshape(1, 24, 1, 22, 40)
        sample = {
            "visual_anchor": patchify_video(lat),
            "ref_blocks": [{"kind": "image", "ref_audio_t": 0, "latent_t": 1, "latent_h": 22, "latent_w": 40}],
        }
        _crop_sample_anchor_to_square(sample)
        self.assertEqual(sample["ref_blocks"][0]["latent_h"], 22)
        self.assertEqual(sample["ref_blocks"][0]["latent_w"], 22)
        restored = unpatchify_video(sample["visual_anchor"], 1, 22, 22, channels=24)
        self.assertTrue(torch.equal(restored, lat[:, :, :, :, 8:30]))

        # Corrupt image raises DataError cleanly
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.png"
            bad.write_bytes(b"not an image")
            with self.assertRaises(DataError):
                load_image(bad)

        # Native 448x448 no-SR square profile for RTX 4090 & RTX 50-series 16 GB
        self.assertEqual(resolve_profile(realtime="448"), "h3only448")
        self.assertEqual(
            schedule("h3only448"),
            dict(size=448, reuse=32, clean=3, history=2, sink=1, skip_s0=[4, 6, 8, 11, 12, 18]),
        )
        self.assertTrue(is_square_only_mode("h3only448", gpu_name="NVIDIA GeForce RTX 4090", env={}))
        self.assertTrue(is_square_only_mode("h3only448", gpu_name="NVIDIA GeForce RTX 5080", env={}))
        self.assertEqual(target_latent_hw(448, 1080, 1920), (28, 28))
        c448 = square_center_crop_resolution(1080, 1920, 448)
        self.assertEqual((c448.height, c448.width), (448, 448))
        self.assertEqual(min(c448.resize_height, c448.resize_width), 448)
        r_5080_448 = select_h3_352_route(
            "h3only448", capability=(12, 0), gpu_name="NVIDIA GeForce RTX 5080", total_memory_bytes=16 * gib, env={}
        )
        self.assertEqual(r_5080_448["route"], "rtx50_le16g_352p_nvfp4")
        self.assertTrue(r_5080_448["h3_nvfp4"])
        self.assertTrue(r_5080_448["h3_50series_p0"])
        r_4090_448 = select_h3_352_route(
            "h3only448", capability=(8, 9), gpu_name="NVIDIA GeForce RTX 4090", total_memory_bytes=24 * gib, env={}
        )
        self.assertEqual(r_4090_448["route"], "standard_w4a8")
        self.assertFalse(r_4090_448["h3_nvfp4"])

    def test_recavsr_wavelet_ema_equivalence_and_reset(self):
        from avatar.h3.live_vae import TAEH3Decoder
        from avatar.h3.recavsr.color_fix import _wavelet, adain_color_fix, apply_causal_wavelet_ema

        torch.manual_seed(31)
        content = torch.rand(4, 3, 32, 32, dtype=torch.float32)
        reference = torch.rand(4, 3, 32, 32, dtype=torch.float32)
        fixed = _wavelet(content, reference).clamp_(0.0, 1.0)

        # alpha=1.0 equals exact framewise wavelet output
        out_a1, ema_a1 = apply_causal_wavelet_ema(content, fixed, None, alpha=1.0)
        self.assertLess((out_a1 - fixed).abs().max().item(), 1e-6)
        self.assertIsNotNone(ema_a1)

        # Streaming chunked EMA (2 + 2 frames) matches single 4-frame pass identically
        out_full, ema_full = apply_causal_wavelet_ema(content, fixed, None, alpha=0.25)
        out_p1, ema_p1 = apply_causal_wavelet_ema(content[:2], fixed[:2], None, alpha=0.25)
        out_p2, ema_p2 = apply_causal_wavelet_ema(content[2:], fixed[2:], ema_p1, alpha=0.25)
        out_stream = torch.cat((out_p1, out_p2), dim=0)
        self.assertLess((out_full - out_stream).abs().max().item(), 1e-6)
        self.assertLess((ema_full - ema_p2).abs().max().item(), 1e-6)

        # Resetting ema_state=None restarts cleanly from frame 0
        out_reset, _ = apply_causal_wavelet_ema(content[:2], fixed[:2], None, alpha=0.25)
        self.assertLess((out_reset - out_p1).abs().max().item(), 1e-6)

        with self.assertRaises(ValueError):
            apply_causal_wavelet_ema(content, fixed, None, alpha=0.0)

        # AdaIN color fix runs cleanly on 5D [B, 3, T, H, W] in [-1, 1]
        a_out = adain_color_fix(content.permute(1, 0, 2, 3).unsqueeze(0) * 2 - 1, reference.permute(1, 0, 2, 3).unsqueeze(0) * 2 - 1)
        self.assertEqual(tuple(a_out.shape), (1, 3, 4, 32, 32))
        self.assertTrue(torch.isfinite(a_out).all().item())

        # TAEH3Decoder.reset() clears rolling history cleanly
        stub = TAEH3Decoder.__new__(TAEH3Decoder)
        stub.history = {0: torch.zeros(1)}
        stub.reset()
        self.assertEqual(stub.history, {})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton FWHT-256 kernel check")
    def test_fused_sylvester_fwht256_kernels_match_reference(self):
        from avatar.h3.fused_triton_ops import (
            fused_fwht256_syl_bf16,
            fused_gated_res_rmsnorm_adaln_fwht256_bf16,
            fused_rmsnorm_adaln_fwht256_bf16,
            fused_swiglu_fwht256_bf16,
        )

        h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        while h.shape[0] < 256:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        h_syl = h / 16.0

        def ref_rot(t: torch.Tensor) -> torch.Tensor:
            return (t.float().reshape(-1, 256) @ h_syl).reshape_as(t).bfloat16()

        torch.manual_seed(11)
        m, n = 32, 512
        x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        sub = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        sc = torch.randn(3, n, device="cuda", dtype=torch.bfloat16) * 0.1
        sh = torch.randn(3, n, device="cuda", dtype=torch.bfloat16) * 0.1
        gate = torch.randn(3, n, device="cuda", dtype=torch.bfloat16) * 0.1
        idx = torch.randint(0, 3, (m,), device="cuda", dtype=torch.long)

        got = fused_fwht256_syl_bf16(x)
        self.assertLess((got.float() - ref_rot(x).float()).abs().max().item(), 3e-2)

        y_ref = torch.nn.functional.rms_norm(x.float(), (n,), w.float(), 1e-5) * (1.0 + sc[idx].float()) + sh[idx].float()
        y_got = fused_rmsnorm_adaln_fwht256_bf16(x, w, sc, sh, idx, 1e-5)
        self.assertLess((y_got.float() - ref_rot(y_ref).float()).abs().max().item(), 4e-2)

        res_ref = (x.float() + gate[idx].float() * sub.float()).bfloat16()
        n2_ref = torch.nn.functional.rms_norm(res_ref.float(), (n,), w.float(), 1e-5) * (1.0 + sc[idx].float()) + sh[idx].float()
        res_got, n2_got = fused_gated_res_rmsnorm_adaln_fwht256_bf16(x, sub, gate, w, sc, sh, idx, 1e-5)
        self.assertLess((res_got.float() - res_ref.float()).abs().max().item(), 2e-2)
        self.assertLess((n2_got.float() - ref_rot(n2_ref).float()).abs().max().item(), 4e-2)

        ff = torch.randn(m, 2 * n, device="cuda", dtype=torch.bfloat16)
        xa, xb = ff[:, :n].float(), ff[:, n:].float()
        sw_ref = xa * torch.nn.functional.silu(xb)
        sw_got = fused_swiglu_fwht256_bf16(ff)
        self.assertLess((sw_got.float() - ref_rot(sw_ref).float()).abs().max().item(), 5e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton append_bf16 + varlen CUDA Graph check")
    def test_triton_append_bf16_and_varlen_cuda_graph_dynamic_length_parity(self):
        from avatar.h3.attention import attention_varlen, attention_with_kvcache
        import live_fp8_kv

        torch.manual_seed(17)
        cap, m, heads, dim = 256, 48, 8, 128
        scale = dim ** -0.5
        buf_ref = torch.randn((2, 1, cap, heads, dim), device="cuda", dtype=torch.bfloat16)
        buf_vl = buf_ref.clone()
        qkv = torch.randn((m, 3, heads, dim), device="cuda", dtype=torch.bfloat16)
        q = qkv[:, 0].contiguous()
        k = qkv[:, 1].contiguous()
        v = qkv[:, 2]  # non-contiguous, matching LiveBlocks.blocks layout
        meta = torch.tensor([16, 0, 0], device="cuda", dtype=torch.int32)
        cu_q = torch.tensor([0, m], device="cuda", dtype=torch.int32)
        cu_k = torch.zeros(2, device="cuda", dtype=torch.int32)

        def step_varlen():
            live_fp8_kv.append_bf16(k, v, buf_vl, meta)
            torch.add(meta[:1], m, out=cu_k[1:2])
            return attention_varlen(q, buf_vl[0, 0], buf_vl[1, 0], cu_q, cu_k, m, cap, softmax_scale=scale, causal=False)

        # Warmup Triton JIT before capture
        for _ in range(2):
            step_varlen()
        torch.cuda.synchronize()

        # Capture once at length=16, then replay across multiple dynamic lengths without recapturing
        meta[0] = 16
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = step_varlen()

        for dyn_len in (16, 64, 144, 200):
            buf_ref.copy_(buf_vl)
            meta[0] = dyn_len
            graph.replay()
            ref = attention_with_kvcache(
                q[None], buf_ref[0], buf_ref[1], k=k[None], v=v[None], cache_seqlens=meta[:1], softmax_scale=scale
            )[0]
            torch.cuda.synchronize()
            self.assertLess((g_out - ref).abs().max().item(), 2e-2)
            self.assertLess((g_out - ref).abs().mean().item(), 1e-3)
            # Verify append_bf16 wrote the exact non-contiguous v slice into the buffer at dyn_len
            self.assertTrue(torch.equal(buf_vl[0, 0, dyn_len : dyn_len + m], k))
            self.assertTrue(torch.equal(buf_vl[1, 0, dyn_len : dyn_len + m], v))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for QuickSRNet microbatch parity check")
    def test_quicksrnet_cuda_microbatch_parity(self):
        import tempfile
        from safetensors.torch import save_file
        from avatar.h3.quicksrnet import QuickSRNetSmall15x, QuickSRNetUpscaler

        torch.manual_seed(23)
        model = QuickSRNetSmall15x().eval()
        with tempfile.TemporaryDirectory() as td:
            wpath = Path(td) / "quicksr.safetensors"
            save_file(
                {k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()},
                str(wpath),
                metadata={"format": "pt"},
            )
            full = QuickSRNetUpscaler(wpath, device="cuda", dtype=torch.float16, microbatch=17)
            mb = QuickSRNetUpscaler(wpath, device="cuda", dtype=torch.float16, microbatch=4)
            x = torch.rand(9, 3, 64, 80, device="cuda", dtype=torch.float16)
            y_full = full(x)
            y_mb = mb(x)
            self.assertEqual(tuple(y_full.shape), (9, 3, 96, 120))
            self.assertEqual(tuple(y_mb.shape), (9, 3, 96, 120))
            self.assertLess((y_full.float() - y_mb.float()).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
