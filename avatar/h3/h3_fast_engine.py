# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
from __future__ import annotations

import copy
from typing import Any

import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
import torch.nn as nn

from .h3_quant_runtime import _tkey
from .utils import prepare_anchors, to_device
from .live_vae import TAEH3Decoder
from .model import (
    ADALN_MODALITIES,
    PackedSequenceBuilder,
    apply_rope,
    ar_chunks,
    pack_audio,
    patchify_video,
    unpatchify_video,
)
from .pipeline import FlowMatchScheduler, segment_boundaries

SKIP_12_S0 = frozenset({4, 7, 10, 12, 13, 15, 16, 20, 22, 23, 24, 25})
SKIP_8_S0 = frozenset({4, 7, 10, 12, 13, 15, 16, 20})


class H3BlockWithKVCache(nn.Module):
    def __init__(self, orig_block: nn.Module, device: torch.device):
        super().__init__()
        self.heads = orig_block.attn.heads
        self.head_dim = orig_block.attn.head_dim
        self.inner_dim = orig_block.attn.inner_dim
        self.softmax_scale = orig_block.attn.softmax_scale

        self.register_buffer("norm1_w", orig_block.norm1.weight.data.to(device=device, dtype=torch.bfloat16).contiguous())
        self.norm1_eps = float(orig_block.norm1.eps)
        self.register_buffer("norm2_w", orig_block.norm2.weight.data.to(device=device, dtype=torch.bfloat16).contiguous())
        self.norm2_eps = float(orig_block.norm2.eps)
        self.norm_q = orig_block.attn.norm_q.to(device=device, dtype=torch.bfloat16)
        self.norm_k = orig_block.attn.norm_k.to(device=device, dtype=torch.bfloat16)

        self.adaln_keys = orig_block.adaln_proj.keys
        self.adaln_key_to_idx = orig_block.adaln_proj.key_to_idx
        self.register_buffer("adaln_table", orig_block.adaln_proj.table.to(device=device, dtype=torch.bfloat16))



class FlashRingKVCache:
    """Contiguous [1, max_tokens, H, D] BF16 KV cache with GPU int32 cache_seqlens for CUDA Graph compatibility."""

    def __init__(
        self,
        num_layers: int,
        max_tokens: int,
        heads: int = 56,
        head_dim: int = 128,
        max_chunks: int = 5,
        sink_chunks: int = 2,
        device: torch.device | str = "cuda",
    ):
        self.num_layers = num_layers
        self.max_chunks = max_chunks
        self.sink_chunks = sink_chunks
        self.device = torch.device(device)
        self.k_caches = [
            torch.empty((1, max_tokens, heads, head_dim), device=self.device, dtype=torch.bfloat16)
            for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.empty((1, max_tokens, heads, head_dim), device=self.device, dtype=torch.bfloat16)
            for _ in range(num_layers)
        ]
        self.cache_seqlens = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.spans: list[tuple[int, int]] = []
        self.kv_len = 0
        self.sink_orig_k: list[list[torch.Tensor]] | None = None

    def reset(self) -> None:
        self.spans.clear()
        self.kv_len = 0
        self.sink_orig_k = None
        self.cache_seqlens.zero_()

    def commit_written(self, write_len: int) -> None:
        self.spans.append((self.kv_len, write_len))
        self.kv_len += write_len
        if len(self.spans) > self.max_chunks + 1:
            evict_idx = 1 + self.sink_chunks
            ev_start, ev_len = self.spans[evict_idx]
            tail_start = ev_start + ev_len
            tail_len = self.kv_len - tail_start
            if tail_len > 0:
                for i in range(self.num_layers):
                    self.k_caches[i][:, ev_start : ev_start + tail_len].copy_(
                        self.k_caches[i][:, tail_start : self.kv_len].clone()
                    )
                    self.v_caches[i][:, ev_start : ev_start + tail_len].copy_(
                        self.v_caches[i][:, tail_start : self.kv_len].clone()
                    )
            del self.spans[evict_idx]
            for j in range(evict_idx, len(self.spans)):
                st, ln = self.spans[j]
                self.spans[j] = (st - ev_len, ln)
            self.kv_len -= ev_len
        self.cache_seqlens.fill_(self.kv_len)

    def replace_prefix_from_written(self, new_len: int) -> None:
        if not self.spans:
            self.spans.append((0, new_len))
            self.kv_len = new_len
            self.cache_seqlens.fill_(self.kv_len)
            return
        old_start, old_len = self.spans[0]
        hist_len = self.kv_len - old_len
        for i in range(self.num_layers):
            new_k = self.k_caches[i][:, self.kv_len : self.kv_len + new_len].clone()
            new_v = self.v_caches[i][:, self.kv_len : self.kv_len + new_len].clone()
            if new_len != old_len and hist_len > 0:
                hk = self.k_caches[i][:, old_len : self.kv_len].clone()
                hv = self.v_caches[i][:, old_len : self.kv_len].clone()
                self.k_caches[i][:, new_len : new_len + hist_len].copy_(hk)
                self.v_caches[i][:, new_len : new_len + hist_len].copy_(hv)
            self.k_caches[i][:, :new_len].copy_(new_k)
            self.v_caches[i][:, :new_len].copy_(new_v)
        if new_len != old_len:
            delta = new_len - old_len
            for j in range(1, len(self.spans)):
                st, ln = self.spans[j]
                self.spans[j] = (st + delta, ln)
        self.spans[0] = (0, new_len)
        self.kv_len = new_len + hist_len
        self.cache_seqlens.fill_(self.kv_len)

    def load_precomputed_prefix(self, prefix_kv: list[tuple[torch.Tensor, torch.Tensor]], reset: bool) -> None:
        new_len = prefix_kv[0][0].shape[1]
        if reset or not self.spans:
            self.spans = [(0, new_len)]
            self.kv_len = new_len
            self.sink_orig_k = None
            for i, (pk, pv) in enumerate(prefix_kv):
                self.k_caches[i][:, :new_len].copy_(pk, non_blocking=True)
                self.v_caches[i][:, :new_len].copy_(pv, non_blocking=True)
            self.cache_seqlens.fill_(self.kv_len)
            return
        old_start, old_len = self.spans[0]
        hist_len = self.kv_len - old_len
        if new_len != old_len and hist_len > 0:
            for i in range(self.num_layers):
                hk = self.k_caches[i][:, old_len : self.kv_len].clone()
                hv = self.v_caches[i][:, old_len : self.kv_len].clone()
                self.k_caches[i][:, new_len : new_len + hist_len].copy_(hk)
                self.v_caches[i][:, new_len : new_len + hist_len].copy_(hv)
            delta = new_len - old_len
            for j in range(1, len(self.spans)):
                st, ln = self.spans[j]
                self.spans[j] = (st + delta, ln)
        for i, (pk, pv) in enumerate(prefix_kv):
            self.k_caches[i][:, :new_len].copy_(pk, non_blocking=True)
            self.v_caches[i][:, :new_len].copy_(pv, non_blocking=True)
        self.spans[0] = (0, new_len)
        self.kv_len = new_len + hist_len
        self.cache_seqlens.fill_(self.kv_len)

    def shift_sinks(self, rope_module: nn.Module, packed_chunks: list[dict], chunk_index: int) -> None:
        if self.sink_chunks and chunk_index > self.max_chunks and len(self.spans) > 1 + self.sink_chunks:
            if self.sink_orig_k is None:
                self.sink_orig_k = []
                for i in range(self.num_layers):
                    layer_sinks = []
                    for eidx in range(1, 1 + self.sink_chunks):
                        st, ln = self.spans[eidx]
                        layer_sinks.append(self.k_caches[i][0, st : st + ln].clone())
                    self.sink_orig_k.append(layer_sinks)
            time_shift = (
                packed_chunks[chunk_index]["position_ids"][:, 0].min()
                - packed_chunks[self.max_chunks]["position_ids"][:, 0].min()
            )
            sink_rope = rope_module(torch.tensor([[float(time_shift), 0.0, 0.0]], device=self.device))
            for i in range(self.num_layers):
                for s_i, eidx in enumerate(range(1, 1 + self.sink_chunks)):
                    st, ln = self.spans[eidx]
                    rot_k = apply_rope(self.sink_orig_k[i][s_i].float(), sink_rope).to(torch.bfloat16)
                    self.k_caches[i][0, st : st + ln].copy_(rot_k)


class FastH3Engine(nn.Module):
    """Shared autoregressive KV cache and CUDA graph operations."""

    def _configure_dit(self, adaln_dit, block_type, *, video_shift: float = 4.0, refiner_dtype=torch.bfloat16):
        self.hidden_size = adaln_dit.hidden_size
        self.proj_in = adaln_dit.proj_in.to(self.device)
        self.audio_proj_in = adaln_dit.audio_proj_in.to(self.device)
        self.context_embedder = adaln_dit.context_embedder.to(device=self.device, dtype=torch.bfloat16)
        self.token_refiner = adaln_dit.token_refiner.to(device=self.device, dtype=refiner_dtype)
        self.rope = adaln_dit.rope.to(self.device)
        self.norm_out = adaln_dit.norm_out.to(self.device)
        self.proj_out = adaln_dit.proj_out.to(self.device)
        self.audio_proj_out = adaln_dit.audio_proj_out.to(self.device)
        self.blocks = nn.ModuleList(block_type(b, self.device) for b in adaln_dit.transformer_blocks)
        self.adaln_key_to_idx = self.blocks[0].adaln_key_to_idx
        self.num_layers = len(self.blocks)

        # Precompute the AdaLN modulation tuples for three denoising steps and the clean KV pass.
        self.scheduler = FlowMatchScheduler(3, video_shift)
        self.step_keys = [_tkey(1.0 - float(t) / 1000.0) for t in self.scheduler.timesteps]
        self.clean_key = _tkey(1.0)
        self.step_mods: list[list[tuple[torch.Tensor, ...]]] = []
        for blk in self.blocks:
            per_step = []
            for key in self.step_keys + [self.clean_key]:
                if key == self.clean_key:
                    idx = [blk.adaln_key_to_idx[key]]
                else:
                    idx = [blk.adaln_key_to_idx[key], blk.adaln_key_to_idx[self.clean_key]]
                rows = blk.adaln_table[idx]  # [B_t, 6, 3*H]
                per_step.append(tuple(x.reshape(-1, self.hidden_size).contiguous() for x in rows.unbind(1)))
            self.step_mods.append(per_step)

    def _dynamic_mods(self, blk: H3BlockWithKVCache, t_idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        sel = blk.adaln_table.index_select(0, t_idx)
        H = sel.shape[2] // ADALN_MODALITIES
        return tuple(sel[:, i, :].reshape(-1, H).contiguous() for i in range(6))

    def _attention_metadata(self, seq_len: int, kv: FlashRingKVCache):
        return kv.cache_seqlens

    def run_blocks_step(
        self,
        hs: torch.Tensor,
        step_id: int,
        adaln_idx: torch.Tensor,
        rc: torch.Tensor,
        rs: torch.Tensor,
        kv: FlashRingKVCache,
        skip_layers: frozenset[int] = frozenset(),
    ) -> torch.Tensor:
        rope = (rc, rs)
        metadata = self._attention_metadata(len(hs), kv)
        for i, blk in enumerate(self.blocks):
            if i in skip_layers:
                continue
            hs = blk(hs, self.step_mods[i][step_id], adaln_idx, rope, kv.k_caches[i], kv.v_caches[i], metadata)
        return hs

    def run_blocks_dynamic(
        self,
        hs: torch.Tensor,
        t_idx: torch.Tensor,
        adaln_idx: torch.Tensor,
        rc: torch.Tensor,
        rs: torch.Tensor,
        kv: FlashRingKVCache,
    ) -> torch.Tensor:
        rope = (rc, rs)
        metadata = self._attention_metadata(len(hs), kv)
        for i, blk in enumerate(self.blocks):
            mods = self._dynamic_mods(blk, t_idx)
            hs = blk(hs, mods, adaln_idx, rope, kv.k_caches[i], kv.v_caches[i], metadata)
        return hs

    def capture_step_graph(
        self,
        seq_len: int,
        step_id: int,
        kv: FlashRingKVCache,
        skip_layers: frozenset[int],
        pool,
    ) -> dict[str, Any]:
        s_hs = torch.zeros((seq_len, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        s_aidx = torch.zeros((seq_len,), device=self.device, dtype=torch.long)
        rc, rs = self.rope(torch.zeros((seq_len, 3), device=self.device, dtype=torch.float32))
        s_rc = rc.clone()
        s_rs = rs.clone()
        old_len = int(kv.cache_seqlens.item())
        kv.cache_seqlens.fill_(max(1, old_len))
        for _ in range(self.graph_warmup_runs):
            _ = self.run_blocks_step(s_hs, step_id, s_aidx, s_rc, s_rs, kv, skip_layers)
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, pool=pool):
                s_out = self.run_blocks_step(s_hs, step_id, s_aidx, s_rc, s_rs, kv, skip_layers)
        except RuntimeError as exc:
            raise RuntimeError(f"H3 CUDA Graph capture failed for {seq_len} tokens at step {step_id}") from exc
        torch.cuda.synchronize(self.device)
        kv.cache_seqlens.fill_(old_len)
        return dict(graph=g, s_hs=s_hs, s_aidx=s_aidx, s_rc=s_rc, s_rs=s_rs, s_out=s_out)

    @torch.inference_mode()
    def precompute_segment_prefixes(
        self,
        sample: dict,
        video_shape: tuple[int, ...],
        audio_shape: tuple[int, ...],
        chunk_packed: list[dict],
        boundaries: list[int],
        anchors: dict[str, torch.Tensor],
        *,
        storage_device: str | torch.device | None = None,
    ) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
        """Compute the immutable segment prefixes once and keep them on the selected device."""
        storage_device = self.device if storage_device is None else storage_device
        prefixes = []
        for seg, start in zip(sample["segments"], boundaries[:-1]):
            prefill_p, first, *_ = PackedSequenceBuilder.build_ar_inference(
                seg["text_tags"], video_shape, audio_shape, 5, ref_blocks=sample["ref_blocks"]
            )
            start_time = chunk_packed[start]["position_ids"][:, 0].min()
            prefill_p["position_ids"][:, 0] += start_time - first["position_ids"][:, 0].min()
            prefill_p = to_device(prefill_p, self.device)
            n_rows = len(prefill_p["token_tags"])
            tmp_kv = FlashRingKVCache(self.num_layers, max_tokens=n_rows + 16, device=self.device)
            prompt = seg["prompt_embeds"].to(self.device, torch.bfloat16)
            self._run_prefix_into_kv(prefill_p, prompt, anchors, tmp_kv)
            prefixes.append(
                [
                    (
                        tmp_kv.k_caches[i][:, :n_rows].to(storage_device, copy=True),
                        tmp_kv.v_caches[i][:, :n_rows].to(storage_device, copy=True),
                    )
                    for i in range(self.num_layers)
                ]
            )
            del tmp_kv
        return prefixes

    def _run_prefix_into_kv(
        self,
        packed: dict[str, torch.Tensor],
        prompt: torch.Tensor,
        anchors: dict[str, torch.Tensor],
        kv: FlashRingKVCache,
    ) -> int:
        total_rows = len(packed["token_tags"])
        video_pos, audio_pos, text_pos = packed["video_pos"], packed["audio_pos"], packed["text_pos"]
        visual_anchor = anchors.get("visual_anchor")
        audio_anchor = anchors.get("audio_anchor")
        timesteps = torch.full((total_rows,), 1.0, dtype=torch.float32, device=self.device)
        if visual_anchor is not None:
            timesteps[video_pos[: visual_anchor.shape[0]]] = 0.999
        if audio_anchor is not None:
            timesteps[audio_pos[: audio_anchor.shape[0]]] = 1.0
        unique_ts, inv_idx = torch.unique(timesteps, sorted=True, return_inverse=True)
        t_idx = torch.tensor(
            [self.adaln_key_to_idx[_tkey(v)] for v in unique_ts.tolist()], device=self.device, dtype=torch.long
        )
        rc, rs = self.rope(packed["position_ids"])
        hs = torch.zeros((total_rows, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        txt = self.context_embedder(prompt)
        if txt.shape[0]:
            parts = txt.split(packed.get("text_lengths") or len(txt))
            txt = torch.cat([self.token_refiner(part, False) for part in parts])
            hs.index_copy_(0, text_pos, txt)
        if visual_anchor is not None and visual_anchor.shape[0]:
            hs.index_copy_(0, video_pos, self.proj_in(visual_anchor.float()).to(torch.bfloat16))
        if audio_anchor is not None and audio_anchor.shape[0]:
            hs.index_copy_(0, audio_pos, self.audio_proj_in(audio_anchor.float()).to(torch.bfloat16))
        adaln_idx = inv_idx * ADALN_MODALITIES + packed["token_tags"]
        self.run_blocks_dynamic(hs, t_idx, adaln_idx, rc, rs, kv)
        return total_rows


class H3StreamingVideoDecoder:
    kind = "taeh3"

    def __init__(self, checkpoint):
        self.decoder = TAEH3Decoder(checkpoint)

    def reset(self):
        self.decoder.history.clear()

    def decode_chunk(self, latents, final=False):
        return self.decoder.push(latents, final)


def prepare_h3_session_inputs(
    engine: FastH3Engine,
    sample: dict,
    seed: int = 42,
    kv_max_chunks: int = 5,
    kv_sink_chunks: int = 2,
    precompute_prefixes: bool = True,
    *,
    latent_hw: tuple[int, int],
    anchors_after_noise: bool = False,
    prefix_cache_device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Prepare per-chunk GPU templates, RoPE, tags, noise and cached prefixes."""
    device = engine.device
    s = copy.deepcopy(sample)
    orig_hw = (int(s["video_latent_shape"][3]), int(s["video_latent_shape"][4]))
    nh, nw = latent_hw
    s["video_latent_shape"] = [
        int(s["video_latent_shape"][0]),
        int(s["video_latent_shape"][1]),
        int(s["video_latent_shape"][2]),
        nh,
        nw,
    ]
    vshape = tuple(s["video_latent_shape"])
    ashape = tuple(s["audio_latent_shape"])
    chunks = ar_chunks(vshape[2], ashape[2], 5)
    boundaries = segment_boundaries(s["segments"], vshape[2], ashape[2], 5)
    _, *packs = PackedSequenceBuilder.build_ar_inference(
        s["segments"][0]["text_tags"], vshape, ashape, 5, ref_blocks=s["ref_blocks"], audio_lookahead_chunks=2
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(vshape, generator=gen, dtype=torch.float32) if anchors_after_noise else None
    if anchors_after_noise:
        # The Elite AR sampler draws audio noise before replacing it with the driving audio.
        torch.randn(ashape, generator=gen, dtype=torch.float32)
    anchors = to_device(prepare_anchors(s, 0.999, 1.0, generator=gen), device)
    audio = s["audio_latents"].to(device, torch.float32)
    packed_audio = pack_audio(audio)

    # Prebuild per-chunk GPU templates (matching run_realtime_loop.py fast path!)
    chunk_inputs = []
    counts = []
    for (_, a_sl), p in zip(chunks, packs):
        p_gpu = to_device(p, device)
        tags = p_gpu["token_tags"]
        lookahead = p_gpu.get("lookahead_audio_indices")
        base_rows = len(tags) if lookahead is None else len(tags) - len(lookahead)
        counts.append(base_rows)
        template = torch.zeros((len(tags), engine.hidden_size), dtype=torch.bfloat16, device=device)
        a_rows = pack_audio(audio[:, :, a_sl])
        a_pos = p_gpu["audio_pos"]
        if lookahead is not None:
            a_rows = torch.cat((a_rows, packed_audio[lookahead]), dim=0)
            a_pos = torch.cat((a_pos, torch.arange(base_rows, len(tags), device=device)), dim=0)
        template.index_copy_(0, a_pos, engine.audio_proj_in(a_rows.float()).to(torch.bfloat16))
        # Step 0..2: video=0 -> row 0 (t_video), text/audio=1,2 -> row 1 (t_clean=1.0) -> ADALN_MODALITIES + tag
        aidx_denoise = torch.where(tags == 0, tags, tags + ADALN_MODALITIES)
        # Clean step (c0): all modalities at t_clean=1.0 -> tag itself
        aidx_clean = tags
        rc, rs = engine.rope(p_gpu["position_ids"])
        chunk_inputs.append((template, p_gpu["video_pos"], aidx_denoise, aidx_clean, rc, rs))

    prefixes = (
        engine.precompute_segment_prefixes(
            s, vshape, ashape, packs, boundaries, anchors, storage_device=prefix_cache_device,
        )
        if precompute_prefixes
        else None
    )
    max_pref = max(pr[0][0].shape[1] for pr in prefixes) if prefixes else 3500
    max_tok = max_pref + (kv_max_chunks + 2) * max(len(p["token_tags"]) for p in packs) + 64
    return dict(
        sample=s,
        orig_hw=orig_hw,
        video_shape=vshape,
        audio_shape=ashape,
        chunks=chunks,
        boundaries=boundaries,
        packs=packs,
        counts=counts,
        anchors=anchors,
        noise=noise,
        chunk_inputs=chunk_inputs,
        prefixes=prefixes,
        max_tok=max_tok,
        kv_max_chunks=kv_max_chunks,
        kv_sink_chunks=kv_sink_chunks,
    )


class H3ChunkGenerator:
    """Stateful single-GPU H3 chunk generator with Live CUDA Graphs."""

    def __init__(
        self,
        engine: FastH3Engine,
        session: dict[str, Any],
        *,
        mode: str = "c2",
        use_cudagraph: bool = True,
        skip_s0: frozenset[int] | None = None,
    ):
        self.engine = engine
        self.session = session
        self.mode = mode
        self.use_cudagraph = use_cudagraph
        self.skip_s0 = (
            SKIP_12_S0
            if mode in ("c2", "c0_fast", "c1_skip12")
            else (SKIP_8_S0 if mode == "c1" else frozenset())
        )
        if skip_s0 is not None:
            self.skip_s0 = skip_s0
        self.kv = FlashRingKVCache(
            engine.num_layers,
            max_tokens=session["max_tok"],
            max_chunks=session["kv_max_chunks"],
            sink_chunks=session["kv_sink_chunks"],
            device=engine.device,
        )
        self.graphs: dict[tuple[int, int], dict[str, Any]] = {}
        self.graph_replays = 0
        self.pool = torch.cuda.graph_pool_handle()
        self.deltas = [
            float(engine.scheduler.sigmas[j]) - float(engine.scheduler.sigmas[i])
            for i, j in zip(range(3), range(1, 3))
        ] + [-float(engine.scheduler.sigmas[2])]
        self.step_keys = engine.step_keys
        self.seg_starts = {st: seg_i for seg_i, st in enumerate(session["boundaries"][:-1])}

    def _run_step(self, hs: torch.Tensor, aidx: torch.Tensor, rc: torch.Tensor, rs: torch.Tensor, step_id: int) -> torch.Tensor:
        skip = self.skip_s0 if step_id == 0 else frozenset()
        if not self.use_cudagraph:
            return self.engine.run_blocks_step(hs, step_id, aidx, rc, rs, self.kv, skip)
        key = (len(hs), step_id)
        if key not in self.graphs:
            self.graphs[key] = self.engine.capture_step_graph(len(hs), step_id, self.kv, skip, self.pool)
        g = self.graphs[key]
        g["s_hs"].copy_(hs)
        g["s_aidx"].copy_(aidx)
        g["s_rc"].copy_(rc)
        g["s_rs"].copy_(rs)
        g["graph"].replay()
        self.graph_replays += 1
        return g["s_out"]

    @torch.inference_mode()
    def generate_chunk(
        self,
        chunk_index: int,
        noise_chunk: torch.Tensor,
        *,
        is_last: bool,
    ) -> tuple[torch.Tensor, float, float]:
        """Generate one 5-latent (or tail 2-latent) chunk. Returns (latent, prefix_ms, dit_ms)."""
        prefix_ms = 0.0
        if chunk_index in self.seg_starts:
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            seg_i = self.seg_starts[chunk_index]
            self.kv.load_precomputed_prefix(self.session["prefixes"][seg_i], reset=(chunk_index == 0))
            e1.record()
            torch.cuda.synchronize(self.engine.device)
            prefix_ms = e0.elapsed_time(e1)

        self.kv.shift_sinks(self.engine.rope, self.session["packs"], chunk_index)
        template, v_pos, aidx_denoise, aidx_clean, rc, rs = self.session["chunk_inputs"][chunk_index]
        video = noise_chunk
        norm_out = self.engine.norm_out

        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for s_idx in range(3):
            hs = template.clone()
            hs.index_copy_(0, v_pos, self.engine.proj_in(patchify_video(video).float()).to(torch.bfloat16))
            out_hs = self._run_step(hs, aidx_denoise, rc, rs, s_idx).index_select(0, v_pos)
            idx = norm_out.key_to_idx[self.step_keys[s_idx]]
            h = norm_out.norm(out_hs) * (1.0 + norm_out.scales[idx]) + norm_out.shifts[idx]
            pred = unpatchify_video(self.engine.proj_out(h.float()), *video.shape[2:])
            video = video - pred * self.deltas[s_idx]

        do_clean = (not is_last) and (
            self.mode in ("c0", "c0_fast") or (self.mode in ("c1", "c1_skip12") and chunk_index % 2 == 0)
        )
        if do_clean:
            hs = template.clone()
            hs.index_copy_(0, v_pos, self.engine.proj_in(patchify_video(video).float()).to(torch.bfloat16))
            self._run_step(hs, aidx_clean, rc, rs, 3)
        if not is_last:
            self.kv.commit_written(self.session["counts"][chunk_index])
        e1.record()
        torch.cuda.synchronize(self.engine.device)
        return video, prefix_ms, e0.elapsed_time(e1)
