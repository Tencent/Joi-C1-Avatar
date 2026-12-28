# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""FP8 prefix construction for the realtime sampler."""

from __future__ import annotations
from typing import Mapping, Sequence
import torch
from avatar.h3.attention import attention as default_attention
from avatar.h3.h3_quant_runtime import _tkey
from avatar.h3.model import ADALN_MODALITIES, MiniMaxH3DiT, apply_rope

FP8_MAX = 448.0


def _quant_fp8(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    amax = float(t.abs().max().item())
    scale = max(amax / FP8_MAX, 1e-8)
    return (t.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def _dequant_fp8(q: torch.Tensor, scale: float, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (q.float() * scale).to(dtype)


class FP8LayerKVCache:
    def __init__(self, max_chunks: int | None, sink_chunks: int = 0, use_fp8: bool = True) -> None:
        self.max_chunks = max_chunks
        self.sink_chunks = sink_chunks
        self.use_fp8 = use_fp8
        # entries: (k, v, k_scale, v_scale)
        self.entries: list[tuple[torch.Tensor, torch.Tensor, float, float]] = []

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if self.use_fp8:
            kq, ks = _quant_fp8(key)
            vq, vs = _quant_fp8(value)
            self.entries.append((kq, vq, ks, vs))
        else:
            self.entries.append((key, value, 1.0, 1.0))
        if self.max_chunks is not None and len(self.entries) > self.max_chunks + 1:
            del self.entries[1 + self.sink_chunks]

    def get_kv(self, dtype: torch.dtype) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if not self.use_fp8:
            return [e[0] for e in self.entries], [e[1] for e in self.entries]
        ks = [_dequant_fp8(e[0], e[2], dtype) for e in self.entries]
        vs = [_dequant_fp8(e[1], e[3], dtype) for e in self.entries]
        return ks, vs

    def nbytes(self) -> int:
        return sum(e[0].nbytes + e[1].nbytes for e in self.entries)


class FP8KVCache:
    def __init__(self, max_chunks: int | None, sink_chunks: int = 0, use_fp8: bool = True) -> None:
        self.max_chunks = max_chunks
        self.sink_chunks = sink_chunks
        self.use_fp8 = use_fp8
        self.layers: dict[int, FP8LayerKVCache] = {}
        self.ref_image_positions: torch.Tensor | None = None
        self.ref_image_boost_scale = 1.0

    def copy_history(self, previous: "FP8KVCache | None", history_chunks: int) -> None:
        if previous is None:
            return
        sink_end = 1 + self.sink_chunks
        for index, layer in self.layers.items():
            entries = previous.layers[index].entries
            history_start = max(sink_end, len(entries) - history_chunks)
            layer.entries.extend(entries[1:sink_end] + entries[history_start:])

    def total_nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers.values())


def _run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    scale: float,
    attn_backend: str,
) -> torch.Tensor:
    return default_attention(q, k, v, attn_mask=attn_mask, scale=scale)


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def forward_quant_dit(
    dit: MiniMaxH3DiT,
    video: torch.Tensor,
    audio: torch.Tensor,
    position_ids: torch.Tensor,
    timesteps: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    prompt: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    text_indices: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    kv_cache: FP8KVCache | None = None,
    update_cache: bool = False,
    text_lengths: list[int] | None = None,
    cache_rows: int | None = None,
    attn_backend: str = "fa2",
    skip_layers: Sequence[int] = (),
    predict_with_cache_update: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    prof: object | None = getattr(dit, "_op_profiler", None)
    discrete = getattr(dit, "_discrete_adaln", False)
    fused_ops = getattr(dit, "fused_w4a8_ops", None)

    ev_mem = prof.start("mem") if prof else None
    rope = dit.rope(position_ids)
    with torch.autocast("cuda", enabled=False):
        video_emb = dit.proj_in(video.float())
        audio_emb = dit.audio_proj_in(audio.float())
        if discrete:
            temb = torch.tensor([_tkey(v) for v in timesteps.tolist()], dtype=torch.int64)
        else:
            temb = dit.time_embedder(dit.time_proj(timesteps).float())

    text = dit.context_embedder(prompt)
    if text.shape[0]:
        parts = text.split(text_lengths or len(text))
        text = torch.cat([dit.token_refiner(part, False) for part in parts])
    hidden_states = text.new_zeros((position_ids.shape[0], dit.hidden_size))
    hidden_states = hidden_states.index_copy(0, text_indices, text)
    hidden_states = hidden_states.index_copy(0, video_indices, video_emb.to(text.dtype))
    hidden_states = hidden_states.index_copy(0, audio_indices, audio_emb.to(text.dtype))
    adaln_indices = timestep_indices * ADALN_MODALITIES + token_tags
    if prof:
        prof.stop("mem", ev_mem)

    for index, block in enumerate(dit.transformer_blocks):
        if index in skip_layers:
            continue
        layer_cache = None
        if kv_cache is not None:
            layer_cache = kv_cache.layers.get(index)
            if update_cache and layer_cache is None:
                layer_cache = FP8LayerKVCache(
                    kv_cache.max_chunks, kv_cache.sink_chunks, use_fp8=kv_cache.use_fp8
                )
                kv_cache.layers[index] = layer_cache

        ev_m1 = prof.start("mem") if prof else None
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
        if fused_ops:
            norm = fused_ops[0](
                hidden_states, block.norm1.weight, scale_msa, shift_msa, adaln_indices, block.norm1.eps
            )
        else:
            norm = block.norm1(hidden_states)
            norm = norm * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(
                0, adaln_indices
            )
        if prof:
            prof.stop("mem", ev_m1)

        # Attention QKV projections (profiled inside linear wrapper as "gemm")
        seq = norm.shape[0]
        attn = block.attn
        if fused_ops:
            q, k, v = attn.to_qkv(norm).view(seq, 3, attn.heads, attn.head_dim).unbind(dim=1)
        else:
            q = attn.to_q(norm).view(seq, attn.heads, attn.head_dim)
            k = attn.to_k(norm).view(seq, attn.heads, attn.head_dim)
            v = attn.to_v(norm).view(seq, attn.heads, attn.head_dim)

        ev_m2 = prof.start("mem") if prof else None
        q = attn.norm_q(q)
        k = attn.norm_k(k)
        q, k = apply_rope(q, rope), apply_rope(k, rope)
        current_k, current_v = k, v
        if layer_cache is not None and layer_cache.entries:
            ks, vs = layer_cache.get_kv(k.dtype)
            k = torch.cat(ks + [k], dim=0)
            v = torch.cat(vs + [v], dim=0)
        q_4d = q.transpose(0, 1).unsqueeze(0)
        k_4d = k.transpose(0, 1).unsqueeze(0)
        v_4d = v.transpose(0, 1).unsqueeze(0)
        if prof:
            prof.stop("mem", ev_m2)

        ev_at = prof.start("attn") if prof else None
        # Hybrid rule: keep first 2 layers exact FA2 when using int8_ck / sage
        use_backend = "fa2" if (index < 2 and attn_backend != "fa2") else attn_backend
        attended = _run_attention(q_4d, k_4d, v_4d, attn_mask, attn.softmax_scale, use_backend)
        if prof:
            prof.stop("attn", ev_at)

        ev_m3 = prof.start("mem") if prof else None
        attended = attended.squeeze(0).transpose(0, 1).reshape(seq, attn.inner_dim)
        if prof:
            prof.stop("mem", ev_m3)

        attended = attn.to_out[0](attended)

        ev_m4 = prof.start("mem") if prof else None
        if fused_ops:
            hidden_states, norm2 = fused_ops[1](
                hidden_states,
                attended,
                gate_msa,
                block.norm2.weight,
                scale_mlp,
                shift_mlp,
                adaln_indices,
                block.norm2.eps,
            )
        else:
            hidden_states = hidden_states + gate_msa.index_select(0, adaln_indices) * attended
            norm2 = block.norm2(hidden_states)
            norm2 = norm2 * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(
                0, adaln_indices
            )
        if prof:
            prof.stop("mem", ev_m4)

        # SwiGLU FFN: proj (gemm) -> hidden * silu(gate) (mem) -> out (gemm)
        ff_proj = block.ff.net[0].proj(norm2)
        ev_m5 = prof.start("mem") if prof else None
        if fused_ops:
            ff_mid = fused_ops[2](ff_proj)
        else:
            x_a, x_b = ff_proj.chunk(2, dim=-1)
            ff_mid = x_a * torch.nn.functional.silu(x_b)
        if prof:
            prof.stop("mem", ev_m5)
        ff_out = block.ff.net[2](ff_mid)

        ev_m6 = prof.start("mem") if prof else None
        hidden_states = hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_out
        if update_cache:
            ck_save = current_k[:cache_rows].clone() if cache_rows is not None else current_k
            cv_save = current_v[:cache_rows].clone() if cache_rows is not None else current_v
            kv_cache.layers[index].append(ck_save, cv_save)
        if prof:
            prof.stop("mem", ev_m6)

    if update_cache and not predict_with_cache_update:
        return None

    ev_out = prof.start("mem") if prof else None
    hidden_states = dit.norm_out(hidden_states, temb, timestep_indices)
    with torch.autocast("cuda", enabled=False):
        hidden_states = hidden_states.float()
        video_out = dit.proj_out(hidden_states).index_select(0, video_indices)
        audio_out = dit.audio_proj_out(hidden_states).index_select(0, audio_indices)
    if prof:
        prof.stop("mem", ev_out)
    return video_out, audio_out


def _call_quant_model_fn(
    dit: MiniMaxH3DiT,
    video: torch.Tensor,
    audio: torch.Tensor,
    packed: Mapping[str, torch.Tensor],
    prompt: torch.Tensor,
    video_timestep: torch.Tensor,
    audio_timestep: torch.Tensor,
    *,
    visual_anchor: torch.Tensor | None = None,
    audio_anchor: torch.Tensor | None = None,
    visual_aug: float = 0.999,
    audio_aug: float = 1.0,
    kv_cache: FP8KVCache | None = None,
    update_cache: bool = False,
    driving_audio: torch.Tensor | None = None,
    attn_backend: str = "fa2",
    skip_layers: Sequence[int] = (),
    predict_with_cache_update: bool = False,
):
    from avatar.h3.model import pack_audio, patchify_video, unpack_audio, unpatchify_video

    device = video.device
    total_rows = len(packed["token_tags"])
    lookahead = packed.get("lookahead_audio_indices")
    base_rows = total_rows if lookahead is None else total_rows - len(lookahead)
    frames, height, width = video.shape[2:]
    audio_channels, audio_t = audio.shape[0], audio.shape[-1]
    video_rows = patchify_video(video)
    audio_rows = pack_audio(audio)
    video_pos, audio_pos, text_pos = packed["video_pos"], packed["audio_pos"], packed["text_pos"]
    visual_count = 0 if visual_anchor is None else visual_anchor.shape[0]
    if visual_anchor is not None:
        video_rows = torch.cat((visual_anchor, video_rows))
    audio_count = 0 if audio_anchor is None else audio_anchor.shape[0]
    if audio_anchor is not None:
        audio_rows = torch.cat((audio_anchor, audio_rows))

    t_video = 1.0 - float(video_timestep.detach().float().cpu()) / 1000.0
    t_audio = 1.0 - float(audio_timestep.detach().float().cpu()) / 1000.0
    timesteps = torch.full((total_rows,), t_video, dtype=torch.float32, device=device)
    timesteps[audio_pos] = t_audio
    timesteps[video_pos[:visual_count]] = max(t_video, visual_aug)
    timesteps[audio_pos[:audio_count]] = max(t_audio, audio_aug)
    if "clean_audio_pos" in packed:
        timesteps[packed["clean_audio_pos"]] = 1.0
    if lookahead is not None:
        audio_rows = torch.cat((audio_rows, pack_audio(driving_audio)[lookahead]))
        audio_pos = torch.cat((audio_pos, torch.arange(base_rows, total_rows, device=device)))
        timesteps[base_rows:] = 1.0
    unique_timesteps, inverse_indices = torch.unique(timesteps, sorted=True, return_inverse=True)

    result = forward_quant_dit(
        dit,
        video_rows,
        audio_rows,
        packed["position_ids"],
        unique_timesteps,
        inverse_indices,
        packed["token_tags"],
        prompt.to(device, torch.bfloat16),
        video_pos,
        audio_pos,
        text_pos,
        kv_cache=kv_cache,
        update_cache=update_cache,
        text_lengths=packed.get("text_lengths"),
        cache_rows=None if lookahead is None else base_rows,
        attn_backend=attn_backend,
        skip_layers=skip_layers,
        predict_with_cache_update=predict_with_cache_update,
    )
    if result is None:
        return None
    video_out, audio_out = result
    video_out = video_out[visual_count:]
    audio_out = audio_out[audio_count : audio_count + audio_channels * audio_t]
    return -unpatchify_video(video_out, frames, height, width), -unpack_audio(
        audio_out, audio_channels, audio_t
    )
