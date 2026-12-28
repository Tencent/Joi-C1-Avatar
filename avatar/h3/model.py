# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 diffusion transformer and distributed helpers."""

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint

from .attention import attention
from .utils import SequenceParallel, load_safetensors

create_block_mask = torch.compile(create_block_mask, dynamic=True, fullgraph=True)


ADALN_MODALITIES = 3
VIDEO_PATCH = (1, 2, 2)
CONTEXT_CHUNK = -1


def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    # [1, 24, T, H, W] -> [T * H/2 * W/2, 96]
    batch, channels, frames, height, width = latent.shape
    pt, ph, pw = VIDEO_PATCH
    t, h, w = frames // pt, height // ph, width // pw
    x = latent.reshape(batch, channels, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(batch * t * h * w, channels * pt * ph * pw).contiguous()


def unpatchify_video(rows: torch.Tensor, frames: int, height: int, width: int, channels: int = 24):
    # [T * H/2 * W/2, 96] -> [1, 24, T, H, W]
    pt, ph, pw = VIDEO_PATCH
    t, h, w = frames // pt, height // ph, width // pw
    x = rows.reshape(-1, t, h, w, channels, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, channels, frames, height, width).contiguous()


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [channels, 32, T] -> [channels * T, 32]
    channels, dim, steps = latent.shape
    return latent.permute(0, 2, 1).reshape(channels * steps, dim).contiguous()


def unpack_audio(rows: torch.Tensor, channels: int, steps: int, dim: int = 32) -> torch.Tensor:
    # [channels * T, 32] -> [channels, 32, T]
    return rows.reshape(channels, steps, dim).permute(0, 2, 1).contiguous()


class PackedSequenceBuilder:
    INTERP = 32
    FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
    FRAME_TIME_RATIO = (5, 3)
    FRAME_RESCALE = FRAME_TIME_RATIO[0] / FRAME_TIME_RATIO[1]

    @classmethod
    def axis(cls, dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
        ratio = dim / sqrt_area
        left = (1.0 - ratio) * 0.5
        return torch.from_numpy(np.linspace(left, left + ratio, dim // patch, endpoint=False) * cls.INTERP).to(
            torch.float64
        )

    @classmethod
    def frame_spans(cls, steps: int) -> list[float]:
        return [cls.FRAME_RESCALE * cls.FRAME_PER_TOKEN[i % len(cls.FRAME_PER_TOKEN)] for i in range(steps)]

    @classmethod
    def temporal_span(cls, steps: int) -> float:
        return sum(cls.frame_spans(steps))

    @classmethod
    def frame_grid(cls, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_area = math.sqrt(height * width)
        h_grid = cls.axis(height, VIDEO_PATCH[1], sqrt_area)
        w_grid = cls.axis(width, VIDEO_PATCH[2], sqrt_area)
        hh, ww = torch.meshgrid(h_grid, w_grid, indexing="ij")
        return torch.stack((hh.reshape(-1), ww.reshape(-1)), dim=-1), w_grid

    @classmethod
    def video_grid(cls, steps: int, frame: torch.Tensor, origin: float) -> torch.Tensor:
        spans = torch.tensor(cls.frame_spans(steps), dtype=torch.float64)
        times = origin + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))
        grid = torch.empty(steps, frame.shape[0], 3, dtype=torch.float64)
        grid[:, :, 0] = times[:, None]
        grid[:, :, 1:] = frame[None]
        return grid.reshape(-1, 3)

    @staticmethod
    def audio_axis(w_grid: torch.Tensor, steps: int, rows: int) -> torch.Tensor:
        return torch.cat(
            (
                torch.full((steps,), float(w_grid[0]), dtype=torch.float64),
                torch.full((rows - steps,), float(w_grid[-1]), dtype=torch.float64),
            )
        )

    @classmethod
    def build_fl2va(
        cls,
        text_len: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        audio_channels: int,
        keyframe_indices: Sequence[int],
    ) -> dict[str, Any]:
        frame_rows = (latent_h // 2) * (latent_w // 2)
        video_rows = latent_t * frame_rows
        audio_rows = audio_t * audio_channels
        cond_rows = len(keyframe_indices) * frame_rows
        seq_len = text_len + cond_rows + audio_rows + video_rows
        text_sl = slice(0, text_len)
        cond_sl = slice(text_len, text_len + cond_rows)
        audio_sl = slice(cond_sl.stop, cond_sl.stop + audio_rows)
        video_sl = slice(audio_sl.stop, audio_sl.stop + video_rows)
        video_pos = torch.cat((torch.arange(cond_sl.start, cond_sl.stop), torch.arange(video_sl.start, video_sl.stop)))
        audio_pos = torch.arange(audio_sl.start, audio_sl.stop)
        text_pos = torch.arange(text_len)
        grid = torch.zeros(seq_len, 3, dtype=torch.float64)
        grid[text_sl, 0] = text_pos.to(torch.float64)
        frame, w_grid = cls.frame_grid(latent_h, latent_w)
        spans = np.ones(latent_t, dtype=np.float64) * cls.FRAME_RESCALE
        for offset, frames in enumerate(cls.FRAME_PER_TOKEN):
            spans[offset :: len(cls.FRAME_PER_TOKEN)] *= frames
        temporal_span = float(spans.sum())
        for i, frame_index in enumerate(keyframe_indices):
            start = cond_sl.start + i * frame_rows
            stop = start + frame_rows
            grid[start:stop, 0] = (
                float(text_len) if frame_index == 0 else float(text_len) + temporal_span - cls.FRAME_RESCALE
            )
            grid[start:stop, 1:] = frame
        grid[video_sl] = cls.video_grid(latent_t, frame, float(text_len))
        grid[audio_sl, 0] = (float(text_len) + torch.arange(audio_t, dtype=torch.float64)).repeat(audio_channels)
        grid[audio_sl, 2] = cls.audio_axis(w_grid, audio_t, audio_rows)
        tags = torch.empty(seq_len, dtype=torch.long)
        tags[text_sl] = 1
        tags[audio_sl] = 2
        tags[video_pos] = 0
        return {
            "video_pos": video_pos,
            "audio_pos": audio_pos,
            "text_pos": text_pos,
            "position_ids": grid,
            "token_tags": tags,
        }

    @classmethod
    def build_ref2va(
        cls,
        text_len: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        audio_channels: int,
        ref_blocks: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        frame_rows = (latent_h // 2) * (latent_w // 2)
        target_video_rows = latent_t * frame_rows
        target_audio_rows = audio_t * audio_channels
        sizes = []
        total_visual = total_audio = 0
        for block in ref_blocks:
            ref_t = block["ref_audio_t"]
            audio_rows = ref_t * audio_channels
            if block["kind"] == "audio":
                visual_rows = 0
            else:
                visual_rows = block["latent_t"] * (block["latent_h"] // 2) * (block["latent_w"] // 2)
            sizes.append((block, visual_rows, audio_rows))
            total_visual += visual_rows
            total_audio += audio_rows

        seq_len = text_len + total_visual + total_audio + target_audio_rows + target_video_rows
        grid = torch.zeros(seq_len, 3, dtype=torch.float64)
        text_pos = torch.arange(text_len)
        grid[:text_len, 0] = text_pos.to(torch.float64)
        tags = torch.empty(seq_len, dtype=torch.long)
        tags[:text_len] = 1
        cursor = text_len
        time_cursor = float(text_len)
        visual_parts = []
        audio_parts = []
        target_frame, target_w = cls.frame_grid(latent_h, latent_w)

        for block, visual_rows, audio_rows in sizes:
            kind = block["kind"]
            ref_t = block["ref_audio_t"]
            if kind == "image":
                frame, _ = cls.frame_grid(block["latent_h"], block["latent_w"])
                section = slice(cursor, cursor + visual_rows)
                grid[section, 0] = time_cursor
                grid[section, 1:] = frame
                tags[section] = 0
                visual_parts.append(torch.arange(section.start, section.stop))
                cursor = section.stop
                time_cursor += 1.0
            elif kind in {"video", "video_audio"}:
                frame, ref_w = cls.frame_grid(block["latent_h"], block["latent_w"])
                audio_sl = slice(cursor, cursor + audio_rows)
                visual_sl = slice(audio_sl.stop, audio_sl.stop + visual_rows)
                if ref_t:
                    grid[audio_sl, 0] = (time_cursor + torch.arange(ref_t, dtype=torch.float64)).repeat(audio_channels)
                    grid[audio_sl, 2] = cls.audio_axis(ref_w, ref_t, audio_rows)
                    tags[audio_sl] = 2
                    audio_parts.append(torch.arange(audio_sl.start, audio_sl.stop))
                grid[visual_sl] = cls.video_grid(block["latent_t"], frame, time_cursor)
                tags[visual_sl] = 0
                visual_parts.append(torch.arange(visual_sl.start, visual_sl.stop))
                cursor = visual_sl.stop
                time_cursor += max(float(ref_t), cls.temporal_span(block["latent_t"]))
            else:
                section = slice(cursor, cursor + audio_rows)
                grid[section, 0] = (time_cursor + torch.arange(ref_t, dtype=torch.float64)).repeat(audio_channels)
                grid[section, 2] = cls.audio_axis(target_w, ref_t, audio_rows)
                tags[section] = 2
                audio_parts.append(torch.arange(section.start, section.stop))
                cursor = section.stop
                time_cursor += float(ref_t)

        target_audio_sl = slice(cursor, cursor + target_audio_rows)
        target_video_sl = slice(target_audio_sl.stop, target_audio_sl.stop + target_video_rows)
        grid[target_video_sl] = cls.video_grid(latent_t, target_frame, time_cursor)
        grid[target_audio_sl, 0] = (time_cursor + torch.arange(audio_t, dtype=torch.float64)).repeat(audio_channels)
        grid[target_audio_sl, 2] = cls.audio_axis(target_w, audio_t, target_audio_rows)
        visual_parts.append(torch.arange(target_video_sl.start, target_video_sl.stop))
        audio_parts.append(torch.arange(target_audio_sl.start, target_audio_sl.stop))
        video_pos = torch.cat(visual_parts)
        audio_pos = torch.cat(audio_parts)
        tags[video_pos] = 0
        tags[target_audio_sl] = 2
        return {
            "video_pos": video_pos,
            "audio_pos": audio_pos,
            "text_pos": text_pos,
            "position_ids": grid,
            "token_tags": tags,
        }

    @classmethod
    def build(
        cls,
        tags: torch.Tensor,
        video_shape: Sequence[int],
        audio_shape: Sequence[int],
        *,
        keyframe_indices: Sequence[int] = (),
        ref_blocks: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        text_len = len(tags)
        latent_t, latent_h, latent_w = video_shape[2:]
        audio_channels, _, audio_t = audio_shape
        if ref_blocks is None:
            packed = cls.build_fl2va(text_len, latent_t, latent_h, latent_w, audio_t, audio_channels, keyframe_indices)
        else:
            packed = cls.build_ref2va(text_len, latent_t, latent_h, latent_w, audio_t, audio_channels, ref_blocks)
        packed["token_tags"][packed["text_pos"]] = tags.cpu()
        return packed

    @classmethod
    def build_ar(
        cls,
        tags: torch.Tensor,
        video_shape: Sequence[int],
        audio_shape: Sequence[int],
        chunk_size: int,
        *,
        ref_blocks: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Build the normal AR layout.

        Each audio/video row appears once. AR inference uses this layout, and so
        does diffusion forcing when its history equals its targets. Separate
        history rows use the teacher-forcing builder.
        """
        latent_t, latent_h, latent_w = video_shape[2:]
        audio_channels, _, audio_t = audio_shape
        frame_rows = (latent_h // 2) * (latent_w // 2)
        packed = cls.build(tags, video_shape, audio_shape, ref_blocks=ref_blocks)
        context_stop = len(packed["token_tags"]) - latent_t * frame_rows - audio_channels * audio_t
        video_pos = packed["video_pos"][-latent_t * frame_rows :].reshape(latent_t, frame_rows)
        audio_pos = packed["audio_pos"][-audio_channels * audio_t :].reshape(audio_channels, audio_t)
        parts = [torch.arange(context_stop)]
        chunk_ids = [torch.full((context_stop,), CONTEXT_CHUNK, dtype=torch.long)]

        for index, (video_sl, audio_sl) in enumerate(ar_chunks(latent_t, audio_t, chunk_size)):
            audio_part = audio_pos[:, audio_sl].flatten()
            video_part = video_pos[video_sl].flatten()
            parts.extend((audio_part, video_part))
            chunk_ids.extend(
                (
                    torch.full((len(audio_part),), index, dtype=torch.long),
                    torch.full((len(video_part),), index, dtype=torch.long),
                )
            )

        order = torch.cat(parts)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order))
        packed["position_ids"] = packed["position_ids"][order]
        packed["token_tags"] = packed["token_tags"][order]
        for key in ("video_pos", "audio_pos", "text_pos"):
            packed[key] = inverse[packed[key]]
        packed["chunk_ids"] = torch.cat(chunk_ids)
        return packed

    @classmethod
    def build_ar_teacher_forcing(
        cls,
        tags: torch.Tensor,
        video_shape: Sequence[int],
        audio_shape: Sequence[int],
        chunk_size: int,
        *,
        ref_blocks: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Build the teacher-forcing layout.

        This layout trains all chunks in one forward pass. It keeps history
        rows and adds noisy target rows. ``target_mask`` stops one target from
        reading another target. Teacher forcing uses clean history. Diffusion
        forcing reuses the layout for noisy history video with clean audio.
        """
        packed = cls.build_ar(tags, video_shape, audio_shape, chunk_size, ref_blocks=ref_blocks)
        chunk_ids = packed["chunk_ids"]
        context_stop = (chunk_ids == CONTEXT_CHUNK).sum().item()
        # The last clean chunk cannot condition another target.
        history_stop = (chunk_ids == chunk_ids.max()).nonzero()[0].item()
        targets = torch.arange(context_stop, len(chunk_ids))
        order = torch.cat((torch.arange(history_stop), targets))

        for key, channels in (("video_pos", 1), ("audio_pos", audio_shape[0])):
            positions = packed[key]
            references = positions[positions < context_stop]
            targets = positions[positions >= context_stop].reshape(channels, -1)
            history = targets[targets < history_stop].reshape(channels, -1)
            # pack_audio keeps each channel's history before its noisy targets.
            target_positions = torch.cat((history, history_stop + targets - context_stop), dim=1).flatten()
            packed[key] = torch.cat((references, target_positions))
        packed["position_ids"] = packed["position_ids"][order]
        packed["token_tags"] = packed["token_tags"][order]
        packed["chunk_ids"] = chunk_ids[order]
        packed["target_mask"] = torch.arange(len(order)) >= history_stop
        return packed

    @classmethod
    def build_ar_inference(
        cls,
        tags: torch.Tensor,
        video_shape: Sequence[int],
        audio_shape: Sequence[int],
        chunk_size: int,
        *,
        ref_blocks: Sequence[Mapping[str, Any]],
        audio_lookahead_chunks: int = 0,
        audio_lookahead_tokens: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        full_packed = cls.build_ar(tags, video_shape, audio_shape, chunk_size, ref_blocks=ref_blocks)
        base_rows = len(full_packed["chunk_ids"])
        cls.add_audio_lookahead(full_packed, audio_lookahead_chunks, tokens=audio_lookahead_tokens)
        packed_inputs = []
        chunk_ids = full_packed["chunk_ids"]
        for chunk_id in range(CONTEXT_CHUNK, int(chunk_ids.max()) + 1):
            rows = (chunk_ids == chunk_id).nonzero().flatten()
            current_packed = {
                "position_ids": full_packed["position_ids"][rows],
                "token_tags": full_packed["token_tags"][rows],
            }
            for key in ("video_pos", "audio_pos", "text_pos"):
                positions = full_packed[key]
                selected = positions[chunk_ids[positions] == chunk_id]
                current_packed[key] = selected - rows[0]
            if (audio_lookahead_chunks or audio_lookahead_tokens) and chunk_id >= 0:
                current_packed["lookahead_audio_indices"] = full_packed["lookahead_audio_indices"][
                    rows[rows >= base_rows] - base_rows
                ]
            packed_inputs.append(current_packed)
        return tuple(packed_inputs)

    @classmethod
    def build_ar_segments(
        cls,
        tags: Sequence[torch.Tensor],
        video_shape: Sequence[int],
        audio_shape: Sequence[int],
        chunk_size: int,
        *,
        ref_blocks: Sequence[Mapping[str, Any]],
        segment_starts: Sequence[int],
        history_chunks: int,
        separate_history: bool,
        audio_lookahead_chunks: int = 0,
    ) -> dict[str, Any]:
        """Train all prompts in one pass. Each prefix moves to its first chunk on the shared timeline."""
        build = cls.build_ar_teacher_forcing if separate_history else cls.build_ar
        packed = build(tags[0], video_shape, audio_shape, chunk_size, ref_blocks=ref_blocks)
        packed["segment_ids"] = torch.bucketize(
            packed["chunk_ids"], torch.tensor(segment_starts[1:], dtype=torch.long), right=True
        )
        packed["text_lengths"] = [len(tag) for tag in tags]
        for segment, (tag, start) in enumerate(zip(tags[1:], segment_starts[1:]), start=1):
            prefix, first, *_ = cls.build_ar_inference(
                tag, video_shape, audio_shape, chunk_size, ref_blocks=ref_blocks
            )
            start_time = packed["position_ids"][packed["chunk_ids"] == start, 0].min()
            prefix["position_ids"][:, 0] += start_time - first["position_ids"][:, 0].min()
            rows, offset = len(prefix["token_tags"]), len(packed["chunk_ids"])
            packed["position_ids"] = torch.cat((packed["position_ids"], prefix["position_ids"]))
            packed["token_tags"] = torch.cat((packed["token_tags"], prefix["token_tags"]))
            packed["chunk_ids"] = torch.cat((packed["chunk_ids"], torch.full((rows,), CONTEXT_CHUNK)))
            packed["segment_ids"] = torch.cat((packed["segment_ids"], torch.full((rows,), segment)))
            if separate_history:
                packed["target_mask"] = torch.cat((packed["target_mask"], torch.zeros(rows, dtype=torch.bool)))
            packed["text_pos"] = torch.cat((packed["text_pos"], prefix["text_pos"] + offset))
            for key in ("video_pos", "audio_pos"):
                # Reference inputs follow the prompt order, before all history and target rows.
                reference_rows = segment * len(prefix[key])
                packed[key] = torch.cat(
                    (packed[key][:reference_rows], prefix[key] + offset, packed[key][reference_rows:])
                )
        # Indirect lookups can read past padded rows in FlexAttention backward.
        packed["history_starts"] = torch.tensor([max(0, start - history_chunks) for start in segment_starts])[
            packed["segment_ids"]
        ]
        cls.add_audio_lookahead(packed, audio_lookahead_chunks)
        return packed

    @staticmethod
    def add_audio_lookahead(packed: dict[str, Any], chunks: int, *, tokens: int | None = None) -> None:
        # Each temporal token is 25 ms; keep both channels at each selected time.
        if tokens is not None and (tokens < 0 or chunks):
            raise ValueError("Use either chunk or audio-token lookahead")
        if not (chunks or tokens):
            return
        chunk_ids = packed["chunk_ids"]
        audio_pos = packed["audio_pos"]
        is_target = packed.get("target_mask", chunk_ids >= 0)
        target_audio_pos = audio_pos[is_target[audio_pos]]
        groups = chunk_ids * 2 + is_target
        audio_chunks = chunk_ids[target_audio_pos]
        audio_times = packed["position_ids"][target_audio_pos, 0]
        sources, owners = [], []
        for group in torch.unique(groups[chunk_ids >= 0]):
            owner = (groups == group).nonzero()[0].item()
            chunk = chunk_ids[owner]
            future = audio_chunks > chunk
            if tokens is None:
                future = future & (audio_chunks <= chunk + chunks)
            elif future.any():
                first = audio_times[future].min()
                future = future & (audio_times < first + tokens)
            indices = future.nonzero().flatten()
            sources.append(indices)
            owners.append(torch.full_like(indices, owner))
        sources, owners = torch.cat(sources), torch.cat(owners)
        # Keep copies at the end, owned by the current chunk to block future video feedback.
        packed["position_ids"] = torch.cat((packed["position_ids"], packed["position_ids"][target_audio_pos[sources]]))
        packed["token_tags"] = torch.cat((packed["token_tags"], packed["token_tags"][target_audio_pos[sources]]))
        for key in ("chunk_ids", "target_mask", "segment_ids", "history_starts"):
            if key in packed:
                packed[key] = torch.cat((packed[key], packed[key][owners]))
        packed["lookahead_audio_indices"] = sources


def ar_chunks(video_t: int, audio_t: int, chunk_size: int) -> tuple[tuple[slice, slice], ...]:
    """Split video latents and align audio on H3's shared 40 Hz time axis."""
    chunks = []
    audio_start = 0
    frame_pattern = PackedSequenceBuilder.FRAME_PER_TOKEN
    numerator, denominator = PackedSequenceBuilder.FRAME_TIME_RATIO
    frames_per_group = sum(frame_pattern)
    for video_start in range(0, video_t, chunk_size):
        video_end = min(video_start + chunk_size, video_t)
        if video_end == video_t:
            audio_end = audio_t
        else:
            groups, tail = divmod(video_end, len(frame_pattern))
            pixel_frames = groups * frames_per_group + sum(frame_pattern[:tail])
            audio_end = min((numerator * pixel_frames + denominator - 1) // denominator, audio_t)
        chunks.append((slice(video_start, video_end), slice(audio_start, audio_end)))
        audio_start = audio_end
    return tuple(chunks)


def causal_mask(
    chunk_ids: torch.Tensor,
    target_mask: torch.Tensor | None,
    segment_ids: torch.Tensor,
    history_starts: torch.Tensor,
    lookahead_start: torch.Tensor,
):
    def mask_mod(batch, head, query_index, key_index):
        query_chunk = chunk_ids[query_index]
        key_chunk = chunk_ids[key_index]
        allowed = (segment_ids[query_index] == segment_ids[key_index]) | (key_chunk >= history_starts[query_index])
        allowed = allowed & ((key_index < lookahead_start) | (query_chunk == key_chunk))
        if target_mask is None:
            return allowed & (query_chunk >= key_chunk)
        # A target reads clean earlier chunks and its own noisy rows.
        query_target = target_mask[query_index]
        key_target = target_mask[key_index]
        return allowed & (
            ((query_chunk > key_chunk) & ~key_target) | ((query_chunk == key_chunk) & (query_target == key_target))
        )

    length = len(chunk_ids)
    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=length, KV_LEN=length, device=str(chunk_ids.device))


def apply_rope(hidden: torch.Tensor, rope) -> torch.Tensor:
    cos, sin = (value.to(hidden.dtype).unsqueeze(1) for value in rope)
    rotary_dim = cos.shape[-1]
    rotated, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = rotated.chunk(2, dim=-1)
    rotated = rotated * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((rotated, passthrough), dim=-1).contiguous()


class MiniMaxH3Rope(nn.Module):
    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        self.rope_theta = rope_theta
        self.register_buffer("inv_freq", self.build_inv_freq("cpu"), persistent=False)

    def build_inv_freq(self, device=None) -> torch.Tensor:
        steps = torch.arange(0, 2 * self.rope_freq_dim, 2, dtype=torch.float32, device=device)
        return 1.0 / (self.rope_theta ** (steps / (2 * self.rope_freq_dim)))

    def _apply(self, fn, recurse=True):
        # Rebuild a meta buffer instead of recovering already-rounded frequencies.
        inv_freq = self.inv_freq

        def keep_fp32(tensor):
            moved = fn(tensor)
            if tensor is not inv_freq:
                return moved
            if tensor.is_meta:
                return self.build_inv_freq(moved.device)
            return tensor.to(device=moved.device)

        return super()._apply(keep_fp32, recurse=recurse)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class MiniMaxH3TimeProjection(nn.Module):
    def __init__(self, freq_dim: int) -> None:
        super().__init__()
        self.freq_dim = freq_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        exponent = -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
        angles = timesteps.float()[:, None] * exponent.exp()[None]
        return torch.cat((angles.cos(), angles.sin()), dim=-1)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(self, freq_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(freq_dim, hidden_dim, bias=True)
        self.linear_2 = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear_2(nn.functional.silu(self.linear_1(hidden_states)))


class LayerKVCache:
    def __init__(self, max_chunks: int | None, sink_chunks: int = 0) -> None:
        self.max_chunks = max_chunks
        self.sink_chunks = sink_chunks
        self.entries: list[tuple[torch.Tensor, torch.Tensor]] = []

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.entries.append((key, value))
        if self.max_chunks is not None and len(self.entries) > self.max_chunks + 1:
            # Layout: [prefix, *sink_chunks, *recent_chunks].
            del self.entries[1 + self.sink_chunks]


class KVCache:
    def __init__(self, max_chunks: int | None, sink_chunks: int = 0) -> None:
        self.max_chunks = max_chunks
        self.sink_chunks = sink_chunks
        self.layers: dict[int, LayerKVCache] = {}
        self.ref_image_positions: torch.Tensor | None = None
        self.ref_image_boost_scale = 1.0

    def copy_history(self, previous: "KVCache | None", history_chunks: int) -> None:
        if previous is None:
            return
        sink_end = 1 + self.sink_chunks
        for index, layer in self.layers.items():
            entries = previous.layers[index].entries
            history_start = max(sink_end, len(entries) - history_chunks)
            layer.entries.extend(entries[1:sink_end] + entries[history_start:])


def reference_image_positions(
    prefill: Mapping[str, torch.Tensor], ref_blocks: Sequence[Mapping[str, Any]]
) -> torch.Tensor:
    positions, visual_offset = [], 0
    for block in ref_blocks:
        if block["kind"] == "audio":
            continue
        count = block["latent_t"] * (block["latent_h"] // 2) * (block["latent_w"] // 2)
        if block["kind"] == "image":
            positions.append(prefill["video_pos"][visual_offset : visual_offset + count])
        visual_offset += count
    return torch.cat(positions) if positions else prefill["video_pos"][:0]


class MiniMaxH3Attention(nn.Module):
    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.softmax_scale = dim_head**-0.5
        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope=None,
        attn_mask=None,
        kv_cache: LayerKVCache | None = None,
        return_kv: bool = False,
        parallel: SequenceParallel | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sequence = hidden_states.shape[0]
        query = self.to_q(hidden_states).view(sequence, self.heads, self.head_dim)
        key = self.to_k(hidden_states).view(sequence, self.heads, self.head_dim)
        value = self.to_v(hidden_states).view(sequence, self.heads, self.head_dim)
        query = self.norm_q(query)
        key = self.norm_k(key)
        if rope is not None:
            query, key = apply_rope(query, rope), apply_rope(key, rope)
        if parallel is not None:
            query, key, value = (parallel.to_heads(tensor) for tensor in (query, key, value))
        current_key, current_value = key, value
        if kv_cache is not None and kv_cache.entries:
            key = torch.cat([entry[0] for entry in kv_cache.entries] + [key])
            value = torch.cat([entry[1] for entry in kv_cache.entries] + [value])
        query, key, value = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (query, key, value))
        hidden_states = attention(query, key, value, attn_mask=attn_mask, scale=self.softmax_scale)
        hidden_states = hidden_states.squeeze(0).transpose(0, 1)
        if parallel is not None:
            hidden_states = parallel.to_sequence(hidden_states)
        hidden_states = hidden_states.reshape(sequence, self.inner_dim)
        hidden_states = self.to_out[1](self.to_out[0](hidden_states))
        if return_kv:
            return hidden_states, current_key, current_value
        return hidden_states


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * nn.functional.silu(gate)


class MiniMaxH3FeedForward(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int) -> None:
        super().__init__()
        self.net = nn.ModuleList(
            [SwiGLU(hidden_size, ffn_dim), nn.Dropout(0.0), nn.Linear(ffn_dim, hidden_size, bias=False)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            hidden_states = layer(hidden_states)
        return hidden_states


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    def __init__(self, time_embed_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * ADALN_MODALITIES, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(nn.functional.silu(temb))
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class MiniMaxH3AdaLayerNormOut(nn.Module):
    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(nn.functional.silu(temb)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_head_dim, ffn_dim, norm_eps, qk_norm_eps):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = MiniMaxH3FeedForward(hidden_size, ffn_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_dim,
        num_layers,
        norm_eps,
        qk_norm_eps,
        final_norm_eps,
    ):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    hidden_size, num_attention_heads, attention_head_dim, ffn_dim, norm_eps, qk_norm_eps
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor, use_gradient_checkpointing: bool = False) -> torch.Tensor:
        for block in self.refiner_blocks:
            if use_gradient_checkpointing:
                hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(
        self, hidden_size, num_attention_heads, attention_head_dim, ffn_dim, time_embed_dim, norm_eps, qk_norm_eps
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = MiniMaxH3FeedForward(hidden_size, ffn_dim)
        self.adaln_proj = MiniMaxH3AdaLayerNormModulation(time_embed_dim, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb,
        adaln_indices,
        rope,
        attn_mask=None,
        kv_cache: LayerKVCache | None = None,
        return_kv: bool = False,
        parallel: SequenceParallel | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)
        norm = self.norm1(hidden_states)
        norm = norm * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attended = self.attn(norm, rope, attn_mask, kv_cache, return_kv, parallel)
        if return_kv:
            attended, key, value = attended
        hidden_states = hidden_states + gate_msa.index_select(0, adaln_indices) * attended
        norm = self.norm2(hidden_states)
        norm = norm * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        hidden_states = hidden_states + gate_mlp.index_select(0, adaln_indices) * self.ff(norm)
        if return_kv:
            return hidden_states, key, value
        return hidden_states


class MiniMaxH3DiT(nn.Module):
    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.sp_group: dist.ProcessGroup | None = None
        video_patch_dim = in_channels * math.prod(patch_size)
        self.proj_in = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(audio_in_channels, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_proj = MiniMaxH3TimeProjection(freq_dim)
        self.time_embedder = MiniMaxH3TimeEmbedder(freq_dim, time_embed_hidden_dim, time_embed_dim)
        self.rope = MiniMaxH3Rope(rope_freq_dim, rope_theta)
        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_dim,
            num_refiner_layers,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3TransformerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    time_embed_dim,
                    norm_eps,
                    qk_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = MiniMaxH3AdaLayerNormOut(hidden_size, time_embed_dim, final_norm_eps)
        self.proj_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(hidden_size, audio_in_channels, bias=True)

    def set_sequence_parallel(self, group: dist.ProcessGroup | None) -> None:
        if group is not None:
            heads = self.transformer_blocks[0].attn.heads
            size = dist.get_world_size(group)
            if heads % size:
                raise ValueError(f"num_attention_heads={heads} must be divisible by sp_size={size}")
        self.sp_group = group

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def forward(
        self,
        video,
        audio,
        position_ids,
        timesteps,
        timestep_indices,
        token_tags,
        prompt,
        video_indices,
        audio_indices,
        text_indices,
        use_gradient_checkpointing=False,
        attn_mask=None,
        kv_cache: KVCache | None = None,
        update_cache=False,
        text_lengths=None,
        cache_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if update_cache and kv_cache is None:
            raise ValueError("update_cache=True requires a KV cache")

        parallel = SequenceParallel(self.sp_group, position_ids.shape[0])
        rope = self.rope(parallel.split(position_ids))
        with torch.autocast("cuda", enabled=False):
            video = self.proj_in(video.float())
            audio = self.audio_proj_in(audio.float())
            temb = self.time_embedder(self.time_proj(timesteps).float())

        text = self.context_embedder(prompt)
        if text.shape[0]:
            # Each prompt refines only its own tokens.
            parts = text.split(text_lengths or len(text))
            text = torch.cat([self.token_refiner(part, use_gradient_checkpointing) for part in parts])
        hidden_states = text.new_zeros((position_ids.shape[0], self.hidden_size))
        hidden_states = hidden_states.index_copy(0, text_indices, text)
        hidden_states = hidden_states.index_copy(0, video_indices, video.to(text.dtype))
        hidden_states = hidden_states.index_copy(0, audio_indices, audio.to(text.dtype))
        adaln_indices = timestep_indices * ADALN_MODALITIES + token_tags

        if kv_cache is not None and kv_cache.ref_image_boost_scale != 1.0:
            key_count = sum(key.shape[0] for key, _ in kv_cache.layers[0].entries) + hidden_states.shape[0]
            # Fused SDPA needs an aligned row stride. Broadcast one bias row to all queries.
            attn_mask = hidden_states.new_zeros((1, (key_count + 7) // 8 * 8))[:, :key_count]
            attn_mask.index_fill_(1, kv_cache.ref_image_positions, math.log(kv_cache.ref_image_boost_scale))

        hidden_states = parallel.split(hidden_states)
        adaln_indices = parallel.split(adaln_indices)
        timestep_indices = parallel.split(timestep_indices)

        for index, block in enumerate(self.transformer_blocks):
            layer_cache = None
            if kv_cache is not None:
                layer_cache = kv_cache.layers.get(index)
                if update_cache and layer_cache is None:
                    layer_cache = LayerKVCache(kv_cache.max_chunks, kv_cache.sink_chunks)
                    kv_cache.layers[index] = layer_cache
            if use_gradient_checkpointing:
                if layer_cache is not None:
                    # Later chunks mutate the live cache before backward recomputes this block.
                    snapshot = LayerKVCache(layer_cache.max_chunks, layer_cache.sink_chunks)
                    snapshot.entries = list(layer_cache.entries)
                    layer_cache = snapshot
                hidden_states = checkpoint(
                    block,
                    hidden_states,
                    temb,
                    adaln_indices,
                    rope,
                    attn_mask,
                    layer_cache,
                    update_cache,
                    parallel,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states, temb, adaln_indices, rope, attn_mask, layer_cache, update_cache, parallel
                )
            if update_cache:
                hidden_states, key, value = hidden_states
                if cache_rows is not None:
                    key, value = key[:cache_rows].clone(), value[:cache_rows].clone()
                # Checkpoint recomputation must not write to the live cache.
                kv_cache.layers[index].append(key, value)

        if update_cache:
            return None

        hidden_states = self.norm_out(hidden_states, temb, timestep_indices)
        with torch.autocast("cuda", enabled=False):
            hidden_states = hidden_states.float()
            video = parallel.gather(self.proj_out(hidden_states)).index_select(0, video_indices)
            audio = parallel.gather(self.audio_proj_out(hidden_states)).index_select(0, audio_indices)
        return video, audio


def create_empty_mixed_precision_h3(config: Mapping[str, Any], *, device: torch.device | str = "cpu") -> MiniMaxH3DiT:
    """Materialize an uninitialized DiT with the official inference storage dtypes."""
    with torch.device("meta"):
        model = MiniMaxH3DiT(**config).to(torch.bfloat16)
        for layer in (model.proj_in, model.audio_proj_in, model.time_embedder, model.proj_out, model.audio_proj_out):
            layer.to(torch.float32)
    return model.to_empty(device=device)


def fully_shard_h3(model: MiniMaxH3DiT, mesh, *, ignored_params: set[nn.Parameter] | None = None) -> None:
    """Shard H3 by compute dtype, optionally leaving adapters replicated."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    bf16_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    fp32_policy = MixedPrecisionPolicy(
        param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
    )

    def shard(modules: Sequence[nn.Module], policy: MixedPrecisionPolicy) -> None:
        for module in modules:
            fully_shard(module, mesh=mesh, reshard_after_forward=True, mp_policy=policy, ignored_params=ignored_params)

    bf16_modules = [
        *model.token_refiner.refiner_blocks,
        *model.transformer_blocks,
        model.context_embedder,
        model.token_refiner.final_norm,
        model.norm_out,
    ]
    fp32_modules = [model.proj_in, model.audio_proj_in, model.time_embedder, model.proj_out, model.audio_proj_out]
    shard(bf16_modules, bf16_policy)
    shard(fp32_modules, fp32_policy)
    # Every parameter-owning child is already grouped; the root only defines the execution boundary.
    fully_shard(model, mesh=mesh, reshard_after_forward=False, mp_policy=fp32_policy, ignored_params=ignored_params)


def load_full_state_rank0_broadcast(model: nn.Module, path: str | Path) -> None:
    """Rank 0 reads the official full state; DCP broadcasts into DTensor shards."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    state = load_safetensors(path) if dist.get_rank() == 0 else {}
    set_model_state_dict(model, state, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
