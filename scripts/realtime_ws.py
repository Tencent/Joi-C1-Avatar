# Modified for Joi Avatar. Real-time single-GPU WebSocket streaming with splice + DIS fallback.
"""Real-time WebSocket endpoint (/v1/realtime/video) compatible with H3 / DSH clients."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import gc
import io
import json
import logging
import math
import os
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any, Callable
import uuid

import av
import numpy as np
import torch
import torch.nn.functional as F

from bundle_paths import H3_MODEL_DIR, MODEL_ROOT, WGT_DIR, setup_sys_path

setup_sys_path()

from avatar.conditioning_cache import default_cache
from avatar.h3.attention import (
    default_backend_preference,
    get_backend,
    kvcache_backend_name,
    set_backend,
    use_kv_varlen,
    varlen_backend_name,
)
from avatar.h3.audio_conditioning import AudioConditioner
from avatar.h3.conditioning import VideoConditioner
from avatar.h3.dataset import (
    AUDIO_SAMPLE_RATE,
    DataError,
    FPS,
    apply_resolution,
    frames_to_tensor,
    orient_image,
    reference_resolution,
    square_center_crop_resolution,
)
from avatar.h3.dis_splice import DEFAULT_DIS_TIMEOUT_S, dis_splice_bridge, linear_crossfade_bridge
from avatar.h3.live_vae import TAEH3Decoder
from avatar.h3.model import (
    ADALN_MODALITIES,
    PackedSequenceBuilder,
    pack_audio,
    patchify_video,
)
from avatar.h3.pcm_stream import AUDIO_TOKENS_PER_SECOND, PCMFormat, RollingPCM, _audio_end
from avatar.h3.pipeline import FlowMatchScheduler
from avatar.h3.utils import prepare_anchors, to_device
from profiles import (
    CHECKPOINT_NAME,
    DEFAULT_PROFILE,
    PROFILES,
    QUICKSR_NAME,
    SHA44,
    SHA_QUICKSR,
    is_square_only_mode,
    output_dimensions,
    resolve_recavsr720_mode,
    resolve_recavsr_dir,
    resolve_video_codec,
    schedule,
    target_latent_hw,
)
from h3_runtime_opt import H3RuntimeOptConfig, load_h3_runtime_opt

log = logging.getLogger("joi.realtime_ws")

MAX_START_BYTES = 10 * 1024 * 1024
DEFAULT_WINDOW_S = 2.25
DEFAULT_PREFETCH_S = 1.0
DEFAULT_LOOKAHEAD_TOKENS = 6
DEFAULT_SPLICE_INTERP_FRAMES = 5
DEFAULT_SPLICE_COMMIT_MARGIN_S = 0.45
DEFAULT_SPLICE_RING_CHUNKS = 6
VIDEO_TIMESCALE = 24000
VIDEO_TICKS_PER_FRAME = VIDEO_TIMESCALE // FPS  # 1000 ticks per 1/24s frame


# --------------------------------------------------------------------------- #
# fMP4 tfdt shifting (keeps init segment byte-identical across splices)       #
# --------------------------------------------------------------------------- #


def _iter_boxes(buf: memoryview, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = struct.unpack_from(">I", buf, pos)[0]
        box_type = bytes(buf[pos + 4 : pos + 8])
        hdr = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        yield box_type, pos, pos + hdr, pos + size
        pos += size


def shift_fmp4_tfdt(data: bytes, video_delta_ticks: int, audio_delta_ticks: int) -> bytes:
    """Shift moof/traf/tfdt baseMediaDecodeTime in-place on a copy for track 1 (video) & track 2 (audio)."""
    if not video_delta_ticks and not audio_delta_ticks:
        return data
    out = bytearray(data)
    view = memoryview(out)
    for btype, _, body_start, box_end in _iter_boxes(view, 0, len(out)):
        if btype != b"moof":
            continue
        for ctype, _, c_body, c_end in _iter_boxes(view, body_start, box_end):
            if ctype != b"traf":
                continue
            track_id = None
            tfdt_pos = None
            for ttype, _, t_body, t_end in _iter_boxes(view, c_body, c_end):
                if ttype == b"tfhd" and t_body + 8 <= t_end:
                    track_id = struct.unpack_from(">I", view, t_body + 4)[0]
                elif ttype == b"tfdt" and t_body + 8 <= t_end:
                    tfdt_pos = (t_body, t_end)
            if track_id is None or tfdt_pos is None:
                continue
            delta = video_delta_ticks if track_id == 1 else audio_delta_ticks if track_id == 2 else 0
            if not delta:
                continue
            t_body, t_end = tfdt_pos
            version = out[t_body]
            if version == 1 and t_body + 12 <= t_end:
                cur = struct.unpack_from(">Q", view, t_body + 4)[0]
                struct.pack_into(">Q", out, t_body + 4, max(0, cur + delta))
            elif version == 0 and t_body + 8 <= t_end:
                cur = struct.unpack_from(">I", view, t_body + 4)[0]
                struct.pack_into(">I", out, t_body + 4, max(0, cur + delta) & 0xFFFFFFFF)
    return bytes(out)


# --------------------------------------------------------------------------- #
# Demand-window flow control (protocol version=1)                             #
# --------------------------------------------------------------------------- #


class RealtimeFlowControl:
    """Demand-window flow controller matching the H3 / kDiT version=1 protocol."""

    def __init__(
        self,
        session_id: str,
        *,
        initial_window_s: float = DEFAULT_WINDOW_S,
        max_window_s: float = DEFAULT_WINDOW_S,
        prefetch_s: float = DEFAULT_PREFETCH_S,
        allow_fragment_overrun: bool = True,
        notify_change: Callable[[], None] | None = None,
    ):
        self.session_id = session_id
        self.initial_window_s = float(initial_window_s)
        self.max_window_s = float(max_window_s)
        self.prefetch_s = float(prefetch_s)
        self.allow_fragment_overrun = bool(allow_fragment_overrun)
        self._notify_change = notify_change
        self._cond = threading.Condition()
        self._update_id = -1
        self._last_update_s = 0.0
        self._consumed_s = 0.0
        self._buffered_s = 0.0
        self._desired_s = self.initial_window_s
        self._paused = False
        self._draining = False
        self._closed = False
        self._send_started_s = 0.0
        self._max_delivered_s = 0.0
        self._output_admitted_s = 0.0
        self._splice_id = 0

    def _notify(self) -> None:
        self._cond.notify_all()
        if self._notify_change is not None:
            self._notify_change()

    def update(
        self,
        *,
        update_id: int,
        consumed_until_s: float,
        buffered_until_s: float,
        desired_until_s: float,
        paused: bool,
        splice_id: int = 0,
    ) -> bool:
        with self._cond:
            if type(update_id) is not int or update_id < 0 or type(paused) is not bool:
                raise ValueError("invalid flow update identity or pause state")
            if update_id <= self._update_id or self._closed or self._draining:
                return False
            vals = (float(consumed_until_s), float(buffered_until_s), float(desired_until_s))
            if not all(math.isfinite(v) and v >= 0.0 for v in vals):
                raise ValueError("flow positions must be finite nonnegative media seconds")
            c_s, b_s, d_s = vals
            delivered_bound = max(self._send_started_s, self._max_delivered_s)
            if c_s + 1e-6 < self._consumed_s or c_s > delivered_bound + 1e-6:
                raise ValueError("consumption must advance within delivered media")
            if min(b_s, d_s) + 1e-6 < c_s:
                raise ValueError("buffer and demand must not precede consumption")
            if d_s - c_s > self.max_window_s + 1e-6:
                raise ValueError("requested media window exceeds the session limit")
            self._update_id = update_id
            self._last_update_s = time.monotonic()
            self._consumed_s, self._buffered_s, self._desired_s = c_s, b_s, d_s
            self._paused = paused
            self._notify()
            return True

    def estimated_consumed_s(self) -> float:
        with self._cond:
            if self._paused or self._last_update_s <= 0.0 or self._consumed_s <= 0.0:
                return self._consumed_s
            elapsed = max(0.0, min(0.30, time.monotonic() - self._last_update_s))
            bound = max(self._buffered_s, self._send_started_s, self._consumed_s)
            return min(bound, self._consumed_s + elapsed)

    def splice(self, cut_time_s: float, splice_id: int) -> None:
        with self._cond:
            self._splice_id = max(self._splice_id, int(splice_id))
            self._max_delivered_s = max(self._max_delivered_s, self._send_started_s)
            self._output_admitted_s = cut_time_s
            self._send_started_s = max(self._consumed_s, cut_time_s)
            self._buffered_s = min(self._buffered_s, max(self._consumed_s, cut_time_s))
            self._notify()

    def can_buffer(self, media_end_s: float) -> bool:
        with self._cond:
            return not self._closed and (
                self._draining or (not self._paused and media_end_s <= self._desired_s + self.prefetch_s + 1e-6)
            )

    def wait_for_output(
        self,
        media_end_s: float,
        should_stop: Callable[[], bool],
        *,
        interrupt: Callable[[], bool] | None = None,
    ) -> bool:
        with self._cond:
            while True:
                if self._closed or should_stop():
                    return False
                if self.can_buffer(media_end_s):
                    self._output_admitted_s = max(self._output_admitted_s, media_end_s)
                    return True
                if interrupt is not None and interrupt():
                    return False
                self._cond.wait(0.05)

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def can_deliver(self, media_end_s: float) -> bool:
        with self._cond:
            if self._closed:
                return False
            if self._draining:
                return True
            if self._paused:
                return False
            if media_end_s <= self._desired_s + 1e-6:
                return True
            return (
                self.allow_fragment_overrun
                and self._send_started_s + 1e-6 < self._desired_s
                and media_end_s <= self._desired_s + self.prefetch_s + 1e-6
            )

    def begin_delivery(self, media_end_s: float) -> bool:
        with self._cond:
            if not self.can_deliver(media_end_s):
                return False
            self._send_started_s = max(self._send_started_s, media_end_s)
            self._max_delivered_s = max(self._max_delivered_s, self._send_started_s)
            return True

    def drain(self) -> None:
        with self._cond:
            self._draining = True
            self._notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._notify()

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "consumed_until_s": self._consumed_s,
                "buffered_until_s": self._buffered_s,
                "desired_until_s": self._desired_s,
                "output_admitted_until_s": self._output_admitted_s,
                "delivery_started_until_s": self._send_started_s,
                "splice_id": self._splice_id,
                "paused": self._paused,
                "draining": self._draining,
                "closed": self._closed,
            }


# --------------------------------------------------------------------------- #
# Splice-capable fragmented MP4 encoder                                       #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EncodedFragment:
    data: bytes
    splice_id: int
    start_frame: int
    num_frames: int
    start_sample: int
    num_samples: int
    sample_rate: int

    @property
    def end_s(self) -> float:
        return (self.start_frame + self.num_frames) / FPS


class RealtimeMuxer:
    """Fragmented MP4 muxer with per-batch flushing and tfdt-shifted splice resets."""

    def __init__(self, width: int, height: int, audio_rate: int = 24000, audio_channels: int = 1, *, codec: str | None = None):
        self.width = int(width)
        self.height = int(height)
        self.audio_rate = int(audio_rate)
        self.audio_channels = int(audio_channels)
        self._codec_pref = codec
        self.video_codec = "libx264"
        self.frames = 0
        self.samples = 0
        self.splice_id = 0
        self._video_offset_frames = 0
        self._audio_offset_samples = 0
        self._local_frames = 0
        self._local_samples = 0
        self.audio = torch.empty(self.audio_channels, 0, dtype=torch.float32)
        self._buf = bytearray()
        self.init_segment: bytes = b""
        self.mime_type: str = 'video/mp4; codecs="avc1.42c01f, mp4a.40.2"'
        self._container = None
        self._video = None
        self._audio = None
        self._flush_fns = None
        self._ctx_ptr = None
        self._open_container(capture_init=True)

    def _open_container(self, *, capture_init: bool) -> None:
        from run_realtime_loop import _avformat_ctx_ptr, _resolve_ffmpeg_flush

        self._flush_fns = _resolve_ffmpeg_flush()
        movflags = (
            "empty_moov+frag_custom+default_base_moof"
            if self._flush_fns
            else "empty_moov+frag_keyframe+default_base_moof"
        )
        codec_pref = (
            self._codec_pref if self._codec_pref is not None else os.getenv("JOI_VIDEO_CODEC", "x264")
        ).strip().lower()
        want_nvenc = codec_pref in ("nvenc", "h264_nvenc")
        keyint = 34 if self._flush_fns else 16
        self.keyint = keyint
        attempts = (True, False) if want_nvenc else (False,)
        for use_nvenc in attempts:
            self._buf.clear()
            container = None
            try:
                container = av.open(
                    self,
                    "w",
                    format="mp4",
                    options={
                        "movflags": movflags,
                        "video_track_timescale": str(VIDEO_TIMESCALE),
                        "max_interleave_delta": "30000",
                    },
                )
                self._ctx_ptr = _avformat_ctx_ptr(container) if self._flush_fns else None
                container.metadata["comment"] = "AI-generated video | Joi Avatar | Powered by MiniMax H3"
                if use_nvenc:
                    video = container.add_stream("h264_nvenc", rate=FPS)
                    video.width, video.height = self.width, self.height
                    video.pix_fmt = "yuv420p"
                    video.options = {
                        "preset": "p1",
                        "tune": "ll",
                        "rc": "constqp",
                        "qp": "20",
                        "bf": "0",
                        "g": str(keyint),
                    }
                else:
                    video = container.add_stream("libx264", rate=FPS)
                    video.width, video.height = self.width, self.height
                    video.pix_fmt = "yuv420p"
                    video.options = {
                        "preset": "ultrafast",
                        "tune": "zerolatency",
                        "crf": "20",
                        "x264-params": f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0",
                    }
                    video.codec_context.thread_count = 4
                audio = container.add_stream("aac", rate=self.audio_rate)
                audio.layout = "mono" if self.audio_channels == 1 else "stereo"
                container.start_encoding()
                self._container = container
                self._video = video
                self._audio = audio
                self.video_codec = "h264_nvenc" if use_nvenc else "libx264"
                break
            except Exception:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
                if not use_nvenc:
                    raise
        init_bytes = bytes(self._buf)
        self._buf.clear()
        if capture_init and init_bytes:
            self.init_segment = init_bytes
            idx = init_bytes.find(b"avcC")
            if idx >= 0 and idx + 8 <= len(init_bytes):
                profile_hex = init_bytes[idx + 5 : idx + 8].hex()
                self.mime_type = f'video/mp4; codecs="avc1.{profile_hex}, mp4a.40.2"'

    def write(self, data: bytes) -> int:
        self._buf.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def _flush_fragment(self) -> None:
        if not self._flush_fns or not self._ctx_ptr:
            return
        interleaved, write_frame = self._flush_fns
        rc = interleaved(self._ctx_ptr, None)
        if rc < 0:
            raise RuntimeError(f"av_interleaved_write_frame flush failed: {rc}")
        rc = write_frame(self._ctx_ptr, None)
        if rc < 0:
            raise RuntimeError(f"av_write_frame flush failed: {rc}")

    def feed_pcm(self, pcm: torch.Tensor) -> None:
        if pcm is None or not pcm.shape[-1]:
            return
        part = pcm.detach().cpu().float()
        if part.shape[0] != self.audio_channels:
            if self.audio_channels == 1:
                part = part.mean(dim=0, keepdim=True)
            else:
                part = part[:1].expand(self.audio_channels, -1).contiguous()
        self.audio = torch.cat((self.audio, part), dim=-1) if self.audio.shape[-1] else part

    def reset_for_splice(self, cut_frame: int, cut_sample: int, splice_id: int) -> None:
        self._close_current(drop=True)
        self.frames = int(cut_frame)
        self.samples = int(cut_sample)
        self.splice_id = int(splice_id)
        self._video_offset_frames = int(cut_frame)
        self._audio_offset_samples = int(cut_sample)
        self._local_frames = 0
        self._local_samples = 0
        self.audio = torch.empty(self.audio_channels, 0, dtype=torch.float32)
        self._open_container(capture_init=False)

    def encode_batch(self, rgb_frames: np.ndarray) -> list[EncodedFragment]:
        """Encode [N, H, W, 3] uint8 RGB frames paired with staged PCM into fMP4 fragment(s)."""
        if rgb_frames is None or not len(rgb_frames):
            return []
        start_frame = self.frames
        start_sample = self.samples
        layout = "mono" if self.audio_channels == 1 else "stereo"
        for rgb in rgb_frames:
            vframe = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
            vframe.pts = self._local_frames
            vframe.time_base = Fraction(1, FPS)
            for pkt in self._video.encode(vframe):
                self._container.mux(pkt)
            self._local_frames += 1
            self.frames += 1

            target_local_samples = round(self._local_frames * self.audio_rate / FPS)
            need = max(0, target_local_samples - self._local_samples)
            if need:
                have = self.audio.shape[-1]
                if have >= need:
                    chunk = self.audio[:, :need]
                    self.audio = self.audio[:, need:]
                elif have > 0:
                    chunk = F.pad(self.audio, (0, need - have))
                    self.audio = torch.empty(self.audio_channels, 0, dtype=torch.float32)
                else:
                    chunk = torch.zeros(self.audio_channels, need, dtype=torch.float32)
                aframe = av.AudioFrame.from_ndarray(chunk.contiguous().numpy(), format="fltp", layout=layout)
                aframe.pts = self._local_samples
                aframe.time_base = Fraction(1, self.audio_rate)
                aframe.sample_rate = self.audio_rate
                for pkt in self._audio.encode(aframe):
                    self._container.mux(pkt)
                self._local_samples += need
                self.samples += need

        if self._flush_fns:
            self._flush_fragment()
        raw = bytes(self._buf)
        self._buf.clear()
        if not raw:
            return []
        shifted = shift_fmp4_tfdt(
            raw,
            self._video_offset_frames * VIDEO_TICKS_PER_FRAME,
            self._audio_offset_samples,
        )
        return [
            EncodedFragment(
                data=shifted,
                splice_id=self.splice_id,
                start_frame=start_frame,
                num_frames=self.frames - start_frame,
                start_sample=start_sample,
                num_samples=self.samples - start_sample,
                sample_rate=self.audio_rate,
            )
        ]

    def finish(self) -> list[EncodedFragment]:
        start_frame = self.frames
        start_sample = self.samples
        raw = self._close_current(drop=False)
        if not raw:
            return []
        shifted = shift_fmp4_tfdt(
            raw,
            self._video_offset_frames * VIDEO_TICKS_PER_FRAME,
            self._audio_offset_samples,
        )
        return [
            EncodedFragment(
                data=shifted,
                splice_id=self.splice_id,
                start_frame=start_frame,
                num_frames=max(0, self.frames - start_frame),
                start_sample=start_sample,
                num_samples=max(0, self.samples - start_sample),
                sample_rate=self.audio_rate,
            )
        ]

    def _close_current(self, *, drop: bool) -> bytes:
        if self._container is None:
            return b""
        try:
            if not drop:
                for stream in (self._video, self._audio):
                    if stream is not None:
                        for pkt in stream.encode():
                            self._container.mux(pkt)
            self._container.close()
        except Exception:
            pass
        raw = b"" if drop else bytes(self._buf)
        self._buf.clear()
        self._container = self._video = self._audio = None
        return raw


# --------------------------------------------------------------------------- #
# Streaming H3 chunk position builder (exact parity with PackedSequenceBuilder)
# --------------------------------------------------------------------------- #


class StreamingTimeline:
    """Build per-chunk H3 RoPE/position tensors on demand for unbounded PCM streams."""

    def __init__(
        self,
        dit,
        initial_text_len: int,
        latent_h: int,
        latent_w: int,
        ref_blocks: list[dict[str, Any]],
        *,
        video_channels: int = 24,
        chunk_size: int = 5,
        prefix_anchor_chunks: int = 7,
        history: int = 2,
        sink: int = 1,
        device: str = "cuda",
    ):
        self.dit = dit
        self.initial_text_len = int(initial_text_len)
        self.latent_h = int(latent_h)
        self.latent_w = int(latent_w)
        self.ref_blocks = ref_blocks
        self.video_channels = int(video_channels)
        self.chunk_size = int(chunk_size)
        self.prefix_anchor_chunks = int(prefix_anchor_chunks)
        self.history = int(history)
        self.sink = int(sink)
        self.device = torch.device(device)
        self.frame_grid, self.w_grid = PackedSequenceBuilder.frame_grid(self.latent_h, self.latent_w)
        self.frame_rows = self.frame_grid.shape[0]
        # Reference image block adds +1.0 to time_cursor after initial text tokens.
        self.time_origin = float(self.initial_text_len) + float(len(ref_blocks))

    def chunk_start_time(self, chunk_index: int) -> float:
        return self.time_origin + PackedSequenceBuilder.temporal_span(chunk_index * self.chunk_size)

    def build_prefix_pack(self, text_tags: torch.Tensor, apply_chunk: int) -> dict[str, torch.Tensor]:
        text_len = len(text_tags)
        dummy_v = [1, self.video_channels, self.chunk_size, self.latent_h, self.latent_w]
        dummy_a = [2, 32, _audio_end(self.chunk_size)]
        prefix, first, *_ = PackedSequenceBuilder.build_ar_inference(
            text_tags, dummy_v, dummy_a, self.chunk_size, ref_blocks=self.ref_blocks
        )
        anchor_chunk = max(0, int(apply_chunk) - self.prefix_anchor_chunks)
        target_t = self.chunk_start_time(anchor_chunk)
        prefix["position_ids"][:, 0] += target_t - float(first["position_ids"][:, 0].min().item())
        return prefix

    def build_chunk_input(
        self,
        chunk_index: int,
        video_latents_t: int,
        audio_start: int,
        audio_stop: int,
        encode_stop: int,
        audio_latents: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]], int]:
        """Build (template, video_pos, adaln_tags, rope) and committed token count for one streaming chunk."""
        audio_channels = int(audio_latents.shape[0])
        main_audio_t = audio_stop - audio_start
        lh_audio_t = max(0, encode_stop - audio_stop)
        main_audio_rows = main_audio_t * audio_channels
        video_rows = video_latents_t * self.frame_rows
        lh_audio_rows = lh_audio_t * audio_channels
        committed_rows = main_audio_rows + video_rows
        total_rows = committed_rows + lh_audio_rows

        pos_ids = torch.zeros((total_rows, 3), dtype=torch.float64)
        tags = torch.empty(total_rows, dtype=torch.long)

        # 1. Current chunk audio rows
        a_times = self.time_origin + torch.arange(audio_start, audio_stop, dtype=torch.float64)
        pos_ids[:main_audio_rows, 0] = a_times.repeat(audio_channels)
        pos_ids[:main_audio_rows, 2] = PackedSequenceBuilder.audio_axis(self.w_grid, main_audio_t, main_audio_rows)
        tags[:main_audio_rows] = 2

        # 2. Current chunk video rows
        v_origin = self.chunk_start_time(chunk_index)
        v_slice = slice(main_audio_rows, committed_rows)
        pos_ids[v_slice] = PackedSequenceBuilder.video_grid(video_latents_t, self.frame_grid, v_origin)
        tags[v_slice] = 0

        # 3. Lookahead audio rows (appended after video, never committed to KV cache)
        if lh_audio_rows > 0:
            lh_times = self.time_origin + torch.arange(audio_stop, encode_stop, dtype=torch.float64)
            pos_ids[committed_rows:, 0] = lh_times.repeat(audio_channels)
            pos_ids[committed_rows:, 2] = PackedSequenceBuilder.audio_axis(self.w_grid, lh_audio_t, lh_audio_rows)
            tags[committed_rows:] = 2

        pos_ids_gpu = pos_ids.to(self.device)
        tags_gpu = tags.to(self.device)
        template = torch.zeros((total_rows, self.dit.hidden_size), dtype=torch.bfloat16, device=self.device)

        # Pack main audio + lookahead audio
        a_main = pack_audio(audio_latents[:, :, :main_audio_t].to(self.device, torch.float32))
        if lh_audio_t > 0:
            a_lh = pack_audio(audio_latents[:, :, main_audio_t : main_audio_t + lh_audio_t].to(self.device, torch.float32))
            a_all = torch.cat((a_main, a_lh), dim=0)
            a_pos = torch.cat(
                (
                    torch.arange(0, main_audio_rows, device=self.device),
                    torch.arange(committed_rows, total_rows, device=self.device),
                )
            )
        else:
            a_all = a_main
            a_pos = torch.arange(0, main_audio_rows, device=self.device)
        template.index_copy_(0, a_pos, self.dit.audio_proj_in(a_all).bfloat16())

        video_pos = torch.arange(main_audio_rows, committed_rows, device=self.device)
        adaln_tags = torch.where(tags_gpu == 0, tags_gpu, tags_gpu + ADALN_MODALITIES)
        rope = self.dit.rope(pos_ids_gpu)
        return (template, video_pos, adaln_tags, rope), committed_rows

    def sink_rotation(self, chunk_index: int):
        if not self.sink or chunk_index <= self.history:
            return None
        delta = self.chunk_start_time(chunk_index) - self.chunk_start_time(self.history)
        return self.dit.rope(torch.tensor([[delta, 0.0, 0.0]], device=self.device))


# --------------------------------------------------------------------------- #
# Persistent lazy-loaded single-GPU runtime                                   #
# --------------------------------------------------------------------------- #


class RealtimeRuntime:
    """Holds reusable H3 + TAEH3 + VAE weights across WebSocket sessions."""

    def __init__(self, profile: str = DEFAULT_PROFILE):
        self.profile = profile
        self._lock = threading.Lock()
        self.loaded_profile: str | None = None
        self.opt: H3RuntimeOptConfig | None = None
        self.elite = None
        self.decoder = None
        self.upscaler = None
        self.upscaler_mode: str | None = None
        self.video_cond = None
        self.audio_cond = None

    def _sync_upscaler_locked(self, sr_mode: str | None) -> None:
        if not sr_mode:
            self.upscaler = None
            self.upscaler_mode = None
            return
        if self.upscaler is not None and self.upscaler_mode == sr_mode:
            return
        self.upscaler = None
        self.upscaler_mode = None
        if sr_mode == "quicksr_1.5x":
            from avatar.h3.quicksrnet import QuickSRNetUpscaler
            from turbo_assets import verify_file as verify

            quicksr_path = MODEL_ROOT / QUICKSR_NAME
            if not quicksr_path.is_file():
                raise FileNotFoundError(
                    f"Missing converted QuickSRNet weights {quicksr_path}. "
                    "Run `python run.py assets prepare` to download and convert QuickSRNet_Small_1.5x."
                )
            verify(quicksr_path, SHA_QUICKSR)
            self.upscaler = QuickSRNetUpscaler(quicksr_path, device="cuda", microbatch=4)
            self.upscaler_mode = sr_mode
        elif sr_mode == "recavsr_720p":
            from avatar.h3.recavsr720 import ReCaVSR720Upscaler

            recavsr_dir = resolve_recavsr_dir(MODEL_ROOT)
            self.upscaler = ReCaVSR720Upscaler(recavsr_dir, device="cuda:0")
            self.upscaler_mode = sr_mode
        else:
            raise ValueError(f"Unsupported sr mode: {sr_mode}")

    def ensure_loaded(self, profile: str | None = None):
        target_profile = profile or self.profile
        # RTX 50-series 352p P0 low-VRAM config activates ONLY on RTX 50xx (SM120) for 352p profiles.
        # RTX 4090 (SM89) keeps its original defaults completely unchanged.
        opt = load_h3_runtime_opt(profile=target_profile)
        sr_mode = schedule(target_profile, live=True).get("sr")
        with self._lock:
            if self.elite is not None and self.opt == opt:
                self._sync_upscaler_locked(sr_mode)
                self.loaded_profile = target_profile
                return self
            if self.elite is not None:
                self._unload_locked()
            from elite44l.packed import Packed44
            from turbo_assets import verify_file as verify

            set_backend(default_backend_preference())
            torch.cuda.set_device(0)
            if opt.ws_cuda_pool_gib is not None:
                total_mem = torch.cuda.get_device_properties(0).total_memory
                try:
                    torch.cuda.set_per_process_memory_fraction(min(1.0, opt.ws_cuda_pool_gib * 2**30 / total_mem))
                except Exception as exc:
                    log.warning("set_per_process_memory_fraction(%.2f GiB) skipped: %s", opt.ws_cuda_pool_gib, exc)
            if os.name == "nt":
                from torch._inductor import config as compiler

                compiler.use_static_cuda_launcher = False
            checkpoint = MODEL_ROOT / CHECKPOINT_NAME
            verify(checkpoint, SHA44)
            if sr_mode == "quicksr_1.5x":
                quicksr_path = MODEL_ROOT / QUICKSR_NAME
                if not quicksr_path.is_file():
                    raise FileNotFoundError(
                        f"Missing converted QuickSRNet weights {quicksr_path}. "
                        "Run `python run.py assets prepare` to download and convert QuickSRNet_Small_1.5x."
                    )
                verify(quicksr_path, SHA_QUICKSR)
            elif sr_mode == "recavsr_720p":
                recavsr_dir = resolve_recavsr_dir(MODEL_ROOT)
                if not (recavsr_dir / "transformer.safetensors").is_file():
                    raise FileNotFoundError(
                        f"Missing ReCaVSR-5B 720p weights at {recavsr_dir}. "
                        "Run `python run.py assets prepare --scope upload --profile recavsr720` or set JOI_RECAVSR_DIR."
                    )
            audio_dev = "cpu" if opt.ws_audio_cpu else "cuda"
            video_dev = "cpu" if opt.ws_video_cpu else "cuda"
            sr_name = (
                "ReCaVSR-5B EMA-150 (INT8-ConvRot + Wavelet-EMA)"
                if sr_mode == "recavsr_720p"
                else ("QuickSRNet_Small_1.5x" if sr_mode == "quicksr_1.5x" else "none")
            )
            log.info(
                "Loading RealtimeRuntime profile=%s attn=%s kv=%s varlen=%s kv_varlen=%s "
                "video_dev=%s audio_dev=%s p0_lowvram=%s h3_nvfp4=%s sr=%s pool_gib=%s opt=%s",
                target_profile,
                get_backend(),
                kvcache_backend_name(),
                varlen_backend_name(),
                use_kv_varlen(),
                video_dev,
                audio_dev,
                opt.h3_50series_p0,
                opt.h3_nvfp4,
                sr_name,
                opt.ws_cuda_pool_gib,
                (
                    f"recavsr720_{resolve_recavsr720_mode(gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)}"
                    if target_profile == "recavsr720"
                    else (
                        "50series_le16g_nvfp4"
                        if opt.h3_nvfp4
                        else ("50series_p0" if opt.h3_50series_p0 else ("custom" if opt.any_enabled() else "off"))
                    )
                ),
            )
            try:
                self.elite = Packed44(checkpoint, opt=opt)
                self.decoder = TAEH3Decoder(WGT_DIR / "taeh3.safetensors", microbatch=opt.h3_50series_p0)
                gc.collect()
                torch.cuda.empty_cache()
                self._sync_upscaler_locked(sr_mode)
                self.video_cond = VideoConditioner(H3_MODEL_DIR / "vae", video_dev, default_cache())
                self.audio_cond = AudioConditioner(H3_MODEL_DIR / "audio_vae", audio_dev, default_cache())
                self.opt = opt
                self.loaded_profile = target_profile
            except torch.cuda.OutOfMemoryError as exc:
                self._unload_locked()
                raise RuntimeError(
                    f"CUDA out of memory while loading RealtimeRuntime for profile={target_profile}. "
                    "Close background GPU apps to free VRAM or use profile='sr528' (540p)."
                ) from exc
            except Exception:
                self._unload_locked()
                raise
            gc.collect()
            torch.cuda.empty_cache()
            return self

    def _unload_locked(self) -> None:
        if self.audio_cond is not None:
            self.audio_cond.release()
        self.elite = None
        self.decoder = None
        self.upscaler = None
        self.upscaler_mode = None
        self.video_cond = None
        self.audio_cond = None
        self.opt = None
        self.loaded_profile = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        with self._lock:
            if self.elite is not None:
                log.info("Unloading RealtimeRuntime to free GPU VRAM")
                self._unload_locked()


# --------------------------------------------------------------------------- #
# Session state + GPU producer                                                #
# --------------------------------------------------------------------------- #


class _PromptScheduler:
    """Latest-wins, single-in-flight, completely non-blocking CPU prompt scheduler."""

    def __init__(
        self,
        initial_prompt: str,
        *,
        max_cache: int = 16,
        on_ready: Callable[[dict[str, Any]], None] | None = None,
    ):
        self._lock = threading.Lock()
        self._current_prompt = initial_prompt
        self._max_cache = max(1, int(max_cache))
        self._cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self._encode_fn: Callable[[str, threading.Event], Future] | None = None
        self._on_ready = on_ready
        self._in_flight: dict[str, Any] | None = None
        self._queued: dict[str, Any] | None = None
        self._ready: dict[str, Any] | None = None
        self._closed = False
        self._last_chunk_start = 0

    def _remember_locked(self, prompt: str, embeds: Any, tags: Any) -> None:
        self._cache[prompt] = (embeds, tags)
        self._cache.move_to_end(prompt)
        while len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)

    def _start_locked(self, req: dict[str, Any]) -> tuple[dict[str, Any] | None, Future | None]:
        if self._closed or self._encode_fn is None:
            self._queued = req
            return None, None
        cached = self._cache.get(req["prompt"])
        if cached is not None:
            self._cache.move_to_end(req["prompt"])
            embeds, tags = cached
            self._ready = {**req, "embeds": embeds, "tags": tags, "error": None, "cached": True}
            return self._ready, None
        cancel = threading.Event()
        task = {**req, "cancel": cancel, "future": None}
        fut = self._encode_fn(req["prompt"], cancel)
        task["future"] = fut
        self._in_flight = task
        return task, fut

    def activate(
        self,
        initial_prompt: str,
        embeds: Any,
        tags: Any,
        encode_fn: Callable[[str, threading.Event], Future],
    ) -> None:
        """Seed initial prompt into session cache and start any queued update."""
        next_task = None
        next_fut = None
        notify_ready = None
        with self._lock:
            self._current_prompt = initial_prompt
            self._remember_locked(initial_prompt, embeds, tags)
            self._encode_fn = encode_fn
            if not self._closed and self._in_flight is None and self._queued is not None:
                req = self._queued
                self._queued = None
                if req["prompt"] == self._current_prompt:
                    self._ready = {**req, "embeds": None, "tags": None, "error": None, "noop": True}
                else:
                    res, next_fut = self._start_locked(req)
                    if next_fut is not None:
                        next_task = res
                    elif res is not None and res.get("live"):
                        notify_ready = res
        if next_fut is not None and next_task is not None:
            next_fut.add_done_callback(lambda f, t=next_task: self._on_done(t, f))
        if notify_ready is not None and self._on_ready is not None:
            self._on_ready(notify_ready)

    def set_current_prompt(self, prompt: str) -> None:
        with self._lock:
            self._current_prompt = prompt

    def close(self) -> None:
        to_cancel: Future | None = None
        with self._lock:
            self._closed = True
            if self._in_flight is not None:
                self._in_flight["cancel"].set()
                to_cancel = self._in_flight.get("future")
            self._queued = None
            self._ready = None
        if to_cancel is not None:
            to_cancel.cancel()

    def submit(
        self,
        event_id: str,
        prompt: str,
        *,
        from_sample: int | None = None,
        live: bool = True,
        expires_at_sample: int | None = None,
    ) -> dict[str, Any] | None:
        """Queue a prompt update (latest-wins). Returns an immediate-noop descriptor if unchanged."""
        req = {
            "event_id": event_id,
            "prompt": prompt,
            "from_sample": from_sample,
            "live": bool(live),
            "expires_at_sample": expires_at_sample,
            "submitted_at": time.monotonic(),
        }
        next_task = None
        next_fut = None
        notify_ready = None
        immediate_noop = None
        to_cancel: Future | None = None
        with self._lock:
            if self._closed:
                return None
            if expires_at_sample is not None and expires_at_sample <= self._last_chunk_start:
                return None
            # Same as currently active GPU prompt: cancel any obsolete in-flight/queued work and confirm immediately.
            if prompt == self._current_prompt:
                if self._in_flight is not None:
                    self._in_flight["cancel"].set()
                    to_cancel = self._in_flight.get("future")
                self._queued = None
                self._ready = None
                immediate_noop = req
            else:
                # Clear any unapplied older ready result (latest-wins).
                self._ready = None
                if (
                    self._in_flight is not None
                    and self._in_flight["prompt"] == prompt
                    and not self._in_flight["cancel"].is_set()
                ):
                    # Already encoding this exact prompt: refresh metadata and drop stale queued item.
                    self._in_flight["event_id"] = event_id
                    self._in_flight["from_sample"] = from_sample
                    self._in_flight["live"] = bool(live)
                    self._in_flight["expires_at_sample"] = expires_at_sample
                    self._queued = None
                elif prompt in self._cache:
                    # Cache hit (0 ms): cancel obsolete in-flight job and mark ready immediately.
                    if self._in_flight is not None:
                        self._in_flight["cancel"].set()
                        to_cancel = self._in_flight.get("future")
                    self._queued = None
                    self._cache.move_to_end(prompt)
                    embeds, tags = self._cache[prompt]
                    self._ready = {**req, "embeds": embeds, "tags": tags, "error": None, "cached": True}
                    if req["live"]:
                        notify_ready = self._ready
                elif self._in_flight is not None:
                    # Cancel obsolete in-flight task and keep only this latest request queued.
                    self._in_flight["cancel"].set()
                    to_cancel = self._in_flight.get("future")
                    self._queued = req
                else:
                    res, next_fut = self._start_locked(req)
                    if next_fut is not None:
                        next_task = res
                    elif res is not None and res.get("live"):
                        notify_ready = res
        # Never call fut.cancel() or add_done_callback() while holding self._lock:
        # both can invoke _on_done synchronously on the current thread!
        if to_cancel is not None:
            to_cancel.cancel()
        if next_fut is not None and next_task is not None:
            next_fut.add_done_callback(lambda f, t=next_task: self._on_done(t, f))
        if notify_ready is not None and self._on_ready is not None:
            self._on_ready(notify_ready)
        return immediate_noop

    def _on_done(self, task: dict[str, Any], fut: Future) -> None:
        error: Exception | None = None
        embeds = tags = None
        if not fut.cancelled():
            try:
                embeds, tags = fut.result()
            except InterruptedError:
                error = None
            except Exception as exc:
                error = exc
        next_task = None
        next_fut = None
        notify_ready = None
        with self._lock:
            if error is None and embeds is not None and tags is not None:
                self._remember_locked(task["prompt"], embeds, tags)
            was_current = self._in_flight is task
            if was_current:
                self._in_flight = None
            if self._closed:
                return
            if was_current and self._queued is not None:
                req = self._queued
                self._queued = None
                if req["expires_at_sample"] is not None and req["expires_at_sample"] <= self._last_chunk_start:
                    return
                if req["prompt"] == self._current_prompt:
                    self._ready = {**req, "embeds": None, "tags": None, "error": None, "noop": True}
                else:
                    res, next_fut = self._start_locked(req)
                    if next_fut is not None:
                        next_task = res
                    elif res is not None and res.get("live"):
                        notify_ready = res
            elif was_current and not task["cancel"].is_set() and not fut.cancelled():
                exp = task.get("expires_at_sample")
                if exp is not None and exp <= self._last_chunk_start:
                    return
                if error is not None:
                    self._ready = {**task, "embeds": None, "tags": None, "error": error}
                elif embeds is not None and tags is not None:
                    self._ready = {**task, "embeds": embeds, "tags": tags, "error": None}
                    if task.get("live"):
                        notify_ready = self._ready
        if next_fut is not None and next_task is not None:
            next_fut.add_done_callback(lambda f, t=next_task: self._on_done(t, f))
        if notify_ready is not None and self._on_ready is not None:
            self._on_ready(notify_ready)

    def poll_ready(self, chunk_start_sample: int, chunk_end_sample: int) -> dict[str, Any] | None:
        """Non-blocking GPU poll: return a finished due prompt update, or None immediately."""
        with self._lock:
            self._last_chunk_start = max(self._last_chunk_start, int(chunk_start_sample))
            item = self._ready
            if item is None:
                return None
            exp = item.get("expires_at_sample")
            if exp is not None and exp <= chunk_start_sample:
                self._ready = None
                return None
            from_sample = item.get("from_sample")
            if from_sample is not None and from_sample >= chunk_end_sample:
                return None
            self._ready = None
            return item


class _RealtimeSession:
    def __init__(
        self,
        session_id: str,
        *,
        image_bytes: bytes,
        prompt: str,
        pcm_format: PCMFormat,
        profile: str,
        window_s: float,
        supports_splice: bool,
        splice_interp_frames: int,
        loop: asyncio.AbstractEventLoop,
        emit_event: Callable[[dict[str, Any]], None],
        emit_media: Callable[[dict[str, Any], bytes, float | None, int], None],
    ):
        self.session_id = session_id
        self.image_bytes = image_bytes
        self.initial_prompt = prompt
        self.pcm_format = pcm_format
        self.profile = profile
        self.supports_splice = bool(supports_splice)
        self.splice_interp_frames = max(0, min(15, int(splice_interp_frames)))
        self.loop = loop
        self.emit_event = emit_event
        self.emit_media = emit_media

        self.stop_event = threading.Event()
        self.pcm_wake = threading.Event()
        self.flow = RealtimeFlowControl(
            session_id,
            initial_window_s=window_s,
            max_window_s=DEFAULT_WINDOW_S,
            prefetch_s=DEFAULT_PREFETCH_S,
            notify_change=self.pcm_wake.set,
        )
        lookahead_env = os.getenv("JOI_AUDIO_LOOKAHEAD_TOKENS")
        self.lookahead_tokens = int(lookahead_env) if lookahead_env is not None else DEFAULT_LOOKAHEAD_TOKENS
        self.pcm = RollingPCM(
            pcm_format,
            lookahead_tokens=self.lookahead_tokens,
            lookahead_chunks=0,
            context_steps=13,
            chunk_size=5,
            buffer_seconds=max(3.5, window_s + 1.5),
            supports_rewind=self.supports_splice,
            rewind_chunk_offset=0,
            supports_splice=self.supports_splice,
            splice_interp_frames=self.splice_interp_frames,
            splice_lead_s=1.05,
        )
        if self.supports_splice:
            self.pcm.set_playback_cursor(self.flow.estimated_consumed_s)

        def _on_live_prompt_ready(_item: dict[str, Any]) -> None:
            if self.supports_splice:
                self.pcm.request_prompt_splice()
            self.pcm_wake.set()

        self.prompts = _PromptScheduler(prompt, on_ready=_on_live_prompt_ready)
        self.ref_frames = None
        self.done_reason = "complete"
        self.error: Exception | None = None

    def request_stop(self, reason: str = "stop") -> None:
        self.done_reason = reason
        self.stop_event.set()
        self.prompts.close()
        self.pcm_wake.set()
        self.flow.close()


@contextmanager
def _dit_text_modules_on_device(dit, device, offload_after: bool, *, include_adaln: bool = False):
    """Temporarily stage H3 non-streaming prefix modules to ``device`` for prefix encoding."""
    mods = [
        m
        for m in (getattr(dit, "context_embedder", None), getattr(dit, "token_refiner", None))
        if isinstance(m, torch.nn.Module)
    ]
    if include_adaln:
        for blk in getattr(dit, "transformer_blocks", ()):
            ap = getattr(blk, "adaln_proj", None)
            if isinstance(ap, torch.nn.Module):
                mods.append(ap)
    if mods and device is not None:
        for m in mods:
            m.to(device)
    try:
        yield
    finally:
        if offload_after and mods:
            for m in mods:
                m.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class _AsyncMuxWorker:
    """Overlap pinned D2H copy and CPU fMP4 muxing with the next GPU H3 chunk."""

    def __init__(self, muxer: RealtimeMuxer, sess: _RealtimeSession):
        self.muxer = muxer
        self.sess = sess
        self._use_cuda = torch.cuda.is_available()
        self._d2h_stream = torch.cuda.Stream() if self._use_cuda else None
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._pin_lock = threading.Lock()
        self._pin_pool: deque[torch.Tensor] = deque()
        self._abort = threading.Event()
        self.error: Exception | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name=f"joi-mux-{sess.session_id[:10]}", daemon=True
        )
        self._thread.start()

    def _get_pinned(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        with self._pin_lock:
            for idx, buf in enumerate(self._pin_pool):
                if tuple(buf.shape) == shape and buf.dtype == dtype:
                    del self._pin_pool[idx]
                    return buf
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=self._use_cuda)
        except Exception:
            return torch.empty(shape, dtype=dtype)

    def _recycle_pinned(self, buf: torch.Tensor) -> None:
        with self._pin_lock:
            if len(self._pin_pool) < 3:
                self._pin_pool.append(buf)

    def submit(
        self,
        rgb_tensor_or_np: torch.Tensor | np.ndarray | None,
        pcm: torch.Tensor | None,
        chunk_idx: int,
        rewind_seq: int,
        processed_sample: int,
    ) -> None:
        if self.error is not None:
            raise self.error
        pcm_copy = pcm.detach().cpu() if (pcm is not None and pcm.shape[-1]) else None
        if rgb_tensor_or_np is None:
            if pcm_copy is not None:
                self._q.put((None, None, pcm_copy, chunk_idx, rewind_seq, processed_sample, False))
            return
        if isinstance(rgb_tensor_or_np, torch.Tensor) and rgb_tensor_or_np.is_cuda and self._d2h_stream is not None:
            ready_ev = torch.cuda.Event()
            ready_ev.record(torch.cuda.current_stream(rgb_tensor_or_np.device))
            cpu_buf = self._get_pinned(tuple(rgb_tensor_or_np.shape), rgb_tensor_or_np.dtype)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(ready_ev)
                cpu_buf.copy_(rgb_tensor_or_np, non_blocking=True)
                rgb_tensor_or_np.record_stream(self._d2h_stream)
                done_ev = torch.cuda.Event()
                done_ev.record(self._d2h_stream)
            self._q.put((cpu_buf, done_ev, pcm_copy, chunk_idx, rewind_seq, processed_sample, True))
        else:
            arr = (
                rgb_tensor_or_np.detach().cpu().numpy()
                if isinstance(rgb_tensor_or_np, torch.Tensor)
                else rgb_tensor_or_np
            )
            self._q.put((arr, None, pcm_copy, chunk_idx, rewind_seq, processed_sample, False))

    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    return
                if self._abort.is_set():
                    continue
                buf, done_ev, pcm, chunk_idx, rewind_seq, processed_sample, is_pinned = item
                if done_ev is not None:
                    done_ev.synchronize()
                if pcm is not None and pcm.shape[-1]:
                    self.muxer.feed_pcm(pcm)
                if buf is not None:
                    rgb_np = buf.numpy() if is_pinned else buf
                    frags = self.muxer.encode_batch(rgb_np)
                    if is_pinned:
                        self._recycle_pinned(buf)
                    self.sess.pcm.accept_batch(rewind_seq, chunk_idx, self.muxer.frames)
                    for frag in frags:
                        self.sess.emit_media(
                            {
                                "type": "video.fragment",
                                "session_id": self.sess.session_id,
                                "track": "vsr",
                                "splice_id": frag.splice_id,
                                "video_span": {
                                    "offset": frag.start_frame,
                                    "duration": frag.num_frames,
                                    "time_base": [1, FPS],
                                },
                                "audio_span": {
                                    "offset": frag.start_sample,
                                    "duration": frag.num_samples,
                                    "time_base": [1, frag.sample_rate],
                                },
                            },
                            frag.data,
                            frag.end_s,
                            frag.splice_id,
                        )
                    self.sess.emit_event(
                        {
                            "type": "video.chunk_metadata",
                            "session_id": self.sess.session_id,
                            "chunk_index": chunk_idx,
                            "input_committed_until_sample": processed_sample,
                        }
                    )
        except Exception as exc:
            self.error = exc

    def close(self, *, drain: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if not drain:
            self._abort.set()
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        self._q.put(None)
        self._thread.join(timeout=15.0)
        if drain and self.error is not None:
            raise self.error


def _encode_prefix_kv(
    dit,
    prefix_pack,
    prompt_embeds,
    anchors,
    visual_aug,
    audio_aug,
    *,
    video_channels: int | None = None,
    pin_memory: bool = True,
    prefix_cache=None,
    prefix_identity: str | None = None,
):
    from prefix import FP8KVCache, _call_quant_model_fn

    if video_channels is None:
        if "visual_anchor" in anchors:
            video_channels = int(anchors["visual_anchor"].shape[-1]) // 4
        else:
            video_channels = int(getattr(getattr(dit, "proj_in", None), "in_features", 96)) // 4
    if "visual_anchor" in anchors:
        dev = anchors["visual_anchor"].device
    elif hasattr(dit, "proj_in") and hasattr(dit.proj_in, "weight"):
        dev = dit.proj_in.weight.device
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = bool(pin_memory and dev.type == "cuda")

    cache_key = None
    if prefix_cache is not None and prefix_identity is not None:
        from avatar.conditioning_cache import key_for, tensor_digest

        cache_key = key_for(
            "ws-h3-prefix-kv",
            prefix_identity,
            tensor_digest(prompt_embeds),
            {name: tensor_digest(value) for name, value in sorted(prefix_pack.items()) if torch.is_tensor(value)},
        )
        hit = prefix_cache.read(cache_key)
        if hit is not None:
            saved, source = hit
            try:
                layers = []
                attn = dit.transformer_blocks[0].attn
                shape = (2, 1, len(prefix_pack["token_tags"]), attn.heads, attn.head_dim)
                for i in range(len(dit.transformer_blocks)):
                    host = saved[f"kv{i}"]
                    scale = saved[f"scale{i}"]
                    if (
                        host.dtype != torch.uint8
                        or host.shape != shape
                        or scale.dtype != torch.float32
                        or scale.shape != (2, 1, 1, 1, 1)
                    ):
                        raise ValueError("Incompatible H3 WS prefix cache")
                    kv_host = host.view(torch.float8_e4m3fn)
                    if pin:
                        kv_host = kv_host.pin_memory()
                    layers.append((kv_host, scale.to(dev)))
                log.info("WS H3 Prefix KV cache hit (%s) tokens=%d", source, shape[2])
                return layers
            except (KeyError, ValueError, RuntimeError):
                pass

    empty_v = torch.empty((1, int(video_channels), 0, 2, 2), device=dev)
    empty_a = torch.empty((2, 32, 0), device=dev)
    clean = torch.tensor(0.0)
    cache = FP8KVCache(None, use_fp8=True)
    _call_quant_model_fn(
        dit,
        empty_v,
        empty_a,
        to_device(prefix_pack, dev),
        prompt_embeds,
        clean,
        clean,
        **anchors,
        visual_aug=visual_aug,
        audio_aug=audio_aug,
        kv_cache=cache,
        update_cache=True,
    )
    layers = []
    for layer in cache.layers.values():
        k, v, ks, vs = layer.entries.pop()
        host = torch.empty((2, 1, len(k), *k.shape[1:]), dtype=k.dtype, pin_memory=pin)
        host[0, 0, : len(k)].copy_(k)
        host[1, 0, : len(v)].copy_(v)
        scale = torch.tensor([ks, vs], device=dev).view(2, 1, 1, 1, 1)
        layers.append((host, scale))
    if prefix_cache is not None and cache_key is not None:
        values = {}
        for i, (host, scale) in enumerate(layers):
            values[f"kv{i}"] = host.view(torch.uint8)
            values[f"scale{i}"] = scale.cpu()
        writer = getattr(prefix_cache, "write_async", prefix_cache.write)
        writer(cache_key, values)
    return layers


@torch.inference_mode()
def run_gpu_realtime_session(sess: _RealtimeSession, service, runtime: RealtimeRuntime) -> None:
    """Single-GPU streaming producer: RollingPCM -> AudioVAE -> H3 LiveBlocks -> TAEH3 -> DIS -> fMP4."""
    from PIL import Image
    from run_realtime_loop import LiveBlocks, format_video, validated_skip_s0

    dis_timeout_s = float(os.getenv("JOI_DIS_TIMEOUT_S", str(DEFAULT_DIS_TIMEOUT_S)))
    splice_margin_s = float(os.getenv("JOI_SPLICE_COMMIT_MARGIN_S", str(DEFAULT_SPLICE_COMMIT_MARGIN_S)))
    ring_chunks = int(os.getenv("JOI_SPLICE_RING_CHUNKS", str(DEFAULT_SPLICE_RING_CHUNKS)))

    # 1. Decode and condition the uploaded portrait image
    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        gpu_name = None
    cfg = schedule(sess.profile, live=True, gpu_name=gpu_name)
    square_only = is_square_only_mode(sess.profile, gpu_name=gpu_name)
    try:
        with Image.open(io.BytesIO(sess.image_bytes)) as raw_img:
            if (
                raw_img.width <= 0
                or raw_img.height <= 0
                or raw_img.width * raw_img.height > 32_000_000
                or max(raw_img.size) > 3 * min(raw_img.size)
            ):
                raise ValueError("Image exceeds 32 MP or 3:1 aspect ratio limit")
            rgb_img = orient_image(raw_img)
    except (DataError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(f"Invalid portrait image: {exc}") from exc

    if square_only:
        choice = square_center_crop_resolution(rgb_img.height, rgb_img.width, cfg["size"])
    else:
        choice = reference_resolution(rgb_img.height, rgb_img.width, 768)
    frames = apply_resolution([rgb_img], choice, resample=Image.Resampling.LANCZOS)
    sess.ref_frames = frames
    ref_h, ref_w = frames[0].height, frames[0].width

    # Start encoding initial prompt on CPU in parallel with loading GPU runtime!
    def _encode_prompt_sync(prompt_text: str):
        encoder = service._get_prompt_encoder()
        return encoder.encode(prompt_text, frames, cancel=sess.stop_event)

    prompt_fut = service._prompt_worker().submit(_encode_prompt_sync, sess.initial_prompt)

    try:
        runtime.ensure_loaded(sess.profile)
    except Exception:
        prompt_fut.cancel()
        raise
    opt = getattr(runtime, "opt", None) or load_h3_runtime_opt(profile=sess.profile)
    elite = runtime.elite
    dit = elite.dit
    ar = elite.config["autoregressive"]
    train = elite.config["training"]
    visual_aug, audio_aug = train["imgvid_cond_noise_aug"], train["audio_cond_noise_aug"]

    # Encode image reference latent
    v_latent = runtime.video_cond.encode(frames_to_tensor(frames), {"tile_size": 256, "tile_overlap": 64})
    video_channels = int(v_latent.shape[1])
    ref_block = {
        "kind": "image",
        "ref_audio_t": 0,
        "latent_t": v_latent.shape[2],
        "latent_h": v_latent.shape[3],
        "latent_w": v_latent.shape[4],
    }
    visual_anchor = patchify_video(v_latent)
    expected_patch_dim = getattr(getattr(dit, "proj_in", None), "in_features", None)
    if expected_patch_dim is not None and visual_anchor.shape[-1] != expected_patch_dim:
        raise RuntimeError(
            f"Visual anchor patch width {visual_anchor.shape[-1]} != DiT proj_in {expected_patch_dim} "
            f"(v_latent.shape={tuple(v_latent.shape)})"
        )

    # Target H3 latent dimensions (short side pinned to cfg["size"], square-enforced on RTX 4090 recavsr720)
    lh, lw = target_latent_hw(cfg["size"], ref_h, ref_w, force_square=square_only)
    aspect = "square" if lh == lw else "portrait" if lh > lw else "landscape"
    (out_h, out_w), _ = output_dimensions(sess.profile, aspect, (lh * 16, lw * 16))

    # Wait for initial prompt embedding from CPU Qwen worker
    init_embeds, init_tags = prompt_fut.result()
    if sess.stop_event.is_set():
        return
    # On high-RAM hosts with auto/forced resident Qwen, warm the 50-layer fused CPU cache in
    # the background if the initial prompt returned from disk cache, so live prompt updates stay sub-second.
    if (
        callable(getattr(service, "_qwen_cpu_plan", None))
        and callable(getattr(service, "_preload_prompt", None))
        and service._qwen_cpu_plan().get("resident")
        and not getattr(getattr(service, "prompt_encoder", None), "loaded", False)
    ):
        service._prompt_worker().submit(service._preload_prompt)

    def _submit_prompt_encode(prompt_text: str, cancel_event: threading.Event) -> Future:
        def _work():
            if sess.stop_event.is_set() or cancel_event.is_set():
                raise InterruptedError("Prompt update cancelled")
            encoder = service._get_prompt_encoder()

            class _CombinedCancel:
                @staticmethod
                def is_set() -> bool:
                    return sess.stop_event.is_set() or cancel_event.is_set()

            return encoder.encode(prompt_text, frames, cancel=_CombinedCancel())

        return service._prompt_worker().submit(_work)

    sess.prompts.activate(sess.initial_prompt, init_embeds, init_tags, _submit_prompt_encode)

    # Open muxer to know exact codec mime_type and send video.start + input.ready + video.init!
    preferred_codec = resolve_video_codec(sess.profile, gpu_name=gpu_name)
    muxer = RealtimeMuxer(
        out_w,
        out_h,
        audio_rate=sess.pcm_format.sample_rate,
        audio_channels=sess.pcm_format.channels,
        codec=preferred_codec,
    )
    start_cfg = {
        "width": out_w,
        "height": out_h,
        "fps": FPS,
        "mime_type": muxer.mime_type,
        "profile": sess.profile,
        "square_only": square_only,
        "render_width": out_w,
        "render_height": out_h,
        "skip_s0": list(cfg["skip_s0"]),
        "elite_reuse": cfg["reuse"],
        "clean_interval": cfg["clean"],
        "attention_backend": get_backend(),
        "varlen_backend": varlen_backend_name(),
        "kv_varlen": use_kv_varlen(),
        "quantization": getattr(elite, "quantization", "W4A8 ConvRot"),
        "flow_control": {
            "version": 1,
            "initial_window_s": sess.flow.initial_window_s,
            "max_window_s": sess.flow.max_window_s,
            "prefetch_s": sess.flow.prefetch_s,
        },
    }
    sr_mode = cfg.get("sr")
    upscaler = runtime.upscaler if sr_mode in ("quicksr_1.5x", "recavsr_720p") else None
    if upscaler is not None and getattr(upscaler, "is_streaming", False):
        upscaler.prepare((out_h, out_w))
    if opt.any_enabled():
        start_cfg["h3_runtime_opt"] = opt.to_dict()
    if upscaler is not None:
        if sr_mode == "recavsr_720p":
            start_cfg["sr"] = "ReCaVSR-5B EMA-150 (INT8-ConvRot + Wavelet-EMA)"
            start_cfg["sr_scale"] = 2.0
            start_cfg["recavsr"] = upscaler.info()
        else:
            start_cfg["sr"] = "QuickSRNet_Small_1.5x"
            start_cfg["sr_scale"] = 1.5
    sess.emit_event({"type": "video.start", "session_id": sess.session_id, "config": start_cfg})
    credit = sess.pcm.request_window()
    sess.emit_event({"type": "input.ready", "session_id": sess.session_id, **credit})
    sess.emit_media(
        {
            "type": "video.init",
            "session_id": sess.session_id,
            "track": "vsr",
            "mime_type": muxer.mime_type,
            "splice_id": 0,
        },
        muxer.init_segment,
        None,
        0,
    )

    # Prepare H3 anchors, timeline, LiveBlocks, TAEH3, AudioStream
    rng = torch.Generator().manual_seed(42)
    anchor_sample = {
        "visual_anchor": visual_anchor,
        "video_latent_shape": [1, video_channels, ar["chunk_size"], lh, lw],
        "audio_latent_shape": [2, 32, _audio_end(ar["chunk_size"])],
    }
    anchors = to_device(prepare_anchors(anchor_sample, visual_aug, audio_aug, generator=rng), "cuda")
    timeline = StreamingTimeline(
        dit,
        len(init_tags),
        lh,
        lw,
        [ref_block],
        video_channels=video_channels,
        chunk_size=ar["chunk_size"],
        prefix_anchor_chunks=ar["prefix_anchor_chunks"],
        history=cfg["history"],
        sink=cfg["sink"],
        device="cuda",
    )
    init_prefix_pack = timeline.build_prefix_pack(init_tags, 0)
    pin_prefix = not opt.h3_unpin_prefix_kv
    ws_prefix_cache = default_cache() if os.getenv("JOI_H3_PREFIX_CACHE", "1") == "1" else None
    ws_prefix_identity = None
    if ws_prefix_cache is not None:
        from avatar.conditioning_cache import asset_version, key_for, tensor_digest

        ws_prefix_code = asset_version(
            Path(__file__),
            Path(__file__).with_name("prefix.py"),
            Path(__file__).parent / "elite44l" / "packed.py",
            Path(__file__).parents[1] / "avatar" / "h3",
        )
        ws_prefix_identity = key_for(
            "ws-h3-prefix-ctx",
            SHA44,
            ws_prefix_code,
            torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
            visual_aug,
            audio_aug,
            video_channels,
            {name: tensor_digest(v) for name, v in sorted(anchors.items()) if torch.is_tensor(v)},
        )
    if opt.h3_50series_p0:
        for blk in dit.transformer_blocks:
            blk.adaln_proj.to("cuda")
    with _dit_text_modules_on_device(dit, "cuda", opt.offload_nonstream):
        init_prefix_layers = _encode_prefix_kv(
            dit,
            init_prefix_pack,
            init_embeds,
            anchors,
            visual_aug,
            audio_aug,
            video_channels=video_channels,
            pin_memory=pin_prefix,
            prefix_cache=ws_prefix_cache,
            prefix_identity=ws_prefix_identity,
        )

    scheduler = FlowMatchScheduler(elite.steps, elite.video_shift, final_step_size_scale=elite.final_step_size_scale)
    indices = list(range(len(scheduler.timesteps)))
    skip_first = validated_skip_s0(cfg["skip_s0"], elite) if cfg["skip_s0"] else []
    clean_mode = "c1" if cfg["clean"] > 1 else "c0"
    if opt.ws_tight_kv_cap:
        committed_chunk_rows = _audio_end(ar["chunk_size"]) * 2 + ar["chunk_size"] * timeline.frame_rows
        max_chunk_rows = committed_chunk_rows + sess.lookahead_tokens * 2 + 8
        prompt_headroom = int(opt.ws_prompt_headroom)
        capacity = (
            len(init_prefix_pack["token_tags"])
            + prompt_headroom
            + cfg["history"] * committed_chunk_rows
            + max_chunk_rows
        )
    else:
        prompt_headroom = 512
        max_chunk_rows = _audio_end(ar["chunk_size"]) * 2 + ar["chunk_size"] * timeline.frame_rows + sess.lookahead_tokens * 2 + 64
        capacity = len(init_prefix_pack["token_tags"]) + 512 + cfg["history"] * max_chunk_rows + max_chunk_rows
    live_blocks = LiveBlocks(
        dit,
        capacity,
        cfg["history"],
        cfg["sink"],
        scheduler,
        indices,
        True,
        True,
        clean_mode,
        skip_first,
        use_clean=True,
        reuse_denoise_kv=cfg["clean"] > 1,
        max_graph_lengths=2 if opt.h3_steady_graph_only else None,
        share_graph_inputs=opt.h3_50series_p0,
    )
    if opt.h3_50series_p0:
        for blk in dit.transformer_blocks:
            blk.adaln_proj.to("cpu")
        torch.cuda.empty_cache()
    live_blocks.set_prefix(init_prefix_layers, reset=True)

    decoder = runtime.decoder
    decoder.reset()
    audio_stream = runtime.audio_cond.stream(history=opt.ws_audio_kv_history, sinks=0)

    async_mux = _AsyncMuxWorker(muxer, sess) if (opt.ws_async_mux and not sess.supports_splice) else None
    scheduled_frames = 0

    # Checkpoint ring & splice state
    checkpoints: dict[int, dict[str, Any]] = {}
    frame_ring: dict[int, np.ndarray] = {}
    staged_pcm: list[tuple[int, torch.Tensor]] = []
    active_splice = None
    splice_skip_vsr = 0
    splice_buf_vsr: list[np.ndarray] = []
    splice_id = 0
    emitted_h3 = 0
    emitted_vsr = 0
    current_prompt_text = sess.initial_prompt
    current_prefix_layers = init_prefix_layers
    chunk_rng = torch.Generator(device="cuda").manual_seed(42)

    def _save_ckpt(idx: int) -> None:
        if not sess.supports_splice:
            return
        checkpoints[idx] = {
            "blocks": live_blocks.snapshot(),
            "decoder": decoder.snapshot(),
            "audio": audio_stream.snapshot(),
            "emitted_h3": emitted_h3,
            "emitted_vsr": emitted_vsr,
            "prompt": current_prompt_text,
            "prefix_layers": current_prefix_layers,
            "rng": chunk_rng.get_state().clone(),
        }
        floor = max(0, idx - ring_chunks)
        for k in [k for k in checkpoints if k < floor]:
            del checkpoints[k]

    def _restore_ckpt(rb: int) -> bool:
        nonlocal emitted_h3, emitted_vsr, current_prompt_text, current_prefix_layers
        key = rb - 1
        snap = checkpoints.get(key)
        if snap is None:
            return False
        live_blocks.restore(snap["blocks"])
        decoder.restore(snap["decoder"])
        audio_stream.restore(snap["audio"])
        if upscaler is not None and getattr(upscaler, "is_streaming", False):
            upscaler.reset()
        emitted_h3 = snap["emitted_h3"]
        emitted_vsr = snap["emitted_vsr"]
        current_prompt_text = snap["prompt"]
        current_prefix_layers = snap["prefix_layers"]
        sess.prompts.set_current_prompt(current_prompt_text)
        chunk_rng.set_state(snap["rng"].clone())
        for k in [k for k in checkpoints if k >= rb]:
            del checkpoints[k]
        log.info("WS session=%s rolled back to chunk=%d h3=%d vsr=%d", sess.session_id, rb, emitted_h3, emitted_vsr)
        return True

    def _drain_staged_pcm(need_samples: int) -> None:
        rem = need_samples
        while rem > 0 and staged_pcm:
            idx, part = staged_pcm[0]
            if part.shape[-1] <= rem:
                muxer.feed_pcm(part)
                rem -= part.shape[-1]
                staged_pcm.pop(0)
            else:
                muxer.feed_pcm(part[:, :rem])
                staged_pcm[0] = (idx, part[:, rem:])
                rem = 0

    def _apply_pending_prompts(chunk_idx: int, chunk_start_sample: int, chunk_end_sample: int) -> None:
        nonlocal current_prompt_text, current_prefix_layers
        # Strictly non-blocking: if CPU Qwen encoding is still running, keep generating with
        # the current prompt and switch seamlessly on the first chunk after encoding finishes.
        chosen = sess.prompts.poll_ready(chunk_start_sample, chunk_end_sample)
        if chosen is None:
            return
        if chosen.get("error") is not None:
            exc = chosen["error"]
            sess.emit_event(
                {
                    "type": "prompt.rejected",
                    "session_id": sess.session_id,
                    "event_id": chosen["event_id"],
                    "code": "prompt_failed",
                    "message": f"{type(exc).__name__}: {exc}",
                    "prompt": chosen["prompt"],
                }
            )
            return
        if chosen.get("noop") or chosen["prompt"] == current_prompt_text:
            sess.emit_event(
                {
                    "type": "prompt.applied",
                    "session_id": sess.session_id,
                    "event_id": chosen["event_id"],
                    "chunk_index": chunk_idx,
                    "from_sample": chosen.get("from_sample", chunk_start_sample),
                    "effective_at_s": round(muxer.frames / FPS, 4),
                    "prompt": chosen["prompt"],
                }
            )
            return
        try:
            embeds, tags = chosen["embeds"], chosen["tags"]
            if len(tags) > len(init_tags) + prompt_headroom:
                raise ValueError("New prompt exceeds reserved KV capacity")
            ppack = timeline.build_prefix_pack(tags, chunk_idx)
            with _dit_text_modules_on_device(dit, "cuda", opt.offload_nonstream, include_adaln=opt.h3_50series_p0):
                new_layers = _encode_prefix_kv(
                    dit,
                    ppack,
                    embeds,
                    anchors,
                    visual_aug,
                    audio_aug,
                    video_channels=video_channels,
                    pin_memory=pin_prefix,
                    prefix_cache=ws_prefix_cache,
                    prefix_identity=ws_prefix_identity,
                )
            live_blocks.set_prefix(new_layers, reset=False)
            current_prompt_text = chosen["prompt"]
            current_prefix_layers = new_layers
            sess.prompts.set_current_prompt(current_prompt_text)
            cur_frames = scheduled_frames if async_mux is not None else muxer.frames
            sess.emit_event(
                {
                    "type": "prompt.applied",
                    "session_id": sess.session_id,
                    "event_id": chosen["event_id"],
                    "chunk_index": chunk_idx,
                    "from_sample": chosen.get("from_sample", chunk_start_sample),
                    "effective_at_s": round(cur_frames / FPS, 4),
                    "prompt": chosen["prompt"],
                }
            )
        except Exception as exc:
            sess.emit_event(
                {
                    "type": "prompt.rejected",
                    "session_id": sess.session_id,
                    "event_id": chosen["event_id"],
                    "code": "prompt_failed",
                    "message": f"{type(exc).__name__}: {exc}",
                    "prompt": chosen["prompt"],
                }
            )

    def _has_pending_rollback() -> bool:
        return sess.pcm._pending_rollback_chunk is not None

    try:
        while not sess.stop_event.is_set():
            if sess.supports_splice:
                rb = sess.pcm.consume_rollback()
                if rb is not None and _restore_ckpt(rb):
                    spec = sess.pcm.consume_splice(sess.pcm.rewind_seq)
                    if spec is not None:
                        active_splice = spec
                        splice_skip_vsr = spec.skip_vsr
                        splice_buf_vsr.clear()
                        staged_pcm.clear()

            # Wait for flow-control buffer headroom before generating next chunk
            cur_out_frames = scheduled_frames if async_mux is not None else muxer.frames
            if not sess.flow.wait_for_output(
                cur_out_frames / FPS,
                sess.stop_event.is_set,
                interrupt=_has_pending_rollback if sess.supports_splice else None,
            ):
                if sess.stop_event.is_set():
                    break
                continue

            window = sess.pcm.prepare()
            if window is None:
                if sess.pcm.eof:
                    break
                credit = sess.pcm.request_window()
                sess.emit_event({"type": "input.credit", "session_id": sess.session_id, **credit})
                sess.pcm_wake.wait(0.02)
                sess.pcm_wake.clear()
                continue

            # Notify client of updated required_until_sample & allowed_until_sample
            sess.emit_event({"type": "input.credit", "session_id": sess.session_id, **sess.pcm.credit()})

            chunk_idx = window.index
            chunk_start_sample = window.pcm_start_sample
            chunk_end_sample = chunk_start_sample + window.pcm.shape[-1]
            _apply_pending_prompts(chunk_idx, chunk_start_sample, chunk_end_sample)

            # Encode audio window + run H3 DiT chunk
            audio_latents = window.encode(audio_stream)
            if window.final and window.output_frames is not None:
                rem_frames = max(1, window.output_frames - emitted_h3)
                # Number of latent video steps covering rem_frames
                acc, vid_t = 0, 0
                for step_f in PackedSequenceBuilder.FRAME_PER_TOKEN:
                    if acc >= rem_frames:
                        break
                    acc += step_f
                    vid_t += 1
                vid_t = max(1, min(ar["chunk_size"], vid_t))
            else:
                vid_t = ar["chunk_size"]

            chunk_input, committed_rows = timeline.build_chunk_input(
                chunk_idx, vid_t, window.start, window.stop, window.encode_stop, audio_latents
            )
            rot = timeline.sink_rotation(chunk_idx)
            if rot is not None:
                live_blocks.shift_sinks(rot)

            noise = torch.randn((1, video_channels, vid_t, lh, lw), device="cuda", dtype=torch.float32, generator=chunk_rng)
            if cfg["reuse"] and not live_blocks.skip_second and vid_t == ar["chunk_size"]:
                cal_noise = torch.randn(
                    (1, video_channels, vid_t, lh, lw),
                    device="cuda",
                    dtype=torch.float32,
                    generator=torch.Generator(device="cuda").manual_seed(42),
                )
                chosen, meta = live_blocks.calibrate_reuse(
                    cal_noise, [chunk_input], cfg["reuse"], max_rows=max_chunk_rows
                )
                live_blocks.set_prefix(current_prefix_layers, reset=True)
                log.info(
                    "WS session=%s profile=%s calibrated step-1 reuse (%d layers): %s",
                    sess.session_id,
                    sess.profile,
                    len(chosen),
                    meta["spans"],
                )
            clean = (chunk_idx % cfg["clean"] == 0) and not window.final
            steady_capture = (
                True
                if not opt.h3_steady_graph_only
                else (
                    not window.final
                    and vid_t == ar["chunk_size"]
                    and (window.encode_stop - window.stop) == sess.lookahead_tokens
                )
            )
            # With h3_steady_graph_only, final/short-lookahead chunks run eager instead of capturing extra graphs.
            v_lat = live_blocks.generate(noise, chunk_input, clean, capture=steady_capture)
            if not window.final:
                live_blocks.commit(committed_rows)

            video = decoder.push(v_lat, window.final)
            if video is not None and window.final and window.output_frames is not None:
                video = video[: max(0, window.output_frames - emitted_h3)]
            if video is not None:
                emitted_h3 += len(video)

            streaming_sr = upscaler is not None and getattr(upscaler, "is_streaming", False)
            if streaming_sr:
                gpu_rgb_sr = upscaler.push_gpu_u8(video, final=window.final)
                del video
                if async_mux is not None:
                    if gpu_rgb_sr is not None and len(gpu_rgb_sr):
                        emitted_vsr += len(gpu_rgb_sr)
                        scheduled_frames += len(gpu_rgb_sr)
                    async_mux.submit(
                        gpu_rgb_sr if (gpu_rgb_sr is not None and len(gpu_rgb_sr)) else None,
                        window.pcm,
                        chunk_idx,
                        window.rewind_seq,
                        sess.pcm.processed,
                    )
                    del gpu_rgb_sr
                    if window.final:
                        break
                    continue
                rgb = gpu_rgb_sr.cpu().numpy() if (gpu_rgb_sr is not None and len(gpu_rgb_sr)) else None
                del gpu_rgb_sr
            else:
                if video is not None and upscaler is not None and len(video):
                    video = upscaler(video)

                if async_mux is not None:
                    gpu_rgb = (
                        video.permute(0, 2, 3, 1).mul_(255).round_().byte().contiguous()
                        if video is not None
                        else None
                    )
                    del video
                    if gpu_rgb is not None and len(gpu_rgb):
                        emitted_vsr += len(gpu_rgb)
                        scheduled_frames += len(gpu_rgb)
                    async_mux.submit(
                        gpu_rgb if (gpu_rgb is not None and len(gpu_rgb)) else None,
                        window.pcm,
                        chunk_idx,
                        window.rewind_seq,
                        sess.pcm.processed,
                    )
                    del gpu_rgb
                    if window.final:
                        break
                    continue

                rgb = format_video(video) if video is not None else None
                del video

            if rgb is not None:
                emitted_vsr += len(rgb)

            if sess.supports_splice and not window.final:
                _save_ckpt(chunk_idx)
                sess.pcm.record_chunk_layout(chunk_idx, emitted_h3, emitted_vsr)

            # Stage PCM for splice alignment or feed directly for sequential playback
            if active_splice is not None:
                if window.pcm.shape[-1]:
                    pcm_end = chunk_start_sample + window.pcm.shape[-1]
                    if pcm_end > active_splice.model_origin_sample:
                        trim = max(0, active_splice.model_origin_sample - chunk_start_sample)
                        part = window.pcm[:, trim:] if trim else window.pcm
                        if part.shape[-1]:
                            staged_pcm.append((chunk_idx, part))
            elif sess.supports_splice:
                while staged_pcm and staged_pcm[-1][0] >= chunk_idx:
                    staged_pcm.pop()
                if window.pcm.shape[-1]:
                    staged_pcm.append((chunk_idx, window.pcm))
            else:
                muxer.feed_pcm(window.pcm)

            out_rgb = rgb
            if active_splice is not None:
                if rgb is not None and len(rgb):
                    part = rgb
                    if splice_skip_vsr > 0:
                        take = min(splice_skip_vsr, len(part))
                        part = part[take:]
                        splice_skip_vsr -= take
                    if len(part):
                        splice_buf_vsr.append(part)
                vsr_ready = sum(len(x) for x in splice_buf_vsr)
                need = max(1, active_splice.interp_frames)
                if not ((vsr_ready >= need) or (window.final and vsr_ready > 0)):
                    continue
                spec = active_splice
                active_splice = None
                cand = np.concatenate(splice_buf_vsr, axis=0) if len(splice_buf_vsr) > 1 else splice_buf_vsr[0]
                splice_buf_vsr.clear()
                cand_t = torch.from_numpy(cand)

                t_play_before = sess.flow.estimated_consumed_s()
                if spec.reason in ("speech", "prompt_idle"):
                    cut_frame = math.ceil((t_play_before + splice_margin_s) * FPS)
                else:
                    cut_frame = spec.cut_frame
                cut_s = cut_frame / FPS
                can_cut = (
                    cut_frame < muxer.frames - 2
                    and (cut_s - t_play_before) >= (splice_margin_s - 0.05)
                    and (cut_frame - 1) in frame_ring
                )
                bridged = cand_t
                dis_ok, dis_ms = False, 0.0
                if can_cut:
                    anchor_t = torch.from_numpy(frame_ring[cut_frame - 1])
                    bridged_v, dis_ms, v_ok = dis_splice_bridge(
                        anchor_t, cand_t, spec.interp_frames, timeout_s=dis_timeout_s
                    )
                    dis_ok = bool(v_ok and bridged_v is not None)
                    t_play_after = sess.flow.estimated_consumed_s()
                    if dis_ok and (cut_s - t_play_after) >= max(0.25, splice_margin_s - 0.15):
                        bridged = bridged_v
                        splice_id += 1
                        cut_sample = round(cut_frame * muxer.audio_rate / FPS)
                        sess.flow.splice(cut_s, splice_id)
                        sess.emit_event(
                            {
                                "type": "video.splice",
                                "session_id": sess.session_id,
                                "splice_id": splice_id,
                                "cut_time_s": cut_s,
                                "cut_frame": cut_frame,
                                "interp_frames": spec.interp_frames,
                            }
                        )
                        muxer.reset_for_splice(cut_frame, cut_sample, splice_id)
                        for k in [k for k in frame_ring if k >= cut_frame]:
                            del frame_ring[k]
                        origin_frame = round(spec.model_origin_sample * FPS / muxer.audio_rate)
                        sess.pcm.set_output_frame_delta(cut_frame - origin_frame)
                        log.info(
                            "WS committed splice id=%d reason=%s cut_frame=%d (%.3fs) t_play=%.3fs dis_ms=%.1f",
                            splice_id,
                            spec.reason,
                            cut_frame,
                            cut_s,
                            t_play_after,
                            dis_ms,
                        )
                    else:
                        can_cut = False
                if not can_cut:
                    # Automatic fallback to sequential playback if DIS stalls or cut deadline passed.
                    t_now = sess.flow.estimated_consumed_s()
                    log.warning(
                        "WS splice fallback to sequential reason=%s cut_s=%.3f t_play=%.3f dis_ok=%s dis_ms=%.1f seq_frame=%d",
                        spec.reason,
                        cut_s,
                        t_now,
                        dis_ok,
                        dis_ms,
                        muxer.frames,
                    )
                    seq_anchor = frame_ring.get(muxer.frames - 1)
                    if seq_anchor is not None:
                        bridged = linear_crossfade_bridge(torch.from_numpy(seq_anchor), cand_t, spec.interp_frames)
                    origin_frame = round(spec.model_origin_sample * FPS / muxer.audio_rate)
                    sess.pcm.set_output_frame_delta(muxer.frames - origin_frame)
                    muxer.audio = torch.empty(muxer.audio_channels, 0, dtype=torch.float32)
                out_rgb = bridged.numpy()
                sess.pcm.accept_batch(window.rewind_seq, chunk_idx, muxer.frames + len(out_rgb), force=True)

            if out_rgb is not None and len(out_rgb):
                if sess.supports_splice:
                    target_samples = round((muxer.frames + len(out_rgb)) * muxer.audio_rate / FPS)
                    have_samples = muxer.samples + muxer.audio.shape[-1]
                    if target_samples > have_samples:
                        _drain_staged_pcm(target_samples - have_samples)
                    base_f = muxer.frames
                    for off in range(len(out_rgb)):
                        frame_ring[base_f + off] = out_rgb[off].copy()
                    ring_floor = max(0, base_f + len(out_rgb) - 192)
                    for k in [k for k in frame_ring if k < ring_floor]:
                        del frame_ring[k]
                frags = muxer.encode_batch(out_rgb)
                sess.pcm.accept_batch(window.rewind_seq, chunk_idx, muxer.frames)
                for frag in frags:
                    sess.emit_media(
                        {
                            "type": "video.fragment",
                            "session_id": sess.session_id,
                            "track": "vsr",
                            "splice_id": frag.splice_id,
                            "video_span": {"offset": frag.start_frame, "duration": frag.num_frames, "time_base": [1, FPS]},
                            "audio_span": {
                                "offset": frag.start_sample,
                                "duration": frag.num_samples,
                                "time_base": [1, frag.sample_rate],
                            },
                        },
                        frag.data,
                        frag.end_s,
                        frag.splice_id,
                    )
                sess.emit_event(
                    {
                        "type": "video.chunk_metadata",
                        "session_id": sess.session_id,
                        "chunk_index": chunk_idx,
                        "input_committed_until_sample": sess.pcm.processed,
                    }
                )
            if window.final:
                break

        # Flush remaining encoder frames on clean EOF
        if async_mux is not None:
            async_mux.close(drain=not sess.stop_event.is_set())
        if not sess.stop_event.is_set():
            sess.flow.drain()
            for frag in muxer.finish():
                sess.emit_media(
                    {
                        "type": "video.fragment",
                        "session_id": sess.session_id,
                        "track": "vsr",
                        "splice_id": frag.splice_id,
                        "video_span": {"offset": frag.start_frame, "duration": frag.num_frames, "time_base": [1, FPS]},
                        "audio_span": {
                            "offset": frag.start_sample,
                            "duration": frag.num_samples,
                            "time_base": [1, frag.sample_rate],
                        },
                    },
                    frag.data,
                    frag.end_s,
                    frag.splice_id,
                )
    finally:
        if async_mux is not None:
            async_mux.close(drain=False)
        audio_stream.release()
        muxer._close_current(drop=True)
        checkpoints.clear()
        frame_ring.clear()


# --------------------------------------------------------------------------- #
# WebSocket transport handler (FastAPI / Starlette WebSocket)                 #
# --------------------------------------------------------------------------- #


async def handle_realtime_ws(
    websocket,
    service,
    *,
    runtime: RealtimeRuntime | None = None,
    session_runner: Callable[[_RealtimeSession, Any, RealtimeRuntime], None] | None = None,
) -> None:
    """Handle one /v1/realtime/video WebSocket connection end-to-end."""
    await websocket.accept()
    send_lock = asyncio.Lock()

    async def send_json_now(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def send_media_now(meta: dict[str, Any], raw: bytes) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(meta, ensure_ascii=False))
            await websocket.send_bytes(raw)

    # 1. Read opening session.start message
    try:
        first_msg = await websocket.receive()
    except Exception:
        return
    if first_msg.get("type") == "websocket.disconnect":
        return
    raw_text = first_msg.get("text")
    if not raw_text or len(raw_text.encode("utf-8")) > MAX_START_BYTES:
        await send_json_now({"type": "error", "code": "invalid_start", "message": "Expected session.start JSON"})
        await websocket.close(code=1008)
        return
    try:
        start = json.loads(raw_text)
        if not isinstance(start, dict) or start.get("type") != "session.start":
            raise ValueError("First message must be session.start")
        prompt = str(start.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must be nonempty")
        image_b64 = start.get("image_data")
        if not isinstance(image_b64, str) or not image_b64:
            raise ValueError("image_data base64 is required")
        image_bytes = base64.b64decode(image_b64, validate=True)
        audio_cfg = start.get("audio_input") or {}
        if audio_cfg.get("mode", "pcm_stream") != "pcm_stream":
            raise ValueError("Only audio_input.mode='pcm_stream' is supported")
        pcm_format = PCMFormat(
            sample_rate=int(audio_cfg.get("sample_rate", 24000)),
            channels=int(audio_cfg.get("channels", 1)),
            encoding=str(audio_cfg.get("format", "s16le")),
        )
        req_window = start.get("initial_window_s", DEFAULT_WINDOW_S)
        window_s = float(req_window) if req_window is not None else DEFAULT_WINDOW_S
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("initial_window_s must be positive")
        window_s = min(window_s, DEFAULT_WINDOW_S)
        profile = str(start.get("profile") or service.profile)
        if profile not in PROFILES:
            profile = service.profile
        supports_splice = bool(start.get("supports_splice", False))
        interp_frames = int(start.get("splice_interp_frames", DEFAULT_SPLICE_INTERP_FRAMES))
    except Exception as exc:
        await send_json_now({"type": "error", "code": "invalid_request", "message": str(exc)})
        await websocket.close(code=1008)
        return

    sid = "sess-" + uuid.uuid4().hex[:16]
    if not service.begin("ws-session", {"session_id": sid, "profile": profile}, sid):
        await send_json_now(
            {"type": "error", "code": "session_busy", "message": "The GPU is in use by another session"}
        )
        await websocket.close(code=1013)
        return

    loop = asyncio.get_running_loop()
    control_q: deque[dict[str, Any]] = deque()
    media_q: deque[tuple[dict[str, Any], bytes, float | None, int]] = deque()
    out_wake = asyncio.Event()
    producer_done = asyncio.Event()
    min_splice_id = 0
    frag_seq = 0

    def _wake_out() -> None:
        loop.call_soon_threadsafe(out_wake.set)

    def emit_event(payload: dict[str, Any]) -> None:
        nonlocal min_splice_id
        if payload.get("type") == "video.splice":
            min_splice_id = max(min_splice_id, int(payload.get("splice_id", 0)))
        control_q.append(payload)
        _wake_out()

    def emit_media(meta: dict[str, Any], data: bytes, end_s: float | None, splice_id: int) -> None:
        media_q.append((meta, data, end_s, splice_id))
        _wake_out()

    sess = _RealtimeSession(
        sid,
        image_bytes=image_bytes,
        prompt=prompt,
        pcm_format=pcm_format,
        profile=profile,
        window_s=window_s,
        supports_splice=supports_splice,
        splice_interp_frames=interp_frames,
        loop=loop,
        emit_event=emit_event,
        emit_media=emit_media,
    )
    active_runtime = runtime if runtime is not None else getattr(service, "ws_runtime", None)
    if active_runtime is None:
        active_runtime = RealtimeRuntime(profile=service.profile)
    runner = session_runner or run_gpu_realtime_session

    def _run_producer() -> None:
        try:
            runner(sess, service, active_runtime)
        except torch.cuda.OutOfMemoryError as exc:
            log.exception("WS session=%s CUDA OOM", sid)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sess.error = exc
            sess.done_reason = "cuda_oom"
            emit_event(
                {
                    "type": "error",
                    "code": "cuda_oom",
                    "message": (
                        f"CUDA out of memory ({exc}). Close background GPU workloads to free VRAM "
                        "or switch to profile='sr528' (540p)."
                    ),
                }
            )
        except (DataError, ValueError) as exc:
            log.warning("WS session=%s invalid input: %s", sid, exc)
            sess.error = exc
            sess.done_reason = "invalid_input"
            emit_event({"type": "error", "code": "invalid_image", "message": str(exc)})
        except Exception as exc:
            log.exception("WS session=%s producer failed", sid)
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                code = "cuda_oom"
            else:
                code = "runtime_error"
            sess.error = exc
            sess.done_reason = code if code == "cuda_oom" else "error"
            emit_event({"type": "error", "code": code, "message": f"{type(exc).__name__}: {exc}"})
        finally:
            sess.flow.drain()
            loop.call_soon_threadsafe(producer_done.set)
            _wake_out()

    producer_thread = threading.Thread(target=_run_producer, name=f"joi-ws-{sid[:10]}", daemon=True)
    producer_thread.start()

    async def sender_loop() -> None:
        nonlocal frag_seq
        try:
            while True:
                out_wake.clear()
                progressed = False
                while control_q:
                    msg = control_q.popleft()
                    if msg.get("type") == "video.splice":
                        cut_sid = int(msg.get("splice_id", 0))
                        # Drop stale pre-splice media fragments waiting in queue
                        while media_q and media_q[0][0].get("type") == "video.fragment" and media_q[0][3] < cut_sid:
                            media_q.popleft()
                    await send_json_now(msg)
                    progressed = True
                while media_q:
                    meta, raw, end_s, item_sid = media_q[0]
                    if meta.get("type") == "video.fragment" and item_sid < min_splice_id:
                        media_q.popleft()
                        progressed = True
                        continue
                    if meta.get("type") == "video.init" or end_s is None:
                        media_q.popleft()
                        await send_media_now(meta, raw)
                        progressed = True
                        continue
                    if not sess.flow.begin_delivery(end_s):
                        break
                    media_q.popleft()
                    meta = {**meta, "sequence": frag_seq}
                    frag_seq += 1
                    await send_media_now(meta, raw)
                    progressed = True
                if producer_done.is_set() and not control_q and not media_q:
                    await send_json_now(
                        {"type": "session.done", "session_id": sid, "reason": sess.done_reason}
                    )
                    return
                if not progressed:
                    try:
                        await asyncio.wait_for(out_wake.wait(), 0.05)
                    except asyncio.TimeoutError:
                        pass
        except Exception:
            sess.request_stop("disconnect")

    def _schedule_prompt_update(
        event_id: str,
        prompt_text: str,
        *,
        from_sample: int | None,
        live: bool,
        expires_at_sample: int | None = None,
    ) -> None:
        noop = sess.prompts.submit(
            event_id,
            prompt_text,
            from_sample=from_sample,
            live=live,
            expires_at_sample=expires_at_sample,
        )
        if noop is not None:
            emit_event(
                {
                    "type": "prompt.applied",
                    "session_id": sid,
                    "event_id": event_id,
                    "from_sample": from_sample,
                    "prompt": prompt_text,
                }
            )

    sender_task = asyncio.create_task(sender_loop())
    try:
        while not sess.stop_event.is_set():
            try:
                msg = await websocket.receive()
            except Exception:
                sess.request_stop("disconnect")
                break
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                sess.request_stop("disconnect")
                break
            raw_bytes = msg.get("bytes")
            if raw_bytes is not None:
                try:
                    if len(raw_bytes) < 4:
                        raise ValueError("Truncated binary audio.append packet")
                    hdr_len = struct.unpack_from("<I", raw_bytes, 0)[0]
                    if 4 + hdr_len > len(raw_bytes):
                        raise ValueError("Invalid audio.append header length")
                    hdr = json.loads(raw_bytes[4 : 4 + hdr_len].decode("utf-8"))
                    if hdr.get("type") != "audio.append":
                        raise ValueError("Binary packet must have type='audio.append'")
                    pcm_bytes = raw_bytes[4 + hdr_len :]
                    start_sample = int(hdr["start_sample"])
                    silence = bool(hdr.get("silence", False))
                    rewind_epoch = int(hdr.get("rewind_epoch", 0))
                    prev_epoch = sess.pcm._epoch
                    sess.pcm.append(start_sample, pcm_bytes, silence=silence, rewind_epoch=rewind_epoch)
                    if sess.supports_splice and sess.pcm._epoch != prev_epoch:
                        emit_event({"type": "input.credit", "session_id": sid, **sess.pcm.credit()})
                    updates = hdr.get("prompt_updates") or ()
                    for item in updates:
                        p_text = str(item.get("prompt") or "").strip()
                        from_sample = int(item["from_sample"])
                        if not p_text:
                            continue
                        abs_pos = (sess.pcm._epoch_base + from_sample) if sess.supports_splice else from_sample
                        exp_raw = item.get("expires_at_sample")
                        exp_abs = (
                            ((sess.pcm._epoch_base + int(exp_raw)) if sess.supports_splice else int(exp_raw))
                            if exp_raw is not None
                            else None
                        )
                        ev_id = f"prompt-{abs_pos}"
                        _schedule_prompt_update(
                            ev_id,
                            p_text,
                            from_sample=abs_pos,
                            live=False,
                            expires_at_sample=exp_abs,
                        )
                    sess.pcm_wake.set()
                except Exception as exc:
                    emit_event({"type": "error", "code": "invalid_pcm", "message": str(exc)})
                continue

            text = msg.get("text")
            if text is None:
                continue
            try:
                body = json.loads(text)
            except ValueError:
                emit_event({"type": "error", "code": "invalid_json", "message": "Malformed JSON message"})
                continue
            kind = body.get("type")
            if kind == "session.flow.update":
                try:
                    if body.get("session_id") != sid:
                        raise ValueError("flow update belongs to a different session")
                    sess.flow.update(
                        update_id=int(body["update_id"]),
                        consumed_until_s=float(body["consumed_until_s"]),
                        buffered_until_s=float(body["buffered_until_s"]),
                        desired_until_s=float(body["desired_until_s"]),
                        paused=bool(body.get("paused", False)),
                        splice_id=int(body.get("splice_id", 0)),
                    )
                    _wake_out()
                except Exception as exc:
                    emit_event({"type": "error", "code": "invalid_flow_update", "message": str(exc)})
            elif kind == "prompt.update":
                p_text = str(body.get("prompt") or "").strip()
                ack = bool(body.get("request_ack", False))
                ev_id = uuid.uuid4().hex
                if not p_text:
                    emit_event(
                        {
                            "type": "prompt.rejected",
                            "session_id": sid,
                            "event_id": ev_id,
                            "code": "invalid_prompt",
                            "message": "The prompt must be nonempty.",
                            "prompt": p_text,
                        }
                    )
                    continue
                if ack:
                    emit_event(
                        {"type": "prompt.received", "session_id": sid, "event_id": ev_id, "prompt": p_text}
                    )
                from_s = body.get("from_sample")
                exp_s = body.get("expires_at_sample")
                _schedule_prompt_update(
                    ev_id,
                    p_text,
                    from_sample=int(from_s) if from_s is not None else None,
                    live=from_s is None,
                    expires_at_sample=int(exp_s) if exp_s is not None else None,
                )
                sess.pcm_wake.set()
            elif kind == "audio.end":
                try:
                    sample_count = int(body["sample_count"])
                    re_val = body.get("rewind_epoch")
                    sess.pcm.end(sample_count, rewind_epoch=int(re_val) if re_val is not None else None)
                    sess.pcm_wake.set()
                except Exception as exc:
                    emit_event({"type": "error", "code": "invalid_audio_end", "message": str(exc)})
            elif kind == "session.stop":
                sess.request_stop("stop")
                break
            else:
                emit_event({"type": "error", "code": "unknown_message", "message": f"Unknown message type: {kind!r}"})
    finally:
        if not producer_done.is_set():
            sess.request_stop(sess.done_reason)
        await loop.run_in_executor(None, producer_thread.join, 10.0)
        try:
            await asyncio.wait_for(sender_task, timeout=5.0)
        except Exception:
            sender_task.cancel()
        service.end()
        try:
            await websocket.close()
        except Exception:
            pass
