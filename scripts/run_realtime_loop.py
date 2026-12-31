# Modified for Joi Avatar. Single-GPU s300 inference and local streaming.
"""Stream Joi C1-Avatar Turbo through TAEH3 on a single GPU."""

import argparse
import base64
import ctypes
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path


from bundle_paths import MODEL_ROOT, CACHE_DIR, WGT_DIR, setup_sys_path
from profiles import (
    CHECKPOINT_NAME,
    DEFAULT_PROFILE,
    PROFILES,
    QUICKSR_NAME,
    SHA44,
    SHA_QUICKSR,
    is_square_only_mode,
    output_dimensions,
    resolve_profile,
    resolve_recavsr720_mode,
    resolve_recavsr_dir,
    resolve_video_codec,
    schedule,
    target_latent_hw,
)

setup_sys_path()
import av
import torch
import torch.nn.functional as F
from avatar.h3.attention import (
    attention_varlen,
    attention_with_kvcache,
    default_backend_preference,
    get_backend,
    kvcache_backend_name,
    set_backend,
    use_kv_varlen,
    varlen_backend_name,
)
from avatar.conditioning_cache import asset_version, default_cache, key_for, tensor_digest
from avatar.h3.dataset import AUDIO_SAMPLE_RATE, FPS
from avatar.h3.fused_triton_ops import fused_gated_add, fused_qk_norm_rope
from avatar.h3.h3_quant_runtime import _tkey
from avatar.h3.live_vae import TAEH3Decoder
from avatar.h3.model import (
    ADALN_MODALITIES,
    PackedSequenceBuilder,
    apply_rope,
    ar_chunks,
    pack_audio,
    patchify_video,
    unpatchify_video,
)
from avatar.h3.pipeline import FlowMatchScheduler, segment_boundaries
from avatar.h3.utils import prepare_anchors, to_device
from prefix import FP8KVCache, _call_quant_model_fn
from h3_runtime_opt import load_h3_runtime_opt
import live_fp8_kv


def emit(kind, **fields):
    print("H3_EVENT " + json.dumps(dict(kind=kind, time=time.time(), **fields)), flush=True)


def validated_skip_s0(indices, elite):
    """Accept a probed step-0 skip list only when it was measured on this checkpoint."""
    path = Path(__file__).parent / "elite44l/step0_sensitivity.json"
    if not path.is_file():
        raise ValueError("Missing scripts/elite44l/step0_sensitivity.json; restore it from this code release")
    probe = json.loads(path.read_text("utf-8"))
    if probe.get("checkpoint_sha256") != SHA44 or probe.get("physical_layers") != elite.layers:
        raise ValueError("The step-0 sensitivity file does not belong to this checkpoint")
    measured = probe.get("single", {})
    unknown = [i for i in indices if str(i) not in measured]
    if unknown or len(set(indices)) != len(indices):
        raise ValueError(f"Step-0 skip indices are outside the measured set: {unknown}")
    return sorted(set(indices))


class BenchmarkGPU:
    def __init__(self):
        self.readings = []
        if not shutil.which("nvidia-smi"):
            self.process = None
            return
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=1000",
            ],
            stdout=subprocess.PIPE,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.process.stdout:
            parts = [v.strip() for v in line.split(",")]
            if len(parts) == 2 and all(v.isdigit() for v in parts):
                self.readings.append((time.perf_counter(), int(parts[0]), int(parts[1])))

    def close(self):
        if self.process is None:
            return
        self.process.terminate()
        self.process.wait()
        self.thread.join()


_FFMPEG_FLUSH = None
_AVFORMAT_CLASS_PTR = None
_CONTAINER_CTX_OFFSETS: dict[type, int] = {}


def _resolve_ffmpeg_flush():
    global _FFMPEG_FLUSH, _AVFORMAT_CLASS_PTR
    if _FFMPEG_FLUSH is not None:
        return _FFMPEG_FLUSH
    if os.name == "nt" or not getattr(av, "__version__", "").startswith("17."):
        _FFMPEG_FLUSH = False
        return False
    try:
        lib_dir = Path(av.__file__).resolve().parent.parent / "av.libs"
        lib_path = next(lib_dir.glob("*libavformat*"))
        libfmt = ctypes.PyDLL(str(lib_path))
        libfmt.av_interleaved_write_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libfmt.av_interleaved_write_frame.restype = ctypes.c_int
        libfmt.av_write_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libfmt.av_write_frame.restype = ctypes.c_int
        try:
            libfmt.avformat_get_class.argtypes = []
            libfmt.avformat_get_class.restype = ctypes.c_void_p
            _AVFORMAT_CLASS_PTR = libfmt.avformat_get_class() or None
        except Exception:
            _AVFORMAT_CLASS_PTR = None
        _FFMPEG_FLUSH = (libfmt.av_interleaved_write_frame, libfmt.av_write_frame)
    except Exception:
        _FFMPEG_FLUSH = False
    return _FFMPEG_FLUSH


def _is_avformat_ctx(ptr: int | None) -> bool:
    if not ptr or ptr < 0x10000 or (ptr & 0x7):
        return False
    av_class = ctypes.c_void_p.from_address(ptr).value
    if not av_class or av_class < 0x10000:
        return False
    if _AVFORMAT_CLASS_PTR is not None:
        return av_class == _AVFORMAT_CLASS_PTR
    return ctypes.c_char_p.from_address(av_class).value == b"AVFormatContext"


def _avformat_ctx_ptr(container) -> int | None:
    if not getattr(av, "__version__", "").startswith("17."):
        return None
    if _FFMPEG_FLUSH is None:
        _resolve_ffmpeg_flush()
    cls = type(container)
    base = id(container)
    cached_off = _CONTAINER_CTX_OFFSETS.get(cls)
    if cached_off is not None:
        try:
            ptr = ctypes.c_void_p.from_address(base + cached_off).value
            if _is_avformat_ctx(ptr):
                return ptr
        except Exception:
            return None
        return None
    max_off = min(getattr(cls, "__basicsize__", 64), 128)
    candidates = [off for off in (24, 32, 40) if off + 8 <= max_off]
    try:
        for off in candidates:
            ptr = ctypes.c_void_p.from_address(base + off).value
            if _is_avformat_ctx(ptr):
                _CONTAINER_CTX_OFFSETS[cls] = off
                return ptr
    except Exception:
        return None
    return None


class StreamMuxer:
    """Keep one encoder clock across input loops.

    Offline saves decouple x264 IDR cadence (keyint=68, crf=18) from 17-frame H3 chunk seams.
    Live streams use crf=20 and decouple IDR to keyint=34 when frag_custom is available,
    while preserving keyint=17 on frag_keyframe fallbacks (e.g. Windows) so chunk latency stays flat.
    When frag_custom is active and an IDR falls mid-batch (e.g. across loop wrap or streaming SR),
    the preceding P-frames are flushed first so every fragment marked keyframe=True starts on an IDR.
    """

    def __init__(self, width, height, publish, output=None, *, flush_fragments=None, codec=None):
        self.data = bytearray()
        self.publish = publish
        self.output = output
        self.frames = 0
        self.audio_samples = 0
        self.gop_frames = 0
        self.closed_gops = deque()
        self._frag_frames = 0
        self._frag_starts_with_keyframe = False
        want_flush = bool(publish) if flush_fragments is None else bool(flush_fragments)
        self._flush_fns = _resolve_ffmpeg_flush() if want_flush else False
        movflags = (
            "empty_moov+frag_custom+default_base_moof"
            if self._flush_fns
            else "empty_moov+frag_keyframe+default_base_moof"
        )
        if publish:
            keyint = 34 if self._flush_fns else 17
            crf = "20"
            preset = "veryfast"
        else:
            keyint = 68
            crf = "18"
            preset = "ultrafast"
        self.keyint = keyint
        codec_pref = (codec if codec is not None else os.getenv("JOI_VIDEO_CODEC", "x264")).strip().lower()
        want_nvenc = codec_pref in ("nvenc", "h264_nvenc")
        attempts = (True, False) if want_nvenc else (False,)
        for use_nvenc in attempts:
            self.data.clear()
            if self.output is not None and hasattr(self.output, "seek") and hasattr(self.output, "truncate"):
                self.output.seek(0)
                self.output.truncate(0)
            container = None
            try:
                container = av.open(
                    self,
                    "w",
                    format="mp4",
                    options={
                        "movflags": movflags,
                        "video_track_timescale": "24000",
                        "max_interleave_delta": "30000",
                    },
                )
                self._ctx_ptr = _avformat_ctx_ptr(container) if self._flush_fns else None
                container.metadata["comment"] = "AI-generated video | Joi Avatar | Powered by MiniMax H3"
                if use_nvenc:
                    video = container.add_stream("h264_nvenc", rate=FPS)
                    video.width, video.height = width, height
                    video.pix_fmt = "yuv420p"
                    video_options = {
                        "preset": "p1",
                        "tune": "ll",
                        "rc": "constqp",
                        "qp": crf,
                        "bf": "0",
                        "g": str(keyint),
                    }
                    video.options = dict(video_options)
                else:
                    video = container.add_stream("libx264", rate=FPS)
                    video.width, video.height = width, height
                    video.pix_fmt = "yuv420p"
                    video_options = {
                        "preset": preset,
                        "tune": "zerolatency",
                        "crf": crf,
                        "x264-params": f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0",
                    }
                    video.options = dict(video_options)
                    if want_flush:
                        video.codec_context.thread_count = 4
                audio = container.add_stream("aac", rate=AUDIO_SAMPLE_RATE)
                audio.layout = "stereo"
                container.start_encoding()
                self.container = container
                self.video = video
                self.video_options = video_options
                self.video_codec = "h264_nvenc" if use_nvenc else "libx264"
                self.audio = audio
                break
            except Exception:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
                if not use_nvenc:
                    raise
        self.send("init")

    def write(self, data):
        if self.output is not None:
            self.output.write(data)
        self.data.extend(data)
        return len(data)

    def flush(self):
        pass

    def _flush_fragment(self):
        if not self._flush_fns or not self._ctx_ptr:
            return
        interleaved, write_frame = self._flush_fns
        rc = interleaved(self._ctx_ptr, None)
        if rc < 0:
            raise RuntimeError(f"av_interleaved_write_frame flush failed: {rc}")
        rc = write_frame(self._ctx_ptr, None)
        if rc < 0:
            raise RuntimeError(f"av_write_frame flush failed: {rc}")

    def send(self, kind):
        if self.data:
            if kind == "init":
                count = 0
                is_keyframe = True
            elif self._flush_fns:
                count = self._frag_frames
                is_keyframe = bool(self._frag_starts_with_keyframe)
            else:
                count = self.closed_gops.popleft() if self.closed_gops else self.gop_frames
                is_keyframe = True
            if self.publish:
                fields = dict(part=kind, frames=count, data=base64.b64encode(self.data).decode("ascii"))
                if kind != "init":
                    fields["keyframe"] = is_keyframe
                emit("media", **fields)
            if kind != "init":
                self._frag_frames = 0
                self._frag_starts_with_keyframe = False
                if self._flush_fns:
                    self.closed_gops.clear()
                    self.gop_frames = 0
                elif not self.closed_gops:
                    self.gop_frames = 0
        self.data.clear()

    def encode(self, frames, waveform, first):
        loop_start = round((self.frames - first) * AUDIO_SAMPLE_RATE / FPS)
        for rgb in frames:
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = self.frames, Fraction(1, FPS)
            for packet in self.video.encode(frame):
                if self._flush_fns and packet.is_keyframe and self._frag_frames > 0:
                    self._flush_fragment()
                    self.send("fragment")
                if packet.is_keyframe:
                    if self._frag_frames == 0:
                        self._frag_starts_with_keyframe = True
                    if self.gop_frames:
                        self.closed_gops.append(self.gop_frames)
                        self.gop_frames = 0
                self._frag_frames += 1
                self.gop_frames += 1
                self.container.mux(packet)
            self.frames += 1
            stop = round(self.frames * AUDIO_SAMPLE_RATE / FPS)
            count = stop - self.audio_samples
            offset = self.audio_samples - loop_start
            pcm = waveform[:, offset : offset + count]
            if pcm.shape[1] < count:
                pcm = F.pad(pcm, (0, count - pcm.shape[1]), mode="replicate")
            audio = av.AudioFrame.from_ndarray(pcm.contiguous().numpy(), format="fltp", layout="stereo")
            audio.pts, audio.time_base, audio.sample_rate = (
                self.audio_samples,
                Fraction(1, AUDIO_SAMPLE_RATE),
                AUDIO_SAMPLE_RATE,
            )
            for packet in self.audio.encode(audio):
                self.container.mux(packet)
            self.audio_samples = stop
            if not self._flush_fns:
                self.send("fragment")
        if self._flush_fns:
            self._flush_fragment()
            self.send("fragment")

    def close(self):
        for stream in (self.video, self.audio):
            for packet in stream.encode():
                self.container.mux(packet)
        self.container.close()
        self.send("fragment")


def format_video(video):
    return video.permute(0, 2, 3, 1).mul_(255).round_().byte().contiguous().cpu().numpy()


def _crop_sample_anchor_to_square(sample: dict) -> None:
    """Center-crop a non-square cached visual_anchor in latent space to match square-only mode."""
    blocks = sample.get("ref_blocks")
    anchor = sample.get("visual_anchor")
    if not blocks or anchor is None:
        return
    blk = blocks[0]
    ref_t = int(blk.get("latent_t", 0))
    ref_h = int(blk.get("latent_h", 0))
    ref_w = int(blk.get("latent_w", 0))
    if ref_t <= 0 or ref_h <= 0 or ref_w <= 0 or ref_h == ref_w:
        return
    side = min(ref_h, ref_w)
    if side < 2 or side % 2 != 0 or ref_h % 2 != 0 or ref_w % 2 != 0:
        raise ValueError(
            f"Cannot center-crop cached reference latent {ref_h}x{ref_w} to even square; "
            "provide a raw --image or switch to --profile sr528."
        )
    channels = anchor.shape[-1] // 4
    latent = unpatchify_video(anchor, ref_t, ref_h, ref_w, channels=channels)
    top = ((ref_h - side) // 2) & ~1
    left = ((ref_w - side) // 2) & ~1
    cropped = latent[:, :, :, top : top + side, left : left + side].contiguous()
    sample["visual_anchor"] = patchify_video(cropped)
    blk["latent_h"] = side
    blk["latent_w"] = side


def prepare_input(short_side, sample_name, *, force_square: bool = False):
    sample_path = CACHE_DIR / sample_name
    try:
        sample = torch.load(sample_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load prepared sample {sample_path}: {exc}") from exc
    input_height, input_width = sample["video_latent_shape"][-2:]
    height, width = target_latent_hw(short_side, input_height, input_width, force_square=force_square)
    sample["video_latent_shape"][-2:] = [height, width]
    if force_square:
        _crop_sample_anchor_to_square(sample)
    return sample


def prefix_context(dit, sample, config, *, lipsync=False):
    train = config["training"]
    visual_aug, audio_aug = train["imgvid_cond_noise_aug"], train["audio_cond_noise_aug"]
    rng = torch.Generator().manual_seed(42)
    distance = 0
    if lipsync:
        # The reference draws video and audio noise before augmentation of the anchors.
        for key in ("video_latent_shape", "audio_latent_shape"):
            torch.randn(sample[key], generator=rng, dtype=torch.float32)
        distance = config["autoregressive"]["prefix_anchor_chunks"]
    anchors = prepare_anchors(sample, visual_aug, audio_aug, generator=rng)
    store = default_cache() if os.getenv("JOI_H3_PREFIX_CACHE", "1") == "1" else None
    identity = None
    if store is not None:
        code = asset_version(Path(__file__), Path(__file__).with_name("prefix.py"),
                             Path(__file__).parent / "elite44l" / "packed.py",
                             Path(__file__).parents[1] / "avatar/h3")
        identity = key_for("turbo-prefix-context", SHA44, code, torch.cuda.get_device_capability(),
                           visual_aug, audio_aug, {name: tensor_digest(v) for name, v in anchors.items()})
    anchors = to_device(anchors, "cuda")
    empty_v = torch.empty(
        (*sample["video_latent_shape"][:2], 0, *sample["video_latent_shape"][-2:]), device="cuda"
    )
    empty_a = torch.empty((*sample["audio_latent_shape"][:2], 0), device="cuda")
    return dict(
        anchors=anchors,
        empty_v=empty_v,
        empty_a=empty_a,
        visual_aug=visual_aug,
        audio_aug=audio_aug,
        distance=distance,
        clean=torch.tensor(0.0),
        prefix_store=store,
        prefix_identity=identity,
    )


def build_segment_prefix(dit, sample, packs, config, segment, start, ctx, *, pin_memory=True):
    prefix, first, *_ = PackedSequenceBuilder.build_ar_inference(
        segment["text_tags"],
        sample["video_latent_shape"],
        sample["audio_latent_shape"],
        config["autoregressive"]["chunk_size"],
        ref_blocks=sample["ref_blocks"],
    )
    prefix["position_ids"][:, 0] += (
        packs[max(0, start - ctx["distance"])]["position_ids"][:, 0].min() - first["position_ids"][:, 0].min()
    )
    store = ctx.get("prefix_store")
    key = None
    if store is not None:
        key = key_for("turbo-h3-prefix", ctx["prefix_identity"], tensor_digest(segment["prompt_embeds"]),
                      {name: tensor_digest(value) for name, value in prefix.items()})
        hit = store.read(key)
        if hit is not None:
            saved, source = hit
            try:
                layers = []
                attn = dit.transformer_blocks[0].attn
                shape = (2, 1, len(prefix["token_tags"]), attn.heads, attn.head_dim)
                for i in range(len(dit.transformer_blocks)):
                    host = saved[f"kv{i}"]
                    scale = saved[f"scale{i}"]
                    if (host.dtype != torch.uint8 or host.shape != shape or scale.dtype != torch.float32
                            or scale.shape != (2, 1, 1, 1, 1)):
                        raise ValueError("Incompatible H3 prefix cache")
                    kv_host = host.view(torch.float8_e4m3fn)
                    if pin_memory:
                        kv_host = kv_host.pin_memory()
                    layers.append((kv_host, scale.cuda()))
                emit("prefix_cache", hit=source, tokens=shape[2])
                return layers
            except (KeyError, ValueError, RuntimeError):
                # A cache entry must satisfy this specific model layout.
                pass
    cache = FP8KVCache(None, use_fp8=True)
    _call_quant_model_fn(
        dit,
        ctx["empty_v"],
        ctx["empty_a"],
        to_device(prefix, "cuda"),
        segment["prompt_embeds"],
        ctx["clean"],
        ctx["clean"],
        **ctx["anchors"],
        visual_aug=ctx["visual_aug"],
        audio_aug=ctx["audio_aug"],
        kv_cache=cache,
        update_cache=True,
    )
    layers = []
    for layer in cache.layers.values():
        k, v, ks, vs = layer.entries.pop()
        host = torch.empty((2, 1, len(k), *k.shape[1:]), dtype=k.dtype, pin_memory=pin_memory)
        host[0, 0, : len(k)].copy_(k)
        host[1, 0, : len(v)].copy_(v)
        scale = torch.tensor([ks, vs], device="cuda").view(2, 1, 1, 1, 1)
        layers.append((host, scale))
    if store is not None:
        values = {}
        for i, (host, scale) in enumerate(layers):
            values[f"kv{i}"] = host.view(torch.uint8)
            values[f"scale{i}"] = scale.cpu()
        writer = getattr(store, "write_async", store.write)
        writer(key, values)
        emit("prefix_cache", hit="new", tokens=len(prefix["token_tags"]))
    return layers


def prepare_prefixes(dit, sample, packs, starts, config, *, lipsync=False, pin_memory=True):
    ctx = prefix_context(dit, sample, config, lipsync=lipsync)
    return {
        start: build_segment_prefix(dit, sample, packs, config, segment, start, ctx, pin_memory=pin_memory)
        for segment, start in zip(sample["segments"], starts)
    }


class LiveBlocks:
    def __init__(
        self,
        dit,
        capacity,
        history,
        sink,
        scheduler,
        indices,
        graph,
        fp8,
        mode,
        skip_first=None,
        *,
        use_clean=None,
        reuse_denoise_kv=None,
        graph_lengths=None,
        max_graph_lengths=None,
        share_graph_inputs=False,
        use_varlen=None,
    ):
        self.dit = dit
        self.capacity = int(capacity)
        self.history = history
        self.sink = sink
        self.graph = graph
        self.graphs = {}
        self.graph_lengths = None if graph_lengths is None else frozenset(int(n) for n in graph_lengths)
        self.max_graph_lengths = None if max_graph_lengths is None else int(max_graph_lengths)
        self._graphed_lengths = set()
        self.share_graph_inputs = bool(share_graph_inputs)
        self._shared_graph_inputs = {}
        self._shared_graph_outputs = {}
        self._warmed_base = False
        self._warmed_pack = False
        self.pool = torch.cuda.graph_pool_handle()
        self.meta = torch.zeros(3, dtype=torch.int32, device="cuda")
        self.length = self.meta[:1]
        self.use_varlen = use_kv_varlen() if use_varlen is None else bool(use_varlen)
        self._cu_k = torch.zeros(2, dtype=torch.int32, device="cuda")
        self._cu_q_cache = {}
        self.fp8 = fp8
        self.reuse_denoise_kv = mode != "c0" if reuse_denoise_kv is None else reuse_denoise_kv
        self.skip_first = frozenset(skip_first or ())
        self.skip_second = frozenset()
        self.step_residuals = {}
        self.reuse_ends = {}
        self.compare_residuals = None
        self.probe_rows = None
        self.probe = {}
        self.scales = []
        self.rotation = dit.rope(torch.zeros(1, 3, device="cuda"))
        self.prefix = 0
        self.spans = []
        self.layers = []
        self.mods = []
        self.indices = indices
        self.keys = [_tkey(1 - float(scheduler.timesteps[i]) / 1000) for i in indices]
        if use_clean is None:
            use_clean = mode != "c2"
        modulation_keys = self.keys + ([1000000] if use_clean else [])
        self.deltas = [
            float(scheduler.sigmas[j]) - float(scheduler.sigmas[i]) for i, j in zip(indices, indices[1:])
        ] + [-float(scheduler.sigmas[indices[-1]])]
        for block in dit.transformer_blocks:
            shape = (2, 1, capacity, block.attn.heads, block.attn.head_dim)
            self.layers.append(
                torch.empty(shape, device="cuda", dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)
            )
            if fp8:
                self.scales.append(torch.empty((*shape[:-1], 1), device="cuda", dtype=torch.float16))
            table = block.adaln_proj
            mods = []
            for key in modulation_keys:
                rows = table.table[[table.key_to_idx[key], table.key_to_idx[1000000]]]
                mods.append(tuple(x.reshape(-1, dit.hidden_size).contiguous() for x in rows.unbind(1)))
            self.mods.append(mods)
        if fp8:
            self.scratch = torch.empty_like(self.layers[0], dtype=torch.bfloat16)

    @staticmethod
    def move_history(cache, before, after, count):
        cache[:, :, after : after + count].copy_(cache[:, :, before : before + count].clone())

    def set_prefix(self, layers, reset):
        prev = self.prefix
        self.prefix = layers[0][0].shape[2]
        if reset:
            self.spans.clear()
            self.meta[1:].zero_()
        history = sum(self.spans)
        if history and self.prefix != prev:
            for cache in self.layers + self.scales:
                self.move_history(cache, prev, self.prefix, history)
        for i, (dest, (src, scale)) in enumerate(zip(self.layers, layers)):
            if self.fp8:
                dest[:, :, : self.prefix].copy_(src, non_blocking=True)
                self.scales[i][:, :, : self.prefix].copy_(scale)
            else:
                dest[:, :, : self.prefix].copy_(src.to("cuda", non_blocking=True).float() * scale)
        self.length.fill_(self.prefix + history)

    def commit(self, n):
        self.spans.append(n)
        if len(self.spans) > self.history:
            old = self.spans.pop(self.sink)
            first = self.prefix + sum(self.spans[: self.sink])
            kept = sum(self.spans[self.sink :])
            for cache in self.layers + self.scales:
                self.move_history(cache, first + old, first, kept)
        self.length.fill_(self.prefix + sum(self.spans))

    def snapshot(self):
        return {
            "layers": [cache.detach().clone() for cache in self.layers],
            "scales": [scale.detach().clone() for scale in self.scales],
            "meta": self.meta.detach().clone(),
            "prefix": self.prefix,
            "spans": list(self.spans),
            "rotation": tuple(r.detach().clone() for r in self.rotation),
        }

    def restore(self, state):
        for dest, src in zip(self.layers, state["layers"]):
            dest.copy_(src)
        for dest, src in zip(self.scales, state["scales"]):
            dest.copy_(src)
        self.meta.copy_(state["meta"])
        self.prefix = int(state["prefix"])
        self.spans = list(state["spans"])
        for dest, src in zip(self.rotation, state["rotation"]):
            dest.copy_(src)

    def shift_sinks(self, rope):
        end = self.prefix + sum(self.spans[: self.sink])
        if self.fp8:
            self.meta[1].fill_(self.prefix)
            self.meta[2].fill_(end)
            for dest, src in zip(self.rotation, rope):
                dest.copy_(src)
            return
        for layer in self.layers:
            keys = layer[0, 0, self.prefix : end]
            keys.copy_(apply_rope(keys.float(), rope))

    def _cu_q_for(self, seq_len, device):
        cu_q = self._cu_q_cache.get(seq_len)
        if cu_q is None:
            cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
            self._cu_q_cache[seq_len] = cu_q
        return cu_q

    def blocks(self, hidden, tags, rope, step):
        norm, residual_norm, swiglu = self.dit.fused_w4a8_ops
        m = len(hidden)
        if self.use_varlen:
            cu_q = self._cu_q_for(m, hidden.device)
            torch.add(self.length, m, out=self._cu_k[1:2])
        for idx, (block, cache, mods) in enumerate(zip(self.dit.transformer_blocks, self.layers, self.mods)):
            if (step == 0 and idx in self.skip_first) or (step == 1 and idx in self.skip_second):
                if step == 1 and idx in self.step_residuals:
                    hidden = hidden + self.step_residuals[idx][:m]
                continue
            cache_residual = step == 0 and idx in self.step_residuals
            if cache_residual:
                before = hidden
            if self.probe_rows is not None:
                sample_in = hidden.index_select(0, self.probe_rows).float()
            shift1, scale1, gate1, shift2, scale2, gate2 = mods[step]
            x = norm(hidden, block.norm1.weight, scale1, shift1, tags, block.norm1.eps)
            attn = block.attn
            qkv = attn.to_qkv(x).view(m, 3, attn.heads, attn.head_dim)
            q, k = fused_qk_norm_rope(qkv, attn, rope)
            v = qkv[:, 2]
            bf16 = cache
            if self.fp8:
                bf16 = self.scratch
                live_fp8_kv.expand(cache, self.scales[idx], bf16, self.meta, self.rotation)
                if step == len(self.keys) or (self.reuse_denoise_kv and step == len(self.keys) - 1):
                    live_fp8_kv.pack(k, v, cache, self.scales[idx], self.meta)
                    self._warmed_pack = True
            if self.use_varlen:
                live_fp8_kv.append_bf16(k, v, bf16, self.meta)
                attended = attention_varlen(
                    q,
                    bf16[0, 0],
                    bf16[1, 0],
                    cu_q,
                    self._cu_k,
                    m,
                    self.capacity,
                    softmax_scale=attn.softmax_scale,
                    causal=False,
                )
            else:
                attended = attention_with_kvcache(
                    q[None],
                    bf16[0],
                    bf16[1],
                    k=k[None],
                    v=v[None],
                    cache_seqlens=self.length,
                    softmax_scale=attn.softmax_scale,
                )
            out = attn.to_out[0](attended.reshape(m, attn.inner_dim))
            hidden, x = residual_norm(
                hidden, out, gate1, block.norm2.weight, scale2, shift2, tags, block.norm2.eps
            )
            out = block.ff.net[2](swiglu(block.ff.net[0].proj(x)))
            hidden = fused_gated_add(hidden, out, gate2, tags)
            if step == 0 and idx in self.reuse_ends:
                self.step_residuals[self.reuse_ends[idx]][: len(hidden)].copy_(hidden - before)
            elif cache_residual and not self.reuse_ends:
                self.step_residuals[idx][: len(hidden)].copy_(hidden - before)
            if self.probe_rows is not None:
                diff = hidden.index_select(0, self.probe_rows).float() - sample_in
                if self.compare_residuals is not None and step in (0, 1):
                    self.compare_residuals[step, idx] = diff
                self.probe[step, idx] = (
                    diff.square().sum() / sample_in.square().sum().clamp_min(1.0e-12)
                ).sqrt()
        self._warmed_base = True
        return hidden

    def calibrate_reuse(self, noise, inputs, count, *, max_rows=None):
        """Rank measured changes between steps on the first warmup chunk, before graph capture."""
        assert not self.graphs and not self.skip_second and not self.step_residuals
        rows = inputs[0][1]
        self.probe_rows = rows[:: max(1, len(rows) // 64)][:64]
        self.compare_residuals = {}
        self.generate(noise, inputs[0], False)
        # Preserve the edges and never reuse a block that step zero did not execute.
        candidates = [i for i in range(3, len(self.layers) - 3) if i not in self.skip_first]
        if not 0 < count <= len(candidates):
            raise ValueError(f"Requested {count} reused blocks but only {len(candidates)} are eligible")
        errors = torch.stack(
            [
                (self.compare_residuals[1, i] - self.compare_residuals[0, i]).square().mean().sqrt()
                for i in candidates
            ]
        ).tolist()
        self.probe_rows = self.compare_residuals = None
        self.probe.clear()
        order = sorted(zip(errors, candidates))
        chosen = sorted(i for _, i in order[:count])
        assert len(chosen) == count and all(math.isfinite(e) for e in errors)
        self.skip_second = frozenset(chosen)
        # A contiguous group only needs the change from its input to its output.
        spans = []
        for i in chosen:
            if spans and spans[-1][1] + 1 == i:
                spans[-1][1] = i
            else:
                spans.append([i, i])
        self.reuse_ends = {last: first for first, last in spans}
        capacity = max([max_rows or 0, *(len(t[0]) for t in inputs)])
        self.step_residuals = {
            first: torch.empty((capacity, self.dit.hidden_size), device="cuda", dtype=torch.bfloat16)
            for first, last in spans
        }
        return chosen, dict(
            chunk=0,
            seed=42,
            metric="rms(step1_residual-step0_residual)",
            candidates=candidates,
            selected_count=len(chosen),
            errors={i: e for e, i in order},
            spans=spans,
        )

    def _can_graph_length(self, seq_len):
        if self.graph_lengths is not None and seq_len not in self.graph_lengths:
            return False
        if self.max_graph_lengths is not None and seq_len not in self._graphed_lengths:
            if len(self._graphed_lengths) >= self.max_graph_lengths:
                return False
            self._graphed_lengths.add(seq_len)
        return True

    def forward(self, hidden, tags, rope, step, capture):
        if (
            not self.graph
            or not capture
            or self.probe_rows is not None
            or not self._can_graph_length(len(hidden))
        ):
            return self.blocks(hidden, tags, rope, step)
        key = (len(hidden), step)
        if key not in self.graphs:
            if self.share_graph_inputs:
                inputs = self._shared_graph_inputs.get(len(hidden))
                if inputs is None:
                    inputs = [x.clone() for x in (hidden, tags, *rope)]
                    self._shared_graph_inputs[len(hidden)] = inputs
                else:
                    for dest, src in zip(inputs, (hidden, tags, *rope)):
                        dest.copy_(src)
            else:
                inputs = [x.clone() for x in (hidden, tags, *rope)]
            need_pack = self.fp8 and (
                step == len(self.keys) or (self.reuse_denoise_kv and step == len(self.keys) - 1)
            )
            if not self.share_graph_inputs or not self._warmed_base or (need_pack and not self._warmed_pack):
                self.blocks(inputs[0], inputs[1], inputs[2:], step)
            if self.share_graph_inputs:
                torch.cuda.empty_cache()
                shared_out = self._shared_graph_outputs.get(len(hidden))
                if shared_out is None:
                    shared_out = torch.empty_like(inputs[0])
                    self._shared_graph_outputs[len(hidden)] = shared_out
            else:
                shared_out = None
            if self.use_varlen:
                # Populate static cu_seqlens_q before graph capture so new chunk lengths never H2D-copy inside capture.
                self._cu_q_for(len(hidden), inputs[0].device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self.blocks(inputs[0], inputs[1], inputs[2:], step)
                if shared_out is not None:
                    shared_out.copy_(out)
                    del out
            output = shared_out if shared_out is not None else out
            self.graphs[key] = (graph, inputs, output)
        graph, inputs, output = self.graphs[key]
        for dest, src in zip(inputs, (hidden, tags, *rope)):
            dest.copy_(src)
        graph.replay()
        return output

    def generate(self, video, chunk, clean, *, capture=True):
        template, pos, tags, rope = chunk
        for step, (key, delta) in enumerate(zip(self.keys, self.deltas)):
            hidden = template.clone()
            hidden.index_copy_(0, pos, self.dit.proj_in(patchify_video(video)).bfloat16())
            hidden = self.forward(hidden, tags, rope, step, capture).index_select(0, pos)
            norm = self.dit.norm_out
            idx = norm.key_to_idx[key]
            h = norm.norm(hidden) * (1 + norm.scales[idx]) + norm.shifts[idx]
            pred = unpatchify_video(self.dit.proj_out(h.float()), *video.shape[2:])
            video = video - pred * delta
        if clean:
            hidden = template.clone()
            hidden.index_copy_(0, pos, self.dit.proj_in(patchify_video(video)).bfloat16())
            self.forward(hidden, tags, rope, len(self.keys), capture)
        return video


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    wall_offset = time.time() - started
    set_backend(default_backend_preference())
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    square_only = is_square_only_mode(args.profile, gpu_name=gpu_name)
    sample = prepare_input(args.size, args.sample, force_square=square_only)

    # Low-VRAM P0 config auto-activates on RTX 50-series (352p profiles) and RTX 4090 / <=24 GB (recavsr720).
    opt = load_h3_runtime_opt(profile=args.profile)
    total_mem = torch.cuda.get_device_properties(0).total_memory
    pool_gib = opt.ws_cuda_pool_gib if opt.ws_cuda_pool_gib is not None else 21.5
    try:
        torch.cuda.set_per_process_memory_fraction(min(1.0, pool_gib * 2**30 / total_mem))
    except Exception as exc:
        print(f"[Warn] set_per_process_memory_fraction({pool_gib} GiB) skipped: {exc}", flush=True)
    if os.name == "nt":
        from torch._inductor import config as compiler

        compiler.use_static_cuda_launcher = False
    from elite44l.packed import Packed44
    from turbo_assets import verify_file as verify

    if opt.h3_50series_p0 or opt.h3_nvfp4:
        print(
            f"[H3 low-VRAM P0] enabled for {args.profile} on {torch.cuda.get_device_name()} "
            f"(pool_gib={pool_gib}, h3_nvfp4={opt.h3_nvfp4}, square_only={square_only}, "
            f"live_headroom={opt.h3_live_headroom}, offload_nonstream={opt.offload_nonstream}, "
            f"lazy_inputs={opt.h3_lazy_inputs}, steady_graph_only={opt.h3_steady_graph_only}, "
            f"unpin_prefix_kv={opt.h3_unpin_prefix_kv})",
            flush=True,
        )
    checkpoint = MODEL_ROOT / CHECKPOINT_NAME
    verify(checkpoint, SHA44)
    sr_mode = schedule(args.profile, live=args.publish).get("sr")
    quicksr_path = MODEL_ROOT / QUICKSR_NAME if sr_mode == "quicksr_1.5x" else None
    recavsr_dir = resolve_recavsr_dir(MODEL_ROOT) if sr_mode == "recavsr_720p" else None
    if quicksr_path is not None:
        if not quicksr_path.is_file():
            raise FileNotFoundError(
                f"Missing converted QuickSRNet weights {quicksr_path}. "
                "Run `python run.py assets prepare` to download and convert QuickSRNet_Small_1.5x."
            )
        verify(quicksr_path, SHA_QUICKSR)
    if recavsr_dir is not None and not (recavsr_dir / "transformer.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing ReCaVSR-5B 720p weights at {recavsr_dir}. "
            "Run `python run.py assets prepare --scope upload --profile recavsr720` or set JOI_RECAVSR_DIR."
        )
    elite = Packed44(checkpoint, opt=opt)
    config = dict(elite.config, inference={"seed": 42})
    ar = config["autoregressive"]
    lookahead_tokens = os.getenv("JOI_AUDIO_LOOKAHEAD_TOKENS")
    lookahead_tokens = int(lookahead_tokens) if lookahead_tokens is not None else None
    if lookahead_tokens is not None and not 0 <= lookahead_tokens <= 227:
        raise ValueError("JOI_AUDIO_LOOKAHEAD_TOKENS must be in 0..227")
    lookahead_chunks = ar["audio_lookahead_chunks"] if lookahead_tokens is None else 0
    shape, audio_shape = sample["video_latent_shape"], sample["audio_latent_shape"]
    chunks = ar_chunks(shape[2], audio_shape[2], ar["chunk_size"])
    starts = segment_boundaries(sample["segments"], shape[2], audio_shape[2], ar["chunk_size"])[:-1]
    _, *packs = PackedSequenceBuilder.build_ar_inference(
        sample["segments"][0]["text_tags"],
        shape,
        audio_shape,
        ar["chunk_size"],
        ref_blocks=sample["ref_blocks"],
        audio_lookahead_chunks=lookahead_chunks,
        audio_lookahead_tokens=lookahead_tokens,
    )

    scheduler = FlowMatchScheduler(
        elite.steps, elite.video_shift, final_step_size_scale=elite.final_step_size_scale
    )
    indices = list(range(len(scheduler.timesteps)))
    native = dict(native_width=shape[-1] * 16, native_height=shape[-2] * 16)
    aspect = "square" if shape[-2] == shape[-1] else "portrait" if shape[-2] > shape[-1] else "landscape"

    (height, width), _ = output_dimensions(
        args.profile, aspect, (native["native_height"], native["native_width"])
    )
    fmt = dict(width=width, height=height)
    clean_mode = args.mode
    clean_interval = args.clean_interval
    clean_schedule = set(range(0, len(chunks) - 1, clean_interval))
    skip_first = validated_skip_s0(args.skip_s0, elite) if args.skip_s0 else []
    options = dict(
        decoder="TAEH3",
        mode=args.mode,
        clean_interval=clean_interval,
        clean_chunk_indices=sorted(clean_schedule),
        prompt_start_chunks=starts,
        encode_overlap=True,
        profile=args.profile,
        skip_layers=list(skip_first),
        skip_layers_by_step=[list(skip_first), [], []],
        quantization=getattr(elite, "quantization", "W4A8 ConvRot"),
        seed=42,
        sample=args.sample,
        aspect=aspect,
        square_only=square_only,
        video_shift=elite.video_shift,
        gpu_name=torch.cuda.get_device_name(),
        h3_chunks_per_loop=len(chunks),
        audio_lookahead_chunks=lookahead_chunks,
        audio_lookahead_tokens=lookahead_tokens,
        prompt_segments=len(sample["segments"]),
        history=args.history,
        sink=args.sink,
        steps=len(indices),
        kv="FP8",
        kv_varlen=use_kv_varlen(),
        varlen_backend=varlen_backend_name(),
        graph_dit=True,
        physical_layers=44,
        original_s0=[elite.kept[i] for i in skip_first],
        h3_model="Joi C1-Avatar Turbo",
        cuda_pool_gib=pool_gib,
        **native,
        **fmt,
    )
    if opt.any_enabled():
        options["h3_runtime_opt"] = opt.to_dict()
    if sr_mode == "quicksr_1.5x":
        options["sr"] = "QuickSRNet_Small_1.5x"
        options["sr_scale"] = 1.5
    emit(
        "phase",
        phase="loading",
        backend=get_backend(),
        kvcache_backend=kvcache_backend_name(),
        **options,
    )
    dit = elite.dit
    emit("phase", phase="warming", warmup_total=len(chunks))
    pin_prefix = not opt.h3_unpin_prefix_kv
    prefixes = prepare_prefixes(dit, sample, packs, starts, config, lipsync=True, pin_memory=pin_prefix)
    live_ctx = prefix_context(dit, sample, config, lipsync=True) if args.live_dir else None
    if not args.live_dir:
        del dit.context_embedder, dit.token_refiner
    elif opt.offload_nonstream:
        dit.context_embedder.to("cpu")
        dit.token_refiner.to("cpu")
    counts = [len(p["token_tags"]) - len(p.get("lookahead_audio_indices", ())) for p in packs]
    pack_lens = [len(p["token_tags"]) for p in packs]
    max_pack_rows = max(pack_lens)
    live_headroom = int(opt.h3_live_headroom) if args.live_dir else int(args.live_headroom)
    capacity = (
        max(layers[0][0].shape[2] for layers in prefixes.values())
        + args.history * max(counts)
        + max_pack_rows
    )
    if args.live_dir:
        capacity += live_headroom
    gc.collect()
    torch.cuda.empty_cache()
    if args.sink >= args.history:
        raise ValueError("KV history must contain at least one rolling chunk after the sinks")
    graph_lengths = {Counter(pack_lens).most_common(1)[0][0]} if opt.h3_steady_graph_only else None
    engine = LiveBlocks(
        dit,
        capacity,
        args.history,
        args.sink,
        scheduler,
        indices,
        True,
        True,
        clean_mode,
        skip_first,
        use_clean=bool(clean_schedule),
        reuse_denoise_kv=len(clean_schedule) < len(chunks) - 1,
        graph_lengths=graph_lengths,
        share_graph_inputs=opt.h3_50series_p0,
    )
    if opt.h3_50series_p0:
        # LiveBlocks has copied modulation slices into engine.mods; offload unused adaln_proj tables (-57 MiB).
        for blk in dit.transformer_blocks:
            blk.adaln_proj.to("cpu")
        torch.cuda.empty_cache()
    audio = sample["audio_latents"].cuda().float()
    packed_audio = pack_audio(audio)
    gpu_packs = [to_device(p, "cuda") for p in packs]
    shared_template = (
        torch.empty((max_pack_rows, dit.hidden_size), dtype=torch.bfloat16, device="cuda")
        if opt.h3_lazy_inputs
        else None
    )

    def make_input(j):
        p, count = gpu_packs[j], counts[j]
        audio_slice = chunks[j][1]
        tags = p["token_tags"]
        if shared_template is not None:
            template = shared_template[: len(tags)]
            template.zero_()
        else:
            template = torch.zeros((len(tags), dit.hidden_size), dtype=torch.bfloat16, device="cuda")
        a = pack_audio(audio[:, :, audio_slice])
        if "lookahead_audio_indices" in p:
            a = torch.cat((a, packed_audio[p["lookahead_audio_indices"]]))
        a_pos = torch.cat((p["audio_pos"], torch.arange(count, len(tags), device="cuda")))
        template.index_copy_(0, a_pos, dit.audio_proj_in(a).bfloat16())
        return (
            template,
            p["video_pos"],
            torch.where(tags == 0, tags, tags + ADALN_MODALITIES),
            dit.rope(p["position_ids"]),
        )

    inputs = None if opt.h3_lazy_inputs else [make_input(j) for j in range(len(chunks))]

    def get_input(j):
        return make_input(j) if inputs is None else inputs[j]
    times = [float(p["position_ids"][:, 0].min()) for p in packs]
    sink_rotations = {
        i: dit.rope(torch.tensor([[times[i] - times[args.history], 0.0, 0.0]], device="cuda"))
        for i in range(args.history + 1, len(packs))
        if args.sink
    }

    decoder = TAEH3Decoder(WGT_DIR / "taeh3.safetensors", microbatch=opt.h3_50series_p0)
    options["decoder"] = decoder.name
    options["vae_info"] = decoder.info()
    upscaler = None
    if quicksr_path is not None:
        from avatar.h3.quicksrnet import QuickSRNetUpscaler

        upscaler = QuickSRNetUpscaler(quicksr_path, device="cuda", microbatch=4)
    elif recavsr_dir is not None:
        from avatar.h3.recavsr720 import ReCaVSR720Upscaler

        gc.collect()
        torch.cuda.empty_cache()
        try:
            upscaler = ReCaVSR720Upscaler(recavsr_dir, device="cuda:0")
            upscaler.prepare((height, width))
        except torch.cuda.OutOfMemoryError as exc:
            upscaler = None
            gc.collect()
            torch.cuda.empty_cache()
            raise RuntimeError(
                f"CUDA out of memory while initializing ReCaVSR-5B 720p ({width}x{height}) on "
                f"{options.get('gpu_name')}. Free background GPU VRAM or use `--profile sr528` (540p)."
            ) from exc
        options["sr"] = "ReCaVSR-5B EMA-150 (INT8-ConvRot + Wavelet-EMA)"
        options["sr_scale"] = 2.0
        options["recavsr720_mode"] = resolve_recavsr720_mode(gpu_name=options.get("gpu_name"))
        options["recavsr"] = upscaler.info()
    preferred_codec = resolve_video_codec(args.profile, gpu_name=options.get("gpu_name"))
    gc.collect()
    torch.cuda.empty_cache()
    clock = time.perf_counter
    lap = -1
    muxer = None
    clip = io.BytesIO() if args.save_video else None
    saved_loops = []
    generated = packets = 0
    closed_loop_fps = []
    slept = 0.0
    periods = []
    reports = []
    hashes = []
    clean_calls = denoise_calls = 0
    stage_fields = ("prefix_ms", "denoise_ms", "kv_commit_ms", "vae_ms", "sr_ms", "download_ms")
    stage_ms = dict.fromkeys(stage_fields, 0.0)
    waveform = sample["input_audio"].float().contiguous()

    def event():
        stamp = torch.cuda.Event(enable_timing=True)
        stamp.record()
        return stamp

    next_loop_prefix = None

    def poll_live(i):
        """Apply audio patches and prompt segments dropped into --live-dir between chunks."""
        nonlocal packed_audio, next_loop_prefix
        if not args.live_dir:
            return
        directory = Path(args.live_dir)
        if not directory.is_dir():
            return
        if i == 0 and next_loop_prefix is not None:
            prefixes.clear()
            prefixes[0], next_loop_prefix = next_loop_prefix, None
        changed = False
        for path in sorted(directory.glob("audio_*.pt")):
            patch = torch.load(path, map_location="cpu", weights_only=True)
            path.unlink()
            start = int(patch.get("start", 0))
            sample_start = patch["sample_start"]
            pcm = patch["waveform"]
            length = min(pcm.shape[-1], waveform.shape[-1] - sample_start)
            if length > 0:
                waveform[:, sample_start : sample_start + length] = pcm[:, :length]
            latents = patch["latents"].to(audio.device, audio.dtype)
            count = max(0, min(latents.shape[-1], audio.shape[-1] - start))
            if count:
                audio[:, :, start : start + count] = latents[..., :count]
                changed = True
        if changed:
            packed_audio = pack_audio(audio)
            if inputs is not None:
                for j in range(len(chunks)):
                    inputs[j] = make_input(j)
        for path in sorted(directory.glob("seg_*.pt")):
            segment = torch.load(path, map_location="cpu", weights_only=True)
            path.unlink()
            start = max(i, int(segment.get("start", i)))
            try:
                if (
                    len(segment["text_tags"])
                    > max(len(s["text_tags"]) for s in sample["segments"]) + live_headroom
                ):
                    raise ValueError("New prompt exceeds reserved KV capacity")
                if opt.offload_nonstream:
                    dit.context_embedder.to("cuda")
                    dit.token_refiner.to("cuda")
                if opt.h3_50series_p0:
                    for blk in dit.transformer_blocks:
                        blk.adaln_proj.to("cuda")
                try:
                    update = build_segment_prefix(
                        dit, sample, packs, config, segment, start, live_ctx, pin_memory=pin_prefix
                    )
                    # Retain the new prompt when the clip loops. Rebase positions for long clips.
                    next_loop_prefix = (
                        update
                        if start <= live_ctx["distance"]
                        else build_segment_prefix(
                            dit, sample, packs, config, segment, 0, live_ctx, pin_memory=pin_prefix
                        )
                    )
                finally:
                    if opt.offload_nonstream:
                        dit.context_embedder.to("cpu")
                        dit.token_refiner.to("cpu")
                    if opt.h3_50series_p0:
                        for blk in dit.transformer_blocks:
                            blk.adaln_proj.to("cpu")
                    if opt.offload_nonstream or opt.h3_50series_p0:
                        torch.cuda.empty_cache()
                prefixes.clear()
                prefixes[start] = update
                print("live segment applied at chunk", start, flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("live segment skipped: CUDA out of memory", flush=True)
            except Exception as exc:  # keep the stream alive on a bad segment file
                print("live segment skipped:", type(exc).__name__, exc, flush=True)

    def generate_block(i):
        poll_live(i)
        vs = chunks[i][0]
        data = get_input(i)
        final = i == len(chunks) - 1
        clean = i in clean_schedule
        stamp = [event()]
        if i in prefixes:
            engine.set_prefix(prefixes[i], reset=i == 0)
        if i in sink_rotations:
            engine.shift_sinks(sink_rotations[i])
        stamp.append(event())
        latent = engine.generate(noise[:, :, vs], data, clean)
        stamp.append(event())
        if not final:
            engine.commit(counts[i])
        stamp.append(event())
        return latent, clean, stamp

    try:
        while args.cycles == 0 or lap < args.cycles:
            lap += 1
            if lap == 1:
                torch.cuda.empty_cache()
                muxer = StreamMuxer(**fmt, publish=args.publish, output=clip, codec=preferred_codec)
                options["video_codec"] = muxer.video_codec
                origin = last = clock()
                closed_at = origin
                emit(
                    "phase",
                    phase="streaming",
                    warmup_seconds=round(origin - started, 2),
                    graphs=len(engine.graphs),
                    **options,
                )
            elif lap >= 2 and clip is not None:
                clip = io.BytesIO()
                muxer = StreamMuxer(**fmt, publish=False, output=clip, codec=preferred_codec)

            seed = 42
            noise = torch.randn(
                shape, dtype=torch.float32, generator=torch.Generator().manual_seed(seed)
            ).cuda()
            if lap == 0 and args.elite_reuse:
                engine.set_prefix(prefixes[0], reset=True)
                cal_inputs = [get_input(0)] if inputs is None else inputs
                chosen, meta = engine.calibrate_reuse(
                    noise[:, :, chunks[0][0]], cal_inputs, args.elite_reuse, max_rows=max_pack_rows
                )
                options["skip_layers_by_step"][1] = chosen
                options["original_s1"] = [elite.kept[i] for i in chosen]
                options.update(
                    reuse_step0_residual=True, elite_reuse=args.elite_reuse, reuse_calibration=meta
                )
                print("44L step 1 reuse", chosen, meta["spans"], flush=True)
            first = 0
            prefetched = None
            decoder.reset()
            if upscaler is not None and getattr(upscaler, "is_streaming", False):
                upscaler.reset()

            pace = args.publish
            if lap == 1:
                pace_origin = origin
            for i in range(len(chunks)):
                final = i + 1 == len(chunks)
                v, clean, stamp = prefetched if prefetched is not None else generate_block(i)
                prefetched = None
                if lap:
                    clean_calls += int(clean)
                    denoise_calls += len(indices)
                if lap == 0 and opt.h3_50series_p0:
                    torch.cuda.empty_cache()
                video = decoder.push(v, final)
                stamp.append(event())
                if upscaler is not None and getattr(upscaler, "is_streaming", False):
                    gpu_rgb = upscaler.push_gpu_u8(video, final=final)
                    stamp.append(event())
                    rgb = gpu_rgb.cpu().numpy() if gpu_rgb is not None else None
                    del gpu_rgb
                    stamp.append(event())
                else:
                    if upscaler is not None and video is not None:
                        video = upscaler(video)
                    stamp.append(event())
                    rgb = format_video(video) if video is not None else None
                    stamp.append(event())
                del video
                if lap == 0:
                    torch.cuda.synchronize()
                    emit("warmup", warmup_done=i + 1)
                    if rgb is not None and (not torch.isfinite(v).all().item() or rgb.std() < 1.0):
                        raise RuntimeError("Invalid generated image during warmup.")
                    if rgb is not None:
                        first += len(rgb)
                    continue
                stamp[-1].synchronize()
                for field, start, end in zip(stage_fields, stamp, stamp[1:]):
                    stage_ms[field] += start.elapsed_time(end)
                if rgb is None:
                    continue
                pause = 0.0
                if not pace and not final:
                    prefetched = generate_block(i + 1)
                enc_start = clock()
                muxer.encode(rgb, waveform, first)
                encode_ms = (clock() - enc_start) * 1000
                if pace:
                    # Emit the fragment before pacing so live edits drop into the very next chunk.
                    delay = pace_origin + (generated + len(rgb)) / FPS - clock()
                    if delay > 0:
                        before = clock()
                        time.sleep(delay)
                        pause = clock() - before
                        slept += pause
                if not args.publish and first == 0:
                    hashes.append(hashlib.sha256(rgb[0].tobytes()).hexdigest())
                first += len(rgb)
                generated += len(rgb)
                packets += 1
                now = clock()
                elapsed = now - origin
                work = now - last - pause
                if len(periods) >= 240:
                    periods.pop(0)
                periods.append((len(rgb), work))
                reading = dict(
                    index=packets,
                    frames=len(rgb),
                    fps=round(len(rgb) / work, 2),
                    seconds=round(work, 4),
                    generated_frames=generated,
                    loop=lap,
                    seed=seed,
                    segment=1 + sum(i >= start for start in starts[1:]),
                    average_fps=round(generated / (elapsed - slept), 2),
                    wall_fps=round(generated / elapsed, 2),
                    elapsed=round(elapsed, 3),
                    dit_ms=round(sum(stage_ms[k] for k in stage_fields[:3]), 2),
                    render_ms=round(sum(stage_ms[k] for k in stage_fields[3:]), 2),
                    encode_ms=round(encode_ms, 2),
                    **{k: round(v, 3) for k, v in stage_ms.items()},
                )
                emit("chunk", **reading)
                if not args.publish:
                    reports.append({"time": wall_offset + now, **reading})
                stage_ms = dict.fromkeys(stage_fields, 0.0)
                last = clock()
            if lap and first != sum(PackedSequenceBuilder.FRAME_PER_TOKEN[i % 5] for i in range(shape[2])):
                raise RuntimeError("Stream decoder frame count differs from H3 input clock.")
            if lap >= 1 and clip is not None:
                muxer.close()
                muxer = None
                saved_loops.append((lap, first, seed, clip))
                now_closed = clock()
                closed_loop_fps.append(round(first / (now_closed - closed_at), 3))
                closed_at = now_closed
        result = dict(
            frames=generated,
            cycles=lap,
            fps=round(generated / (clock() - origin - slept), 2),
            median_chunk_ms=round(1000 * statistics.median(s for _, s in periods), 1),
            warmup_seconds=round(origin - started, 2),
            denoise_calls=denoise_calls,
            clean_calls=clean_calls,
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            graphs=len(engine.graphs),
            **options,
        )
        if saved_loops:
            args.save_video.parent.mkdir(parents=True, exist_ok=True)
            videos = []
            for number, clip_frames, clip_seed, encoded in saved_loops:
                dest = args.save_video
                if number != 1:
                    suffix = f"cycle{number}"
                    dest = dest.with_name(f"{dest.stem}-{suffix}.mp4")
                temporary = dest.with_suffix(".partial.mp4")
                temporary.write_bytes(encoded.getbuffer())
                temporary.replace(dest)
                videos.append(
                    dict(video=dest.name, video_frames=clip_frames, video_seed=clip_seed, video_loop=number)
                )
            result.update(**videos[0], saved_videos=videos)
        if not args.publish:
            active = [r for r in args.sampler.readings if r[0] >= origin]
            result.update(
                gpu_peak_mib=max((r[1] for r in args.sampler.readings), default=None),
                gpu_mean_util=round(statistics.mean(r[2] for r in active), 1) if active else None,
                gpu_max_util=max((r[2] for r in active), default=None),
                gpu_samples=len(active),
            )
            for field in ("dit_ms", "render_ms", "encode_ms", *stage_fields):
                result[field] = round(sum(r[field] for r in reports) * 17 / generated, 2)
            result.update(
                measurement="offline_encoded",
                started_at=wall_offset + started,
                streaming_at=wall_offset + origin,
                measured_at=wall_offset + clock(),
                published=False,
                sample_laps=list(range(1, lap + 1)),
                uncapped_loops=lap,
                gpu_trace=[
                    {"time": wall_offset + t, "used": m, "utilization": u}
                    for t, m, u in args.sampler.readings
                ],
                per_loop_fps=[
                    round(
                        sum(r["frames"] for r in reports if r["loop"] == n)
                        / sum(r["seconds"] for r in reports if r["loop"] == n),
                        3,
                    )
                    for n in range(1, lap + 1)
                ],
            )
            if len(closed_loop_fps) == lap:
                result["packet_loop_fps"] = result["per_loop_fps"]
                result["per_loop_fps"] = closed_loop_fps
                result["loop_timing"] = "offline including encoder drain and MP4 close, excluding disk writes"
            tmp = args.report.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(dict(**result, first_frame_sha256=hashes, chunks=reports), indent=2),
                encoding="utf-8",
            )
            tmp.replace(args.report)
        emit("benchmark", **result)
    except torch.cuda.OutOfMemoryError as exc:
        peak_mib = round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        msg = (
            f"CUDA out of memory during {args.profile} inference ({width}x{height}, peak_allocated={peak_mib} MiB). "
            "Close other GPU workloads to free VRAM or switch to `--profile sr528` (540p)."
        )
        emit("phase", phase="error", error="cuda_oom", message=msg)
        raise RuntimeError(msg) from exc
    finally:
        if muxer:
            try:
                muxer.close()
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default=None)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save-video", type=Path)
    parser.add_argument("--cycles", type=int, default=1, choices=(0, 1, 2, 3))
    parser.add_argument("--live-dir", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"sample-[0-9]{8}\.pt", args.sample):
        parser.error("Invalid sample name")
    args.publish = args.live_dir is not None
    if (
        args.cycles not in (0, 1, 2, 3)
        or args.publish != (args.cycles == 0)
        or args.publish == bool(args.save_video)
    ):
        parser.error("Use --live-dir with --cycles 0 or --save-video with a positive cycle count")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    args.profile = resolve_profile(args.profile, gpu_name=gpu_name)
    config = schedule(args.profile, live=args.publish, gpu_name=gpu_name)
    args.size, args.history, args.sink = config["size"], config["history"], config["sink"]
    args.clean_interval, args.elite_reuse = config["clean"], config["reuse"]
    args.skip_s0 = config["skip_s0"]
    args.mode = "c1" if args.clean_interval > 1 else "c0"
    args.live_headroom = 512
    args.sampler = BenchmarkGPU() if not args.publish else None
    try:
        run(args)
    finally:
        if args.sampler:
            args.sampler.close()


if __name__ == "__main__":
    main()
