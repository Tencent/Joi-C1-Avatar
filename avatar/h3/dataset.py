# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
"""Audiovisual preprocessing for MiniMax-H3."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError


FPS = 24
AUDIO_SAMPLE_RATE = 32_000
AUDIO_CHANNELS = 2
FRAME_FACTOR = 17
FRAME_REMAINDER = 5
ALIGNMENT = 32
KEYFRAME_CONDITIONS = {
    "first": {"first_frame": 0},
    "last": {"last_frame": -1},
    "first_last": {"first_frame": 0, "last_frame": -1},
}


class DataError(ValueError):
    pass


@contextmanager
def media_decode_errors(kind: str, path: str | Path) -> Iterator[None]:
    """Report PyAV and I/O failures as invalid media data."""
    try:
        yield
    # PyAV's MemoryError is also an FFmpegError; do not classify OOM as bad data.
    except MemoryError:
        raise
    except (av.FFmpegError, OSError) as exc:
        raise DataError(f"cannot decode {kind} {path}: {exc}") from exc


@dataclass(frozen=True)
class ResolutionChoice:
    height: int
    width: int
    resize_height: int
    resize_width: int
    crop_top: int = 0
    crop_left: int = 0


def choose_bucket(source_height: int, source_width: int, buckets: Sequence[Sequence[int]]) -> int:
    aspect = source_width / source_height
    # Equal distances keep the YAML order.
    return min(range(len(buckets)), key=lambda i: abs(math.log(aspect / (buckets[i][1] / buckets[i][0]))))


def cover_transform(source_height: int, source_width: int, target_height: int, target_width: int) -> ResolutionChoice:
    scale = max(target_height / source_height, target_width / source_width)
    resize_h = max(target_height, int(math.ceil(source_height * scale)))
    resize_w = max(target_width, int(math.ceil(source_width * scale)))
    return ResolutionChoice(
        height=target_height,
        width=target_width,
        resize_height=resize_h,
        resize_width=resize_w,
        crop_top=(resize_h - target_height) // 2,
        crop_left=(resize_w - target_width) // 2,
    )


def dynamic_resolution(source_height: int, source_width: int, max_pixels: int) -> ResolutionChoice:
    if source_height < ALIGNMENT or source_width < ALIGNMENT:
        raise DataError(f"dynamic input must be at least {ALIGNMENT} pixels on each axis")
    scale = min(1.0, math.sqrt(max_pixels / (source_height * source_width)))
    max_height = math.floor(source_height * scale / ALIGNMENT) * ALIGNMENT
    max_width = math.floor(source_width * scale / ALIGNMENT) * ALIGNMENT
    if max_height <= 0 or max_width <= 0:
        raise DataError("max_pixels is too small for a 32-aligned resolution")
    aspect = source_width / source_height
    candidates: set[tuple[int, int]] = {(max_height, max_width)}

    def aligned_neighbors(value: float, maximum: int) -> list[int]:
        lower = int(math.floor(value / ALIGNMENT)) * ALIGNMENT
        upper = lower + ALIGNMENT
        return [item for item in (lower, upper) if ALIGNMENT <= item <= maximum]

    for width in aligned_neighbors(max_height * aspect, max_width):
        candidates.add((max_height, width))
    for height in aligned_neighbors(max_width / aspect, max_height):
        candidates.add((height, max_width))
    candidates = {(height, width) for height, width in candidates if height * width <= max_pixels}
    # Equal aspect errors prefer the larger canvas.
    height, width = min(
        candidates, key=lambda item: (abs(math.log((item[1] / item[0]) / aspect)), -(item[0] * item[1]))
    )
    return cover_transform(source_height, source_width, height, width)


def reference_resolution(
    source_height: int, source_width: int, short_edge: int, *, max_pixels: int | None = None
) -> ResolutionChoice:
    scale = short_edge / min(source_height, source_width)
    if max_pixels is not None:
        scale = min(scale, math.sqrt(max_pixels / (source_height * source_width)))

    def nearest_aligned(value: float) -> int:
        return max(ALIGNMENT, int(round(value / ALIGNMENT)) * ALIGNMENT)

    height = nearest_aligned(source_height * scale)
    width = nearest_aligned(source_width * scale)
    return ResolutionChoice(height=height, width=width, resize_height=height, resize_width=width)


def square_center_crop_resolution(
    source_height: int, source_width: int, target_size: int
) -> ResolutionChoice:
    """Resize the image short edge to ``target_size`` and center-crop the middle square.

    Used by RTX 4090 default ``recavsr720`` square-only mode (``target_size=352`` -> ``352x352``
    H3 input -> ``720x720`` ReCaVSR-5B output).
    """
    if source_height <= 0 or source_width <= 0:
        raise DataError(f"invalid source image dimensions: {source_width}x{source_height}")
    if target_size < ALIGNMENT or target_size % ALIGNMENT != 0:
        raise DataError(
            f"square target_size must be a positive multiple of {ALIGNMENT}, got {target_size}"
        )
    return cover_transform(source_height, source_width, target_size, target_size)


def resolve_resolution(source_height: int, source_width: int, config: Mapping[str, Any]) -> ResolutionChoice:
    if config["mode"] == "dynamic":
        return dynamic_resolution(source_height, source_width, config["max_pixels"])
    buckets = config["buckets"]
    height, width = buckets[choose_bucket(source_height, source_width, buckets)]
    return cover_transform(source_height, source_width, height, width)


def apply_resolution(
    frames: Sequence[Image.Image], choice: ResolutionChoice, *, resample=Image.Resampling.BICUBIC
) -> list[Image.Image]:
    """Apply exactly one resize/crop transform to all frames."""
    out = [frame.resize((choice.resize_width, choice.resize_height), resample) for frame in frames]
    if choice.resize_height == choice.height and choice.resize_width == choice.width:
        return out
    box = (choice.crop_left, choice.crop_top, choice.crop_left + choice.width, choice.crop_top + choice.height)
    return [frame.crop(box) for frame in out]


def frames_to_tensor(frames: Sequence[Image.Image]) -> torch.Tensor:
    array = np.stack([np.asarray(frame) for frame in frames])
    return torch.from_numpy(array).permute(3, 0, 1, 2).unsqueeze(0).contiguous().float().div_(255.0)


def align_frames_down(available_24fps_frames: int, max_frames: int) -> int:
    """Cap at max_frames, then round down to the VAE's 17n+5 frames."""
    capped = min(available_24fps_frames, max_frames)
    if capped < FRAME_REMAINDER:
        raise DataError(f"video has {capped} frames at {FPS} fps; at least {FRAME_REMAINDER} are required")
    return FRAME_REMAINDER + FRAME_FACTOR * ((capped - FRAME_REMAINDER) // FRAME_FACTOR)


def align_frames_up(frames: int) -> int:
    """Generation may request any length. Round it up to the VAE's 17n+5 frames."""
    return FRAME_REMAINDER + FRAME_FACTOR * math.ceil((frames - FRAME_REMAINDER) / FRAME_FACTOR)


def resample_frame_indices(timestamps: Sequence[float], max_frames: int, fps: int = FPS) -> list[int]:
    """Map a regular target clock to nearest decoded timestamps.

    The result may repeat an index when the source rate is lower than 24 fps;
    the later 17n+5 trimming itself never pads or repeats frames.
    """
    if not timestamps:
        return []
    start = timestamps[0]
    relative = [timestamp - start for timestamp in timestamps]
    if len(relative) == 1:
        duration = 1.0 / fps
    else:
        deltas = [b - a for a, b in zip(relative[:-1], relative[1:]) if b > a]
        tail = sorted(deltas)[len(deltas) // 2] if deltas else 1.0 / fps
        duration = relative[-1] + tail
    count = min(math.floor(duration * fps + 0.5), max_frames)
    indices: list[int] = []
    cursor = 0
    for i in range(count):
        target = i / fps
        while cursor + 1 < len(relative) and abs(relative[cursor + 1] - target) < abs(relative[cursor] - target):
            cursor += 1
        indices.append(cursor)
    return indices


def orient_image(image: Image.Image) -> Image.Image:
    """Return RGB pixels in an image's EXIF-defined display orientation."""
    return ImageOps.exif_transpose(image).convert("RGB")


def load_image(path: str | Path) -> Image.Image:
    """Load an RGB image in its EXIF-defined display orientation."""
    try:
        with Image.open(path) as image:
            return orient_image(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DataError(f"cannot decode image {path}: {exc}") from exc


def rotate_frames(frames: Sequence[Image.Image], rotation: float) -> list[Image.Image]:
    """Apply PyAV's counterclockwise display-matrix rotation like ffmpeg."""
    turns = round(rotation / 90) % 4
    if not turns:
        return list(frames)
    operation = {1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}[turns]
    return [frame.transpose(operation) for frame in frames]


def frame_time(frame: Any, fallback_time_base: Any = None) -> float | None:
    """Return a frame timestamp in seconds."""
    stamp = frame.time
    if stamp is None:
        time_base = frame.time_base or fallback_time_base
        if frame.pts is not None and time_base is not None:
            stamp = frame.pts * time_base
    return None if stamp is None else float(stamp)


def decode_video(path: str | Path, max_frames: int, *, align_frames: bool = True) -> tuple[list[Image.Image], float]:
    """Decode onto the 24 fps clock, optionally snapping down to ``17n+5`` frames."""
    with media_decode_errors("video", path), av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise DataError(f"video stream not found in {path}")
        decoded: list[Image.Image] = []
        timestamps: list[float] = []
        rotation = 0.0
        fallback_rate = float(stream.average_rate) if stream.average_rate else FPS
        for index, frame in enumerate(container.decode(stream)):
            rotation = float(frame.rotation or 0)
            stamp = frame_time(frame, stream.time_base)
            if stamp is None:
                stamp = index / fallback_rate
            decoded.append(frame.to_image().convert("RGB"))
            timestamps.append(stamp)
            # One source frame beyond the target horizon is enough for nearest sampling.
            if timestamps[-1] - timestamps[0] > (max_frames - 1) / FPS:
                break
        decoded = rotate_frames(decoded, rotation)
        indices = resample_frame_indices(timestamps, max_frames=max_frames)
        if not indices:
            raise DataError(f"video {path} yielded no frames on the {FPS} fps clock")
        count = align_frames_down(len(indices), max_frames) if align_frames else len(indices)
        return [decoded[index] for index in indices[:count]], timestamps[0]


def decode_audio(
    path: str | Path, *, max_frames: int, required: bool, timeline_start: float | None = None
) -> torch.Tensor | None:
    """Decode stereo/32 kHz audio until the target video duration.

    ``timeline_start`` aligns embedded audio to the first video frame. Earlier
    samples are cropped; later starts and gaps are zero-filled.
    """
    with media_decode_errors("audio", path), av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            if required:
                raise DataError(f"explicit audio has no readable audio stream: {path}")
            return None
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_SAMPLE_RATE)
        chunks: list[tuple[float | None, torch.Tensor]] = []
        origin = timeline_start
        next_time: float | None = None
        length = round(max_frames / FPS * AUDIO_SAMPLE_RATE)

        def append_frames(frames: list[Any]) -> None:
            nonlocal next_time
            for output in frames:
                tensor = torch.from_numpy(output.to_ndarray())
                # Resampled PTS use the output clock, not the source stream's time base.
                stamp = frame_time(output, 1 / AUDIO_SAMPLE_RATE)
                if stamp is None:
                    stamp = next_time
                chunks.append((stamp, tensor))
                if stamp is not None:
                    next_time = stamp + tensor.shape[-1] / AUDIO_SAMPLE_RATE

        for index, frame in enumerate(container.decode(stream)):
            if index == 0:
                next_time = frame_time(frame, stream.time_base)
                if origin is None:
                    origin = next_time
            append_frames(resampler.resample(frame))
            if origin is None and chunks:
                origin = chunks[0][0]
            if origin is not None and next_time is not None and next_time - origin >= length / AUDIO_SAMPLE_RATE:
                break
        append_frames(resampler.resample(None))
        if not chunks or not any(tensor.shape[-1] for _, tensor in chunks):
            raise DataError(f"audio yielded no samples: {path}")
        if origin is None:
            origin = next((stamp for stamp, _ in chunks if stamp is not None), None)

        aligned: list[torch.Tensor] = []
        cursor = 0
        for stamp, tensor in chunks:
            start = cursor if stamp is None or origin is None else round((stamp - origin) * AUDIO_SAMPLE_RATE)
            if start + tensor.shape[-1] <= 0:
                continue
            if start < 0:
                tensor = tensor[:, -start:]
                start = 0
            if start < cursor:
                tensor = tensor[:, cursor - start :]
                start = cursor
            if start > cursor:
                aligned.append(torch.zeros(AUDIO_CHANNELS, start - cursor, dtype=tensor.dtype))
                cursor = start
            if tensor.shape[-1]:
                aligned.append(tensor)
                cursor += tensor.shape[-1]
        if not aligned:
            return torch.zeros(AUDIO_CHANNELS, 0, dtype=torch.float32)
        return torch.cat(aligned, dim=-1)


def fit_audio_duration(waveform: torch.Tensor | None, frames: int, *, pad_short: bool = True) -> torch.Tensor:
    """Limit audio to a video duration and optionally pad short audio."""
    length = round(frames / FPS * AUDIO_SAMPLE_RATE)
    if waveform is None:
        return torch.zeros(AUDIO_CHANNELS, length, dtype=torch.float32)
    waveform = waveform.float()[:, :length]
    if not pad_short or waveform.shape[-1] == length:
        return waveform.contiguous()
    return F.pad(waveform, (0, length - waveform.shape[-1]))
