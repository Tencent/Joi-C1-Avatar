# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 conditioning and scheduling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from .dataset import (
    AUDIO_SAMPLE_RATE,
    FPS,
    FRAME_FACTOR,
    FRAME_REMAINDER,
    KEYFRAME_CONDITIONS,
    DataError,
    align_frames_up,
    apply_resolution,
    cover_transform,
    decode_audio,
    decode_video,
    fit_audio_duration,
    frames_to_tensor,
    load_image,
    reference_resolution,
    resolve_resolution,
)
from .model import (
    PackedSequenceBuilder,
    ar_chunks,
    pack_audio,
    patchify_video,
)
from .text_encoder import (
    MiniMaxH3TextEncoder,
    Qwen3VLProcessor,
    is_text_encoder_weight,
    multimodal_token_type_ids,
    presentation_fl2va,
    presentation_ref2va,
    presentation_t2va,
    sample_qwen_video_frames,
)
from .utils import empty_weights, load_safetensors
from .vae import AUDIO_HOP_LENGTH, MiniMaxH3AudioVAE, MiniMaxH3VideoVAE


class FlowMatchScheduler:
    def __init__(self, num_steps: int, shift: float, *, final_step_size_scale: float = 1.0):
        if final_step_size_scale == 1.0:
            base = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)[:-1]
        else:
            base = 1.0 - torch.arange(num_steps, dtype=torch.float32) / (num_steps - 1.0 + final_step_size_scale)
        self.sigmas = shift * base / (1.0 + (shift - 1.0) * base)
        self.timesteps = self.sigmas * 1000.0

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor, index: int) -> torch.Tensor:
        sigma = self.sigmas[index].to(clean.device, clean.dtype)
        return (1.0 - sigma) * clean + sigma * noise

    def step(self, sample: torch.Tensor, velocity: torch.Tensor, index: int) -> torch.Tensor:
        sigma = self.sigmas[index].to(sample.device, sample.dtype)
        next_sigma = (
            self.sigmas[index + 1].to(sample.device, sample.dtype)
            if index + 1 < len(self.sigmas)
            else sample.new_zeros(())
        )
        return sample + velocity * (next_sigma - sigma)


class CleanScheduler(FlowMatchScheduler):
    """Zero noise at every step, so a clean condition such as driving audio stays fixed."""

    def __init__(self, num_steps: int):
        self.sigmas = self.timesteps = torch.zeros(num_steps)

    def step(self, sample: torch.Tensor, velocity: torch.Tensor, index: int) -> torch.Tensor:
        return sample


def segment_boundaries(
    segments: Sequence[Mapping[str, Any]], video_t: int, audio_t: int, chunk_size: int
) -> list[int]:
    """First AR chunk of each segment, then the chunk count. A segment starts at the chunk nearest to its start."""
    chunks = ar_chunks(video_t, audio_t, chunk_size)
    times = [min(PackedSequenceBuilder.temporal_span(video.start), audio.start) / 40 for video, audio in chunks]
    starts = [min(range(len(chunks)), key=lambda i: abs(times[i] - segment["start"])) for segment in segments[1:]]
    boundaries = [0, *starts, len(chunks)]
    if any(stop <= start for start, stop in zip(boundaries, boundaries[1:])):
        raise DataError("each segment must contain at least one AR chunk; increase its duration or reduce chunk_size")
    return boundaries


def model_path(config, name):
    return Path(config["model"]["root"]) / config["model"][name]


def load_component(cls, path: Path, *, key_filter=None, **kwargs):
    # Checkpoints do not store derived RoPE buffers. Keep buffers real while
    # parameters start on meta (thread-locally), so moving the loaded module is safe.
    with empty_weights(include_buffers=False), torch.device("cpu"):
        module = cls(**kwargs)
    state = load_safetensors(path, key_filter)
    module.load_state_dict(state, assign=True)
    return module


def component_config(path: Path) -> dict[str, Any]:
    if path.is_file():
        return {}
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return {key: value for key, value in config.items() if not key.startswith("_")}


class MiniMaxH3Pipeline:
    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        self.text_encoder = self.processor = self.video_vae = self.audio_vae = self.dit = None
        self.background_stabilizer = None
        self.cache_models_resident = False

    def load_processor(self) -> None:
        if self.processor is None:
            self.processor = Qwen3VLProcessor(model_path(self.config, "processor"))

    def load_prompt_encoder(self) -> None:
        self.load_processor()
        if self.text_encoder is None:
            self.text_encoder = load_component(
                MiniMaxH3TextEncoder, model_path(self.config, "text_encoder"), key_filter=is_text_encoder_weight
            )
            self.text_encoder.eval()

    def load_video_vae(self) -> None:
        if self.video_vae is None:
            path = model_path(self.config, "video_vae")
            self.video_vae = load_component(MiniMaxH3VideoVAE, path, **component_config(path))
            self.video_vae.eval()

    def load_audio_vae(self) -> None:
        if self.audio_vae is None:
            path = model_path(self.config, "audio_vae")
            self.audio_vae = load_component(MiniMaxH3AudioVAE, path, **component_config(path))
            self.audio_vae.eval()

    def load_cache_models(self) -> None:
        """Load all cache-time encoders and keep them resident on the pipeline device."""
        if self.cache_models_resident:
            return
        self.load_prompt_encoder()
        self.load_video_vae()
        self.load_audio_vae()
        self.text_encoder.to(device=self.device, dtype=self.dtype)
        self.video_vae.to(device=self.device, dtype=torch.float32)
        self.audio_vae.to(device=self.device, dtype=torch.float32)
        self.cache_models_resident = True

    def unload_cache_models(self) -> None:
        """Offload all cache-time encoders together after the cache stage."""
        self.cache_models_resident = False
        for module in (self.text_encoder, self.video_vae, self.audio_vae):
            if module is not None:
                module.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_video(self, tensor: torch.Tensor, tiling: Mapping[str, Any]) -> torch.Tensor:
        self.load_video_vae()
        if not self.cache_models_resident:
            self.video_vae.to(device=self.device, dtype=torch.float32)
        tensor = tensor.to(self.device)
        result = self.video_vae.encode_video(
            tensor, tile_size=tiling["tile_size"], tile_overlap=tiling["tile_overlap"]
        ).cpu()
        if not self.cache_models_resident:
            self.video_vae.to("cpu")
        del tensor
        if self.device.type == "cuda" and not self.cache_models_resident:
            torch.cuda.empty_cache()
        return result

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        self.load_audio_vae()
        if not self.cache_models_resident:
            self.audio_vae.to(device=self.device, dtype=torch.float32)
        result = self.audio_vae.encode_audio(waveform.to(self.device)).cpu()
        if not self.cache_models_resident:
            self.audio_vae.to("cpu")
        if self.device.type == "cuda" and not self.cache_models_resident:
            torch.cuda.empty_cache()
        return result

    def prepare_prompt(
        self, prompt: str, *, keyframes=None, references=None
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        self.load_processor()
        tokenizer = self.processor.tokenizer
        pixel_values = image_grid = video_values = video_grid = None
        if references is not None:
            counters = {"image": 0, "audio": 0, "video": 0}
            images, videos, timestamps, labels = [], [], [], []
            for kind, frames, _ in references:
                if kind == "image":
                    counters["image"] += 1
                    labels.append(("image", counters["image"]))
                    images.append(frames[0])
                elif kind == "audio":
                    counters["audio"] += 1
                    labels.append(("audio", counters["audio"]))
                else:
                    if kind == "video_audio":
                        counters["audio"] += 1
                        labels.append(("audio", counters["audio"]))
                    counters["video"] += 1
                    labels.append(("video", counters["video"]))
                    sampled, stamps = sample_qwen_video_frames(frames)
                    videos.append(np.stack([np.asarray(frame) for frame in sampled]))
                    timestamps.append(stamps)
            image_counts, video_counts, video_stamps = [], [], []
            if images:
                pixel_values, image_grid, image_counts = self.processor.images(images)
            if videos:
                video_values, video_grid, video_counts = self.processor.videos(videos)
                video_stamps = timestamps
            ids, tags = presentation_ref2va(tokenizer, prompt, labels, image_counts, video_counts, video_stamps)
        elif keyframes:
            pixel_values, image_grid, counts = self.processor.images(keyframes)
            ids, tags = presentation_fl2va(tokenizer, prompt, counts)
        else:
            ids, tags = presentation_t2va(tokenizer, prompt)
        ids = ids.unsqueeze(0)
        kwargs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": multimodal_token_type_ids(ids),
        }
        if pixel_values is not None:
            kwargs.update(
                pixel_values=pixel_values,
                image_grid_thw=image_grid,
            )
        if video_values is not None:
            kwargs.update(
                pixel_values_videos=video_values,
                video_grid_thw=video_grid,
            )
        return kwargs, tags

    @torch.no_grad()
    def encode_prompt_inputs(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self.load_prompt_encoder()
        language = self.text_encoder.model.language_model
        language.stream_layers = self.config["cache"].get("stream_text_layers", False)
        if language.stream_layers:
            self.text_encoder.model.visual.to(self.device, self.dtype)
            language.embed_tokens.to(self.device, self.dtype)
            language.rotary_emb.to(self.device)
        elif not self.cache_models_resident:
            self.text_encoder.to(self.device, self.dtype)
        kwargs = {
            key: value.to(self.device, self.dtype if key.startswith("pixel_values") else value.dtype)
            for key, value in inputs.items()
        }
        hidden = self.text_encoder(**kwargs).to(self.dtype).cpu()
        if not self.cache_models_resident:
            self.text_encoder.to("cpu")
        del kwargs
        if self.device.type == "cuda" and not self.cache_models_resident:
            torch.cuda.empty_cache()
        return hidden

    def encode_prompt(self, prompt: str, *, keyframes=None, references=None) -> tuple[torch.Tensor, torch.Tensor]:
        self.load_prompt_encoder()
        inputs, tags = self.prepare_prompt(prompt, keyframes=keyframes, references=references)
        return self.encode_prompt_inputs(inputs), tags

    def prepare_target(self, path: str, max_frames: int | None = None) -> tuple[list[Image.Image], float]:
        frame_limit = self.config["data"]["max_frames"]
        if max_frames is not None:
            frame_limit = min(frame_limit, max_frames)
        frames, video_start = decode_video(path, frame_limit)
        if len(frames) < FRAME_FACTOR + FRAME_REMAINDER:
            raise DataError(
                f"target video {path} must contain at least 22 frames after "
                f"24 fps resampling and 17n+5 alignment; got {len(frames)}"
            )
        choice = resolve_resolution(frames[0].height, frames[0].width, self.config["data"]["resolution"])
        return apply_resolution(frames, choice), video_start

    def prepare_reference(
        self, spec: Mapping[str, str], target_frames: int
    ) -> tuple[str, list[Image.Image] | None, torch.Tensor | None]:
        """Decode one reference into its kind, resized frames, and waveform."""
        ((kind, path),) = spec.items()
        resolution = self.config["data"]["reference_resolution"]
        frames = waveform = video_start = None
        if kind == "image":
            image = load_image(path)
            choice = reference_resolution(image.height, image.width, resolution["image_short_edge"])
            frames = apply_resolution([image], choice, resample=Image.Resampling.LANCZOS)
        elif kind in {"video", "video_audio"}:
            frames, video_start = decode_video(path, target_frames, align_frames=False)
            capped_frames = min(len(frames), target_frames)
            minimum_frames = FRAME_FACTOR + FRAME_REMAINDER
            if capped_frames < minimum_frames:
                raise DataError(
                    f"reference video {path} must contain at least {minimum_frames} frames after "
                    f"24 fps resampling and target-duration capping; got {capped_frames}"
                )
            # Qwen and the VAE must use the same aligned video prefix.
            aligned_frame_count = (capped_frames - FRAME_REMAINDER) // FRAME_FACTOR * FRAME_FACTOR + FRAME_REMAINDER
            frames = frames[:aligned_frame_count]
            choice = reference_resolution(
                frames[0].height,
                frames[0].width,
                resolution["video_short_edge"],
                max_pixels=resolution["video_max_pixels"],
            )
            frames = apply_resolution(frames, choice, resample=Image.Resampling.LANCZOS)
        elif kind != "audio":
            raise ValueError(f"unknown reference type {kind!r}")

        if kind in {"audio", "video_audio"}:
            waveform = fit_audio_duration(
                decode_audio(path, max_frames=target_frames, required=True, timeline_start=video_start),
                target_frames,
                pad_short=False,
            )
        return kind, frames, waveform

    def encode_references(
        self, references: Iterable[tuple], tiling: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
        blocks, visuals, audios = [], [], []
        for kind, video, waveform in references:
            block = {"kind": kind, "ref_audio_t": 0}
            if video is not None:
                latent = self.encode_video(video, tiling)
                visuals.append(patchify_video(latent))
                block.update(latent_t=latent.shape[2], latent_h=latent.shape[3], latent_w=latent.shape[4])
            if waveform is not None:
                latent = self.encode_audio(waveform)
                audios.append(pack_audio(latent))
                block["ref_audio_t"] = latent.shape[-1]
            blocks.append(block)
        anchors = {}
        if visuals:
            anchors["visual_anchor"] = torch.cat(visuals)
        if audios:
            anchors["audio_anchor"] = torch.cat(audios)
        return blocks, anchors

    def prepare_cache_record(self, record: Mapping[str, Any], *, validation: bool) -> tuple:
        """Prepare training media or generation conditions on CPU."""
        task = self.config["task"]
        conditions = KEYFRAME_CONDITIONS[self.config["data"]["keyframe_mode"]] if task == "fl2va" else {}
        segments = record.get("segments", [])
        video = waveform = None
        if validation:
            frame_count, height, width = record["num_frames"], record["height"], record["width"]
            images = []
            for key in conditions:
                image = load_image(record[key])
                images += apply_resolution([image], cover_transform(image.height, image.width, height, width))
        else:
            segments = segments if self.config["autoregressive"]["enabled"] else []
            if segments:
                frames, video_start = self.prepare_target(record["video"], round(segments[-1]["end"] * FPS))
            else:
                frames, video_start = self.prepare_target(record["video"])
            frame_count, height, width = len(frames), frames[0].height, frames[0].width
            segments = [segment for segment in segments if segment["start"] < frame_count / FPS]
            video = frames_to_tensor(frames)
            images = [frames[index] for index in conditions.values()]
        if "input_audio" in record:
            # Generation rounds its length up to 17n+5 frames. Training frames already have that length.
            audio_frames = align_frames_up(frame_count)
            waveform = decode_audio(record["input_audio"], max_frames=audio_frames, required=True)
            waveform = fit_audio_duration(waveform, audio_frames)
        elif not validation:
            waveform = decode_audio(
                record["video"], max_frames=frame_count, required=False, timeline_start=video_start
            )
            waveform = fit_audio_duration(waveform, frame_count)
        if segments:
            video_shape, audio_shape = self.latent_shapes(frame_count, height, width)
            segment_boundaries(segments, video_shape[2], audio_shape[2], self.config["autoregressive"]["chunk_size"])
        references, keyframes = [], []
        pack_args, prompt_args = {}, {}
        if task == "fl2va":
            keyframes = [frames_to_tensor([image]) for image in images]
            pack_args["keyframe_indices"] = list(conditions.values())
            prompt_args["keyframes"] = images
        elif task == "ref2va":
            references = [self.prepare_reference(spec, frame_count) for spec in record["references"]]
            prompt_args["references"] = references
        # AR generation rows have only segment prompts.
        score_prompt_args = prompt_args
        if not validation and self.config["training"]["method"] == "dmd" and self.config["dmd"]["teacher_audio_ref"]:
            score_prompt_args = {"references": [*references, ("audio", None, None)]}
        prompts = {"": self.prepare_prompt(record["prompt"], **score_prompt_args)} if "prompt" in record else {}
        if not validation and (
            self.config["training"]["training_cfg_scale"] > 1.0 or self.config["training"]["prompt_drop_prob"] > 0
        ):
            prompts["uncond_"] = self.prepare_prompt(" ", **score_prompt_args)
        segments = [(segment["start"], self.prepare_prompt(segment["prompt"], **prompt_args)) for segment in segments]
        references = [
            (kind, frames_to_tensor(images) if images is not None else None, audio)
            for kind, images, audio in references
        ]
        shape = (frame_count, height, width)
        return shape, video, waveform, references, keyframes, pack_args, prompts, segments

    @torch.no_grad()
    def encode_cache_record(self, prepared: tuple, *, validation: bool) -> dict[str, Any]:
        self.load_cache_models()
        return self.encode_record(prepared, self.config["cache"])

    @torch.no_grad()
    def encode_record(self, prepared: tuple, tiling: Mapping[str, Any]) -> dict[str, Any]:
        shape, video, waveform, references, keyframes, pack_args, prompts, segments = prepared
        pack_args = dict(pack_args)
        if video is None:
            video_shape, audio_shape = self.latent_shapes(*shape)
            cached = {"video_latent_shape": list(video_shape), "audio_latent_shape": list(audio_shape)}
            if waveform is not None:
                cached.update(audio_latents=self.encode_audio(waveform), input_audio=waveform)
        else:
            cached = {"video_latents": self.encode_video(video, tiling), "audio_latents": self.encode_audio(waveform)}
            video_shape, audio_shape = cached["video_latents"].shape, cached["audio_latents"].shape
        if keyframes:
            anchors = [patchify_video(self.encode_video(image, tiling)) for image in keyframes]
            cached["visual_anchor"] = torch.cat(anchors)
        elif self.config["task"] == "ref2va":
            pack_args["ref_blocks"], anchors = self.encode_references(references, tiling)
            cached.update(anchors)
        autoregressive = self.config["autoregressive"]["enabled"]
        if autoregressive:
            cached["ref_blocks"] = pack_args["ref_blocks"]
        for prefix, (inputs, tags) in prompts.items():
            cached[f"{prefix}prompt_embeds"] = self.encode_prompt_inputs(inputs)
            if autoregressive:
                cached[f"{prefix}text_tags"] = tags
            else:
                cached[f"{prefix}packed"] = PackedSequenceBuilder.build(tags, video_shape, audio_shape, **pack_args)
        if segments:
            cached["segments"] = [
                {"start": start, "prompt_embeds": self.encode_prompt_inputs(inputs), "text_tags": tags}
                for start, (inputs, tags) in segments
            ]
        return cached

    @staticmethod
    def latent_shapes(frames: int, height: int, width: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        frames = align_frames_up(frames)
        video_t = ((frames - FRAME_REMAINDER) // FRAME_FACTOR) * 5 + 2
        audio_samples = round(frames / FPS * AUDIO_SAMPLE_RATE)
        audio_t = (audio_samples + AUDIO_HOP_LENGTH - 1) // AUDIO_HOP_LENGTH
        return (1, 24, video_t, height // 16, width // 16), (2, 32, audio_t)
