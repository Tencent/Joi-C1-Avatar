"""Model-independent cached input preparation for Turbo and native H3 inference."""
from pathlib import Path
import logging
from time import perf_counter

import torch

from avatar.conditioning_cache import asset_version, default_cache, key_for, tensor_digest
from .audio_conditioning import AudioConditioner
from .pipeline import MiniMaxH3Pipeline, component_config, load_component, model_path
from .prompt_cache import PromptEncoder
from .vae import MiniMaxH3VideoVAE

log = logging.getLogger(__name__)


class VideoConditioner:
    def __init__(self, path, device, feature_cache=None):
        self.path, self.device, self.store = Path(path), torch.device(device), feature_cache
        self.version = asset_version(self.path, Path(__file__), Path(__file__).with_name("vae.py"))
        self.last_source = "miss"

    @torch.inference_mode()
    def encode(self, tensor, tiling):
        key = key_for("video-latent", self.version, self.device.type, tensor_digest(tensor), dict(tiling))
        if self.store is not None:
            hit = self.store.read(key)
            if hit is not None:
                value = hit[0].get("latent")
                if value is not None and value.ndim == 5:
                    self.last_source = hit[1]
                    return value
        started = perf_counter()
        model = load_component(MiniMaxH3VideoVAE, self.path, **component_config(self.path)).eval()
        # The reference encoder does not need the video decoder on the GPU.
        del model.decoder, model.post_quant_conv
        model.to(device=self.device, dtype=torch.float32)
        value = model.encode_video(tensor.to(self.device), tile_size=tiling["tile_size"],
                                   tile_overlap=tiling["tile_overlap"]).cpu()
        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self.store is not None:
            self.store.write(key, {"latent": value})
        self.last_source = "new"
        log.info("Video conditioning encoded in %.2f ms", (perf_counter() - started) * 1000)
        return value


class CachedConditioningPipeline(MiniMaxH3Pipeline):
    """Keep the standard H3 sample schema and only load encoders on cache misses."""

    def __init__(self, *args, feature_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.features = feature_cache if feature_cache is not None else default_cache()
        self.image_features = self.audio_features = self.prompt_features = None

    def encode_video(self, tensor, tiling):
        if self.image_features is None:
            self.image_features = VideoConditioner(model_path(self.config, "video_vae"), self.device, self.features)
        return self.image_features.encode(tensor, tiling)

    def encode_audio(self, waveform):
        if self.audio_features is None:
            self.audio_features = AudioConditioner(model_path(self.config, "audio_vae"), self.device, self.features)
        return self.audio_features.encode(waveform)

    def encode_prompt_inputs(self, inputs):
        if "pixel_values_videos" in inputs or inputs["input_ids"].shape[0] != 1:
            return super().encode_prompt_inputs(inputs)
        if self.prompt_features is None:
            self.prompt_features = PromptEncoder(
                tokenizer_dir=model_path(self.config, "processor"), h3_text=model_path(self.config, "text_encoder"),
                device=self.device, dtype=self.dtype, feature_cache=self.features,
            )
        return self.prompt_features.encode_prepared(
            inputs["input_ids"], inputs.get("pixel_values"), inputs.get("image_grid_thw"),
        )

    def encode_cache_record(self, prepared, *, validation):
        return self.encode_record(prepared, self.config["cache"])

    def encode_record(self, prepared, tiling):
        try:
            return super().encode_record(prepared, tiling)
        finally:
            if self.audio_features is not None:
                self.audio_features.release()
            self.audio_features = self.prompt_features = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
