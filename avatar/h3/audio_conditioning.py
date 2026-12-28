"""Reusable full-file and causal-window audio features for H3."""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
import logging

import torch

from avatar.conditioning_cache import TensorLRU, asset_version, key_for, tensor_digest
from .pipeline import component_config, load_component
from .vae import MiniMaxH3AudioVAE

log = logging.getLogger(__name__)


class AudioConditioner:
    """Load encoder weights once and cache exact waveform encodings."""

    def __init__(self, path, device="cpu", feature_cache=None):
        self.path, self.device = Path(path), torch.device(device)
        self.store = feature_cache
        self.version = asset_version(self.path, Path(__file__), Path(__file__).with_name("vae.py"))
        config = component_config(self.path)
        self.hop = math.prod(config.get("encoder_rates", (2, 4, 4, 5, 5)))
        self.channels = config.get("latent_channels", 32)
        self.model = None
        self.windows = TensorLRU(64 * 1024**2, 64)
        self.last_source = "miss"

    @torch.no_grad()
    def load(self):
        if self.model is None:
            model = load_component(MiniMaxH3AudioVAE, self.path, **component_config(self.path)).eval()
            del model.decoder, model.dec_in_proj, model.logs_proj
            model.to(device=self.device, dtype=torch.float32)
            for layer in model.encoder.modules():
                if hasattr(layer, "weight_g") and hasattr(layer, "weight_v"):
                    torch.nn.utils.remove_weight_norm(layer)
            self.model = model
        return self.model

    @torch.inference_mode()
    def encode(self, waveform):
        if waveform.ndim != 2 or not waveform.shape[-1]:
            raise ValueError("Expected nonempty channel-major PCM")
        key = key_for("audio", self.version, self.device.type, tensor_digest(waveform))
        if self.store is not None:
            hit = self.store.read(key)
            if hit is not None:
                value = hit[0].get("latents")
                expected = (waveform.shape[0], self.channels, math.ceil(waveform.shape[-1] / self.hop))
                if value is not None and value.shape == expected and value.dtype == torch.float32:
                    self.last_source = hit[1]
                    return value
        started = perf_counter()
        value = self.load().encode_audio(waveform.to(self.device)).cpu()
        if self.store is not None:
            self.store.write(key, {"latents": value})
        self.last_source = "new"
        log.info("Audio conditioning encoded in %.2f ms", (perf_counter() - started) * 1000)
        return value

    def stream(self, *, history=None, sinks=0):
        return AudioStream(self.load(), self.device, self.windows, history=history, sinks=sinks)

    def release(self):
        self.model = None
        self.windows = TensorLRU(64 * 1024**2, 64)


class AudioStream:
    """Session-owned causal attention history with shared convolution windows."""

    def __init__(self, vae, device, windows, *, history=None, sinks=0):
        if history is not None and not 0 <= sinks < history:
            raise ValueError("Audio history must leave room for a rolling chunk")
        self.vae, self.device, self.windows = vae, device, windows
        self.history, self.sinks = history, sinks
        self.kv = []
        self.next_latent = 0
        self.pending = None
        self.last_conv_hit = False

    @property
    def context_steps(self):
        return self.vae.encoder.context_steps

    def window_bounds(self, start, stop):
        if self.vae is None:
            raise RuntimeError("Audio stream is closed")
        if start != self.next_latent or stop <= start:
            raise ValueError("Audio ranges must be positive and contiguous")
        hop = self.vae.hop_length
        return max(0, start - self.context_steps) * hop, (stop + self.context_steps) * hop

    @torch.inference_mode()
    def push_window(self, waveform, start, stop, *, final=False):
        left, right = self.window_bounds(start, stop)
        hop = self.vae.hop_length
        local_start, local_stop = start - left // hop, stop - left // hop
        if waveform.ndim != 2 or not waveform.shape[-1]:
            raise ValueError("Expected nonempty channel-major PCM window")
        if not final and waveform.shape[-1] < right - left:
            raise ValueError("PCM window is missing future convolution context")
        if math.ceil(waveform.shape[-1] / hop) < local_stop:
            raise ValueError("PCM window cannot cover the requested latents")
        key = tensor_digest(waveform)
        convolution = self.windows.get(key)
        self.last_conv_hit = convolution is not None
        if convolution is None:
            convolution = self.vae.encode_audio_convolution(waveform.to(self.device))
            self.windows.put(key, convolution.numel() * convolution.element_size(), convolution)
        value = self.vae.encode_audio_chunk(waveform, slice(local_start, local_stop), self.kv, convolution=convolution)
        if self.history is not None and len(self.kv) > self.history:
            del self.kv[self.sinks]
        self.next_latent = stop
        return value

    def encode_lookahead(self, waveform, start, stop, encode_stop, *, final=False):
        """Encode only new time tokens and reuse the previous chunk's lookahead."""
        if encode_stop > self.next_latent:
            new = self.push_window(waveform, self.next_latent, encode_stop, final=final)
            self.pending = new if self.pending is None else torch.cat((self.pending, new), dim=-1)
        if self.pending is None or self.pending.shape[-1] != encode_stop - start or not start < stop <= encode_stop:
            raise ValueError("Inconsistent audio lookahead timeline")
        result = self.pending
        self.pending = result[..., stop - start:].clone()
        return result

    def snapshot(self):
        return {
            "kv": [
                tuple(
                    (k.detach().clone(), v.detach().clone()) if isinstance(item, tuple) else item.detach().clone()
                    for item in entry
                )
                if isinstance(entry, (list, tuple))
                else entry.detach().clone()
                for entry in self.kv
            ],
            "next_latent": self.next_latent,
            "pending": None if self.pending is None else self.pending.detach().clone(),
        }

    def restore(self, state):
        self.kv = [
            list(
                (k.detach().clone(), v.detach().clone()) if isinstance(item, tuple) else item.detach().clone()
                for item in entry
            )
            if isinstance(entry, (list, tuple))
            else entry.detach().clone()
            for entry in state["kv"]
        ]
        self.next_latent = int(state["next_latent"])
        self.pending = None if state["pending"] is None else state["pending"].detach().clone()

    def release(self):
        self.kv.clear()
        self.pending = self.vae = None
