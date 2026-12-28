"""Reusable Qwen image/text prefill and causal text suffix encoding."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import logging

import torch
import torch.nn.functional as F
from safetensors import safe_open

from avatar.conditioning_cache import asset_version, key_for, tensor_digest
from .prompt_cpu import PromptCPUConfig, fuse_layer
from .utils import empty_weights, has_meta_tensors, load_safetensors
from .text_encoder import (
    IMAGE_TOKEN_ID, TEXT_DIM, TEXT_HEAD_DIM, TEXT_HEADS, TEXT_KV_HEADS,
    MINIMAX_H3_TEXT_ENCODER_LAYERS, Qwen3VLProcessor, TextDecoderLayer,
    TextRotaryEmbedding, VisionModel, MiniMaxH3TextEncoder, is_text_encoder_weight,
    multimodal_token_type_ids, presentation_ref2va, qwen3vl_position_ids, rotate_half,
)

log = logging.getLogger(__name__)
LAYERS = MINIMAX_H3_TEXT_ENCODER_LAYERS


def shared_length(previous, current):
    length = min(previous.numel(), current.numel())
    different = (previous[:length] != current[:length]).nonzero()
    return int(different[0, 0]) if len(different) else length


def text_layer(layer, x, cos, sin, prefix=None, *, heads=TEXT_HEADS,
               kv_heads=TEXT_KV_HEADS, head_dim=TEXT_HEAD_DIM):
    """Evaluate a layer and return compact, RoPE-applied K/V for reuse."""
    batch, length, _ = x.shape
    attn, mlp = layer.self_attn, layer.mlp
    fused = getattr(layer, "prompt_weights", None)
    z = layer.input_layernorm(x)
    if fused is None:
        q, k, v = attn.q_proj(z), attn.k_proj(z), attn.v_proj(z)
    else:
        q, k, v = F.linear(z, fused.qkv).split(fused.qkv_sizes, dim=-1)
    q = attn.q_norm(q.view(batch, length, heads, head_dim)).transpose(1, 2)
    k = attn.k_norm(k.view(batch, length, kv_heads, head_dim)).transpose(1, 2)
    v = v.view(batch, length, kv_heads, head_dim).transpose(1, 2)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    repeats = heads // kv_heads
    past = 0
    if prefix is not None:
        old_k, old_v = prefix
        past = old_k.shape[2]
        k = torch.cat((old_k.to(k), k), dim=2)
        v = torch.cat((old_v.to(v), v), dim=2)
    mask = None
    if past:
        positions = torch.arange(past + length, device=x.device)
        mask = positions[None, :] <= positions[-length:, None]
    # Small textual suffixes can share compact grouped-query K/V directly.
    if past and length <= 64 and x.device.type == "cpu":
        query = q.reshape(batch, kv_heads, repeats * length, head_dim)
        out = F.scaled_dot_product_attention(query, k, v, attn_mask=mask.repeat(repeats, 1),
                                              scale=head_dim**-0.5)
    else:
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1),
            attn_mask=mask, is_causal=not past, scale=head_dim**-0.5,
        )
    x = x + attn.o_proj(out.reshape(batch, heads, length, head_dim).transpose(1, 2).reshape(batch, length, -1))
    z = layer.post_attention_layernorm(x)
    if fused is None:
        x = x + mlp(z)
    else:
        gate, up = F.linear(z, fused.gate_up).chunk(2, dim=-1)
        x = x + mlp.down_proj(F.silu(gate) * up)
    return x, k, v


class PromptEncoder:
    """Use the exported layer files or the original MiniMax-H3 text checkpoint.

    GPU prefill streams one layer at a time. CPU residency and fused BF16
    projections are optional so that the Turbo workflow can still run on
    small-RAM desktops.
    """

    def __init__(self, *, tokenizer_dir, vision=None, layer_dir=None, h3_text=None,
                 device="cpu", dtype=None, feature_cache=None, cpu_config=None):
        self.device = torch.device(device)
        self.cpu = cpu_config or PromptCPUConfig.from_environment()
        self.dtype = dtype or (self.cpu.dtype if self.device.type == "cpu" else torch.bfloat16)
        self.resident = self.device.type == "cpu" and self.cpu.resident
        self.tokenizer_dir = Path(tokenizer_dir)
        self.vision_path = Path(vision) if vision is not None else None
        self.layer_dir = Path(layer_dir) if layer_dir is not None else None
        self.h3_text = Path(h3_text) if h3_text is not None else None
        model_paths = (self.h3_text,) if self.h3_text is not None else (self.vision_path, self.layer_dir)
        self.version = asset_version(
            *model_paths, self.tokenizer_dir, Path(__file__),
            Path(__file__).with_name("text_encoder.py"), Path(__file__).with_name("prompt_cpu.py"),
        )
        self.policy = (str(self.dtype), self.cpu.fused)
        self.store = feature_cache
        self.processor = None
        self.vision = self.embed = self.rotary = self.layer = self.layers = None
        self.loaded = False
        self._prefix_key = self._prefix = None
        self.last_source, self.last_reused_tokens = "miss", 0

    @staticmethod
    def _empty_layer():
        with empty_weights(include_buffers=False), torch.device("cpu"):
            return TextDecoderLayer().eval()

    def _layer_state(self, index):
        if self.h3_text is not None:
            return self.layers[index].state_dict()
        with safe_open(self.layer_dir / f"layer_{index:02d}.safetensors", framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key) for key in handle.keys()}

    @torch.inference_mode()
    def preload(self):
        if self.loaded:
            return
        if self.h3_text is not None:
            from .pipeline import load_component

            full = load_component(MiniMaxH3TextEncoder, self.h3_text, key_filter=is_text_encoder_weight).eval()
            language = full.model.language_model
            self.vision, self.layers = full.model.visual, list(language.layers)
            self.embed, self.rotary = language.embed_tokens.weight, language.rotary_emb.to(self.device)
        else:
            with safe_open(self.layer_dir / "embed_tokens.safetensors", framework="pt", device="cpu") as handle:
                self.embed = handle.get_tensor("weight")
            self.rotary = TextRotaryEmbedding().to(self.device)
        if self.resident:
            self.embed = self.embed.detach().to("cpu", self.dtype, copy=True)
            resident = []
            for index in range(LAYERS):
                layer = self._empty_layer()
                state = {name: weight.to("cpu", self.dtype, copy=True) for name, weight in self._layer_state(index).items()}
                layer.load_state_dict(state, strict=True, assign=True)
                layer.requires_grad_(False)
                if self.cpu.fused:
                    fuse_layer(layer)
                resident.append(layer)
            self.layers = resident
        else:
            self.layer = self._empty_layer()
        self.loaded = True

    def _active_layer(self, index):
        if self.resident:
            return self.layers[index]
        state = {key: value.to(self.device, self.dtype) for key, value in self._layer_state(index).items()}
        self.layer.load_state_dict(state, strict=True, assign=True)
        if self.cpu.fused:
            fuse_layer(self.layer)
        elif hasattr(self.layer, "prompt_weights"):
            delattr(self.layer, "prompt_weights")
        return self.layer

    def _visual(self, pixels, grid):
        if self.vision is not None and has_meta_tensors(self.vision):
            log.warning("Discarding Qwen VisionModel with meta tensors; reloading from %s", self.vision_path)
            self.vision = None
        if self.vision is None:
            with empty_weights(include_buffers=False), torch.device("cpu"):
                vision = VisionModel()
            state = {k.removeprefix("model.visual."): v for k, v in load_safetensors(self.vision_path).items()}
            vision.load_state_dict(state, strict=True, assign=True)
            if has_meta_tensors(vision):
                log.warning("Qwen VisionModel still contained meta tensors after load; materializing on CPU")
                vision.to_empty(device="cpu")
                vision.rotary_pos_emb.inv_freq = vision.rotary_pos_emb.build_inv_freq("cpu")
                vision.load_state_dict(state, strict=True, assign=False)
            vision.to(self.device, self.dtype).eval()
            if has_meta_tensors(vision):
                raise RuntimeError("Qwen VisionModel still contains meta tensors after recovery")
            self.vision = vision
        else:
            self.vision.to(self.device, self.dtype).eval()
        return self.vision(pixels.to(self.device, self.dtype), grid.to(self.device))

    def _prefix_match(self, prefix, ids):
        if prefix is None:
            return 0
        try:
            n = shared_length(prefix["ids"], ids)
            if not n or (ids[n:] == IMAGE_TOKEN_ID).any():
                return 0
            total = len(prefix["ids"])
            if prefix["hidden"].shape != (total, TEXT_DIM) or prefix["hidden"].dtype != self.dtype:
                return 0
            for index in range(LAYERS):
                for name in ("k", "v"):
                    if prefix[f"{name}{index}"].shape != (1, TEXT_KV_HEADS, total, TEXT_HEAD_DIM):
                        return 0
            return n
        except (KeyError, ValueError, RuntimeError, IndexError):
            return 0

    @torch.inference_mode()
    def encode_prepared(self, ids, pixels, grid, *, cancel=None):
        """Return hidden-state 50 for one text/image sequence; all caches are read-only."""
        ids = ids.reshape(-1).cpu()
        image = None if pixels is None else (tensor_digest(pixels), tensor_digest(grid))
        prefix_key = key_for("qwen-prefix", self.version, self.policy, image)
        joint_key = key_for("qwen-joint", prefix_key, tensor_digest(ids))
        if self.store is not None:
            hit = self.store.read(joint_key)
            if hit is not None:
                value = hit[0].get("hidden")
                if value is not None and value.shape == (len(ids), TEXT_DIM) and value.dtype == torch.bfloat16:
                    self.last_source, self.last_reused_tokens = hit[1], len(ids)
                    return value
        prefix = self._prefix if self._prefix_key == prefix_key else None
        if prefix is None and self.store is not None:
            hit = self.store.read(prefix_key)
            prefix = hit[0] if hit else None
        n = self._prefix_match(prefix, ids)
        self.last_reused_tokens = n
        started = perf_counter()
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Session stopped")
        if n == len(ids):
            state = prefix
            hidden = prefix["hidden"][:n]
        else:
            self.preload()
            full_ids = ids[None]
            positions = qwen3vl_position_ids(full_ids, multimodal_token_type_ids(full_ids), grid, None,
                                            torch.ones_like(full_ids))
            x = F.embedding(full_ids[:, n:], self.embed).to(self.device, self.dtype)
            visual_mask = (full_ids[:, n:] == IMAGE_TOKEN_ID).to(self.device)
            deepstack = None
            if n == 0 and pixels is not None:
                features, deepstack = self._visual(pixels, grid)
                x[visual_mask] = features.to(x.dtype)
            cos, sin = self.rotary(x, positions[:, :, n:].to(self.device))
            state = {"ids": ids.clone()}
            for index in range(LAYERS):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Session stopped")
                history = (prefix[f"k{index}"][:, :, :n], prefix[f"v{index}"][:, :, :n]) if n else None
                x, k, v = text_layer(self._active_layer(index), x, cos, sin, history)
                if deepstack is not None and index < len(deepstack):
                    x[visual_mask] = x[visual_mask] + deepstack[index].to(x.dtype)
                state[f"k{index}"], state[f"v{index}"] = k.cpu().contiguous(), v.cpu().contiguous()
            tail = x[0].cpu().contiguous()
            hidden = torch.cat((prefix["hidden"][:n], tail)) if n else tail
            state["hidden"] = hidden
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Session stopped")
        value = hidden.to(torch.bfloat16).contiguous()
        if value.shape != (len(ids), TEXT_DIM) or not torch.isfinite(value).all():
            raise ValueError("Non-finite or malformed Qwen conditioning")
        # Persist the first full prefill. Later text suffixes update only the
        # process-local prefix and the much smaller joint embedding on disk.
        size = sum(t.numel() * t.element_size() for t in state.values())
        memory_budget = self.store.memory.budget if self.store is not None else 512 * 1024**2
        self._prefix_key, self._prefix = (prefix_key, state) if size <= memory_budget else (None, None)
        if self.store is not None:
            if not n:
                self.store.write(prefix_key, state)
            self.store.write(joint_key, {"hidden": value})
        self.last_source = "prefix" if n else "new"
        log.info("Qwen conditioning reused %d of %d tokens in %.2f ms", n, len(ids), (perf_counter() - started) * 1000)
        return value

    def encode(self, prompt, images, labels=None, *, cancel=None):
        if self.processor is None:
            self.processor = Qwen3VLProcessor(self.tokenizer_dir)
        pixels, grid, counts = self.processor.images(list(images))
        ids, tags = presentation_ref2va(
            self.processor.tokenizer, prompt,
            labels or [("image", index + 1) for index in range(len(counts))], counts, [], [],
        )
        return self.encode_prepared(ids, pixels, grid, cancel=cancel), tags
