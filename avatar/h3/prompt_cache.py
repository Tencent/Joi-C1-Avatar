"""Reusable Qwen image/text prefill and causal text suffix encoding."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter
import logging

import torch
import torch.nn.functional as F
from safetensors import safe_open

from avatar.conditioning_cache import asset_version, key_for, tensor_digest
from .prompt_cpu import (
    PromptCPUConfig,
    fuse_layer,
    int4_linear,
    int4_source_fingerprint,
    load_int4_layer,
    load_vnni_layer,
    pack_state_to_int4,
    pack_state_to_vnni,
    save_int4_layer,
    save_tp2_shard_from_state,
    save_vnni_layer,
    vnni_down_linear,
    vnni_source_fingerprint,
    vnni_u8s8_linear,
)
from .qwen_tp2 import QwenTP2Coordinator, TP2Error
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
    vnni_w = getattr(layer, "vnni_weights", None) if x.device.type == "cpu" else None
    int4_w = getattr(layer, "int4_weights", None) if (vnni_w is None and x.device.type == "cpu") else None
    fused = getattr(layer, "prompt_weights", None) if (vnni_w is None and int4_w is None) else None
    z = layer.input_layernorm(x)
    if vnni_w is not None:
        q, k, v = vnni_u8s8_linear(z, vnni_w.qkv).split(vnni_w.qkv_sizes, dim=-1)
    elif int4_w is not None:
        q, k, v = int4_linear(z, int4_w.qkv).split(int4_w.qkv_sizes, dim=-1)
    elif fused is None:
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
    # Keep grouped-query attention for all CPU suffix lengths to avoid KV repeat_interleave copies.
    if past and x.device.type == "cpu":
        query = q.reshape(batch, kv_heads, repeats * length, head_dim)
        out = F.scaled_dot_product_attention(query, k, v, attn_mask=mask.repeat(repeats, 1),
                                              scale=head_dim**-0.5)
    else:
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1),
            attn_mask=mask, is_causal=not past, scale=head_dim**-0.5,
        )
    out_flat = out.reshape(batch, heads, length, head_dim).transpose(1, 2).reshape(batch, length, -1)
    if vnni_w is not None:
        x = x + vnni_u8s8_linear(out_flat, vnni_w.o_proj)
    elif int4_w is not None:
        x = x + int4_linear(out_flat, int4_w.o_proj)
    else:
        x = x + attn.o_proj(out_flat)
    z = layer.post_attention_layernorm(x)
    if vnni_w is not None:
        gate, up = vnni_u8s8_linear(z, vnni_w.gate_up).chunk(2, dim=-1)
        x = x + vnni_down_linear(F.silu(gate) * up, vnni_w, mlp.down_proj)
    elif int4_w is not None:
        gate, up = int4_linear(z, int4_w.gate_up).chunk(2, dim=-1)
        x = x + int4_linear(F.silu(gate) * up, int4_w.down_proj)
    elif fused is None:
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
        self.use_vnni = self.device.type == "cpu" and self.cpu.quant in ("vnni_bf16", "vnni_int4")
        self.use_int4 = self.device.type == "cpu" and self.cpu.quant == "int4"
        self.use_amd_zen3 = self.use_int4 and self.resident and self.cpu.cpu_kernel == "amd_zen3"
        self.policy = (
            (str(self.dtype), self.cpu.fused, self.cpu.quant, self.cpu.int4_group_size)
            if (self.use_vnni or self.use_int4)
            else (str(self.dtype), self.cpu.fused)
        )
        self.store = feature_cache
        self.processor = None
        self.vision = self.embed = self.rotary = self.layer = self.layers = None
        self._tp2: QwenTP2Coordinator | None = None
        self._amd_backend = None
        self.loaded = False
        self._prefix_key = self._prefix = None
        self._prefix_lru: OrderedDict[tuple[str, tuple[int, ...]], tuple[int, dict]] = OrderedDict()
        self._prefix_lru_bytes = 0
        self._int4_slot_dir: Path | None = None
        self._amd_slot_dir: Path | None = None
        self._vnni_slot_dir: Path | None = None
        self._tp2_slot_dir: Path | None = None
        if self.use_int4 and self.cpu.int4_cache_dir:
            fp = int4_source_fingerprint(
                self.version, LAYERS, self.cpu.int4_group_size, isa_tier=self.cpu.isa_tier
            )
            self._int4_slot_dir = Path(self.cpu.int4_cache_dir) / f"gs{self.cpu.int4_group_size}_{self.cpu.isa_tier}_{fp}"
            if self.use_amd_zen3:
                from .prompt_cpu_amd import amd_source_fingerprint
                fp_amd = amd_source_fingerprint(self.version, LAYERS, self.cpu.int4_group_size)
                self._amd_slot_dir = Path(self.cpu.int4_cache_dir) / f"gs{self.cpu.int4_group_size}_amd_nr8_{fp_amd}"
        if self.use_vnni and self.cpu.vnni_cache_dir:
            fp = vnni_source_fingerprint(
                self.version, LAYERS, self.cpu.quant, self.cpu.int4_group_size, tp=1, isa_tier=self.cpu.isa_tier
            )
            self._vnni_slot_dir = Path(self.cpu.vnni_cache_dir) / f"{self.cpu.quant}_tp1_gs{self.cpu.int4_group_size}_{self.cpu.isa_tier}_{fp}"
        if self.resident and self.cpu.numa_tp == 2:
            tp_root = self.cpu.vnni_cache_dir or self.cpu.int4_cache_dir
            if tp_root:
                fp_tp = vnni_source_fingerprint(
                    self.version, LAYERS, self.cpu.quant, self.cpu.int4_group_size, tp=2, isa_tier=self.cpu.isa_tier
                )
                self._tp2_slot_dir = Path(tp_root) / f"{self.cpu.quant}_tp2_gs{self.cpu.int4_group_size}_{self.cpu.isa_tier}_{fp_tp}"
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

    _NORM_KEYS = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    )

    def _build_or_load_int4_layer(self, index: int):
        gs = self.cpu.int4_group_size
        cache_path = (self._int4_slot_dir / f"layer_{index:02d}.safetensors") if self._int4_slot_dir else None
        loaded = load_int4_layer(cache_path, gs) if cache_path is not None else None
        if loaded is not None:
            w4, norms = loaded
        else:
            state = self._layer_state(index)
            w4 = pack_state_to_int4(state, group_size=gs)
            norms = {k: state[k].detach().to("cpu", torch.bfloat16, copy=True) for k in self._NORM_KEYS if k in state}
            if cache_path is not None:
                try:
                    save_int4_layer(cache_path, w4, norms)
                except Exception:
                    log.warning("Failed writing int4 cache for Qwen layer %d", index, exc_info=True)
        layer = self._empty_layer()
        layer.load_state_dict(norms, strict=False, assign=True)
        layer.requires_grad_(False)
        layer.int4_weights = w4
        return layer

    def _build_or_load_vnni_layer(self, index: int):
        gs = self.cpu.int4_group_size
        quant = self.cpu.quant
        cache_path = (self._vnni_slot_dir / f"layer_{index:02d}.safetensors") if self._vnni_slot_dir else None
        loaded = load_vnni_layer(cache_path, expected_quant=quant, expected_gs=gs) if cache_path is not None else None
        if loaded is not None:
            wv, norms = loaded
        else:
            state = self._layer_state(index)
            norms = {k: state[k].detach().to("cpu", torch.bfloat16, copy=True) for k in self._NORM_KEYS if k in state}
            if cache_path is not None:
                try:
                    wv = save_vnni_layer(cache_path, state, quant=quant, group_size=gs, norms=norms)
                except Exception:
                    log.warning("Failed writing VNNI cache for Qwen layer %d", index, exc_info=True)
                    wv = pack_state_to_vnni(state, quant=quant, group_size=gs, tp_world_size=1, tp_rank=0)
            else:
                wv = pack_state_to_vnni(state, quant=quant, group_size=gs, tp_world_size=1, tp_rank=0)
        layer = self._empty_layer()
        layer.load_state_dict(norms, strict=False, assign=True)
        layer.requires_grad_(False)
        layer.vnni_weights = wv
        return layer

    def _init_tp2(self) -> bool:
        if not (self.resident and self.cpu.numa_tp == 2 and len(self.cpu.numa_tp_nodes) == 2):
            return False
        slot_dir = self._tp2_slot_dir
        if slot_dir is None:
            import tempfile
            slot_dir = Path(tempfile.gettempdir()) / f"joi-avatar-tp2-{self.cpu.quant}"
        r0_dir = slot_dir / "rank0"
        r1_dir = slot_dir / "rank1"
        r0_dir.mkdir(parents=True, exist_ok=True)
        r1_dir.mkdir(parents=True, exist_ok=True)
        try:
            for i in range(LAYERS):
                p0 = r0_dir / f"layer_{i:02d}.safetensors"
                p1 = r1_dir / f"layer_{i:02d}.safetensors"
                if p0.is_file() and p1.is_file():
                    continue
                state = self._layer_state(i)
                if not p0.is_file():
                    save_tp2_shard_from_state(p0, state, quant=self.cpu.quant, group_size=self.cpu.int4_group_size, tp_rank=0)
                if not p1.is_file():
                    save_tp2_shard_from_state(p1, state, quant=self.cpu.quant, group_size=self.cpu.int4_group_size, tp_rank=1)
            self._tp2 = QwenTP2Coordinator(
                r0_dir=r0_dir,
                r1_dir=r1_dir,
                quant=self.cpu.quant,
                group_size=self.cpu.int4_group_size,
                n_layers=LAYERS,
                hidden_dim=TEXT_DIM,
                num_heads=TEXT_HEADS,
                num_kv_heads=TEXT_KV_HEADS,
                head_dim=TEXT_HEAD_DIM,
                rms_eps=1e-6,
                node0=self.cpu.numa_tp_nodes[0],
                node1=self.cpu.numa_tp_nodes[1],
                threads_per_rank=max(1, self.cpu.tp_threads_per_rank),
                worker_module="avatar.h3.qwen_tp2",
            )
            return True
        except Exception:
            log.warning("Qwen NUMA TP=2 init failed; automatically falling back to TP=1", exc_info=True)
            self._tp2 = None
            allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else self.cpu.threads
            torch.set_num_threads(max(1, min(self.cpu.threads, allowed)))
            return False

    def close(self) -> None:
        if self._tp2 is not None:
            try:
                self._tp2.close()
            except Exception:
                pass
            self._tp2 = None
        if self._amd_backend is not None:
            try:
                self._amd_backend.close()
            except Exception:
                pass
            self._amd_backend = None

    def _init_amd_zen3(self) -> bool:
        if not self.use_amd_zen3:
            return False
        backend = None
        try:
            from .prompt_cpu_amd import (
                AmdZen3Backend,
                load_amd_layer,
                pack_state_to_amd,
                save_amd_layer,
            )

            backend = AmdZen3Backend(self.cpu)
            gs = self.cpu.int4_group_size
            built_layers = []
            for idx in range(LAYERS):
                cache_path = (self._amd_slot_dir / f"layer_{idx:02d}.safetensors") if self._amd_slot_dir else None
                loaded = load_amd_layer(cache_path, backend, gs) if cache_path is not None else None
                if loaded is not None:
                    w4, norms = loaded
                else:
                    state = self._layer_state(idx)
                    w4, norms, disk_tensors = pack_state_to_amd(backend, state, group_size=gs)
                    if cache_path is not None:
                        try:
                            save_amd_layer(cache_path, disk_tensors, norms, gs, w4.qkv_sizes)
                        except Exception:
                            log.warning("Failed writing AMD W4A16 cache for layer %d", idx, exc_info=True)
                layer = self._empty_layer()
                layer.load_state_dict(norms, strict=False, assign=True)
                layer.requires_grad_(False)
                layer.amd_w4_weights = w4
                backend.register_weights(w4)
                built_layers.append(layer)
            self._amd_backend = backend
            self.layers = built_layers
            return True
        except Exception:
            log.warning(
                "AMD Zen3 native W4A16 backend unavailable/failed; automatically falling back to ATen int4pack/BF16",
                exc_info=True,
            )
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
            self._amd_backend = None
            self.use_amd_zen3 = False
            return False

    @torch.inference_mode()
    def preload(self):
        if self.loaded:
            return
        started = perf_counter()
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
            tp2_ok = self._init_tp2()
            if tp2_ok:
                # Keep an empty layer handle for on-demand TP=1 fallback if TP=2 ever fails mid-flight.
                if self.layer is None:
                    self.layer = self._empty_layer()
                log.info(
                    "Qwen CPU resident NUMA TP=2 (%s) ready (%d layers) in %.2fs",
                    self.cpu.quant, LAYERS, perf_counter() - started,
                )
            elif self.use_vnni:
                try:
                    self.layers = [self._build_or_load_vnni_layer(i) for i in range(LAYERS)]
                    log.info(
                        "Qwen CPU resident %s (gs=%d) ready (%d layers) in %.2fs",
                        self.cpu.quant, self.cpu.int4_group_size, LAYERS, perf_counter() - started,
                    )
                except Exception:
                    log.warning("Qwen CPU %s setup failed; falling back to BF16", self.cpu.quant, exc_info=True)
                    self.use_vnni = False
                    def _load_bf16_fb(index: int):
                        layer = self._empty_layer()
                        state = {k: v.to("cpu", self.dtype, copy=True) for k, v in self._layer_state(index).items()}
                        layer.load_state_dict(state, strict=True, assign=True)
                        layer.requires_grad_(False)
                        if self.cpu.fused:
                            fuse_layer(layer)
                        return layer
                    with ThreadPoolExecutor(max_workers=min(16, LAYERS), thread_name_prefix="qwen-bf16") as pool:
                        self.layers = list(pool.map(_load_bf16_fb, range(LAYERS)))
            elif self.use_int4:
                amd_ok = self._init_amd_zen3()
                if amd_ok:
                    log.info(
                        "Qwen CPU resident AMD Zen3 W4A16 (gs=%d, shards=%d, threads=%d) ready (%d layers) in %.2fs",
                        self.cpu.int4_group_size,
                        self._amd_backend.n_shards,
                        self._amd_backend.total_threads,
                        LAYERS,
                        perf_counter() - started,
                    )
                else:
                    try:
                        prev_threads = torch.get_num_threads()
                        workers = min(16, max(1, prev_threads // 2), LAYERS)
                        if self._int4_slot_dir is not None and (self._int4_slot_dir / f"layer_{LAYERS - 1:02d}.safetensors").is_file():
                            workers = min(16, LAYERS)
                        else:
                            torch.set_num_threads(max(1, prev_threads // max(1, workers)))
                        try:
                            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qwen-int4") as pool:
                                self.layers = list(pool.map(self._build_or_load_int4_layer, range(LAYERS)))
                        finally:
                            torch.set_num_threads(prev_threads)
                        log.info(
                            "Qwen CPU resident W4A16 (gs=%d) ready (%d layers) in %.2fs",
                            self.cpu.int4_group_size, LAYERS, perf_counter() - started,
                        )
                    except Exception:
                        log.warning("Qwen CPU W4A16 int4pack failed; falling back to BF16", exc_info=True)
                        self.use_int4 = False
                        def _load_bf16_fb4(index: int):
                            layer = self._empty_layer()
                            state = {k: v.to("cpu", self.dtype, copy=True) for k, v in self._layer_state(index).items()}
                            layer.load_state_dict(state, strict=True, assign=True)
                            layer.requires_grad_(False)
                            if self.cpu.fused:
                                fuse_layer(layer)
                            return layer
                        with ThreadPoolExecutor(max_workers=min(16, LAYERS), thread_name_prefix="qwen-bf16") as pool:
                            self.layers = list(pool.map(_load_bf16_fb4, range(LAYERS)))
            else:
                def _load_bf16_layer(index: int):
                    layer = self._empty_layer()
                    state = {
                        name: weight.to("cpu", self.dtype, copy=True)
                        for name, weight in self._layer_state(index).items()
                    }
                    layer.load_state_dict(state, strict=True, assign=True)
                    layer.requires_grad_(False)
                    if self.cpu.fused:
                        fuse_layer(layer)
                    return layer

                with ThreadPoolExecutor(max_workers=min(16, LAYERS), thread_name_prefix="qwen-bf16") as pool:
                    self.layers = list(pool.map(_load_bf16_layer, range(LAYERS)))
                log.info("Qwen CPU resident BF16 ready (%d layers) in %.2fs", LAYERS, perf_counter() - started)
        else:
            self.layer = self._empty_layer()
        self.loaded = True

    def _active_layer(self, index):
        if self.resident and self.layers is not None:
            return self.layers[index]
        if self.use_vnni:
            return self._build_or_load_vnni_layer(index)
        if self.use_int4:
            return self._build_or_load_int4_layer(index)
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
        # Cross-session Prefix-Trie LRU (P1-2): pick the longest matching causal prefix
        # across all bounded RAM entries for this image before falling back to disk.
        prefix = None
        n = 0
        best_lru_key = None
        for lru_key, (_sz, candidate) in self._prefix_lru.items():
            if lru_key[0] != prefix_key:
                continue
            cand_n = self._prefix_match(candidate, ids)
            if cand_n > n:
                n = cand_n
                prefix = candidate
                best_lru_key = lru_key
        if best_lru_key is not None:
            self._prefix_lru.move_to_end(best_lru_key)
        elif self._prefix_key == prefix_key and self._prefix is not None:
            n = self._prefix_match(self._prefix, ids)
            if n:
                prefix = self._prefix
        if prefix is None and self.store is not None:
            hit = self.store.read(prefix_key)
            disk_prefix = hit[0] if hit else None
            cand_n = self._prefix_match(disk_prefix, ids)
            if cand_n:
                prefix = disk_prefix
                n = cand_n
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
            tp2_done = False
            if n > 0 and self.device.type == "cpu" and self._tp2 is not None and self._tp2.healthy:
                source_kv = [(prefix[f"k{i}"], prefix[f"v{i}"]) for i in range(LAYERS)]
                collected: list[tuple[torch.Tensor, torch.Tensor]] = []
                try:
                    tail_tp2 = self._tp2.decode_text(x, cos, sin, source_kv, n, stop=cancel, collect=collected)
                    if tail_tp2 is None:
                        raise InterruptedError("Session stopped")
                    for index, (k_full, v_full) in enumerate(collected):
                        state[f"k{index}"], state[f"v{index}"] = k_full.cpu().contiguous(), v_full.cpu().contiguous()
                    tail = tail_tp2.cpu().contiguous()
                    tp2_done = True
                except InterruptedError:
                    raise
                except Exception as exc:
                    msg = str(exc)
                    if isinstance(exc, TP2Error) and "exceeds TP=2" in msg:
                        log.debug("Bypassing TP=2 for oversized prompt (%s); using local TP=1", msg)
                    else:
                        log.warning("Qwen NUMA TP=2 failed (%s); disabling TP=2 and falling back to TP=1", msg, exc_info=True)
                        self._tp2.disable_and_close(msg)
                        allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else self.cpu.threads
                        torch.set_num_threads(max(1, min(self.cpu.threads, allowed)))
            if not tp2_done:
                amd_done = False
                if n > 0 and self.device.type == "cpu" and self._amd_backend is not None and self.layers is not None:
                    try:
                        from .prompt_cpu_amd import amd_decode_layer

                        x_amd = x.clone()
                        amd_kv: dict[str, torch.Tensor] = {}
                        for index in range(LAYERS):
                            if cancel is not None and cancel.is_set():
                                raise InterruptedError("Session stopped")
                            layer = self.layers[index]
                            amd_w4 = getattr(layer, "amd_w4_weights", None)
                            if amd_w4 is None:
                                raise RuntimeError(f"Missing AMD W4A16 weights on layer {index}")
                            x_amd, k, v = amd_decode_layer(
                                self._amd_backend,
                                layer,
                                amd_w4,
                                x_amd,
                                cos,
                                sin,
                                prefix[f"k{index}"][:, :, :n],
                                prefix[f"v{index}"][:, :, :n],
                                n_prefix=n,
                                n_heads=TEXT_HEADS,
                                n_kv_heads=TEXT_KV_HEADS,
                                head_dim=TEXT_HEAD_DIM,
                            )
                            amd_kv[f"k{index}"] = k.cpu().contiguous()
                            amd_kv[f"v{index}"] = v.cpu().contiguous()
                        if not torch.isfinite(x_amd).all():
                            raise RuntimeError("AMD Zen3 native decode produced non-finite output")
                        state.update(amd_kv)
                        tail = x_amd[0].cpu().contiguous()
                        amd_done = True
                    except InterruptedError:
                        raise
                    except Exception:
                        log.warning(
                            "AMD Zen3 native decode failed mid-flight; disabling AMD kernel and falling back",
                            exc_info=True,
                        )
                        try:
                            self._amd_backend.close()
                        except Exception:
                            pass
                        self._amd_backend = None
                        self.use_amd_zen3 = False
                        self.layers = None
                if not amd_done:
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
        # Persist the first full prefill and compact joint embedding on disk (async when available),
        # while maintaining a bounded multi-entry Prefix-Trie LRU in RAM for fast cross-session reuse.
        size = sum(t.numel() * t.element_size() for t in state.values())
        base_budget = self.store.memory.budget if self.store is not None else 512 * 1024**2
        trie_budget = max(base_budget, int(os.getenv("JOI_ROLLING_KV_RAM_MIB", "512")) * 1024**2)
        trie_max = max(1, int(os.getenv("JOI_ROLLING_KV_MAX", "8")))
        self._prefix_key, self._prefix = (prefix_key, state) if size <= trie_budget else (None, None)
        if size <= trie_budget:
            lru_key = (prefix_key, tuple(ids.tolist()))
            if lru_key in self._prefix_lru:
                self._prefix_lru_bytes -= self._prefix_lru.pop(lru_key)[0]
            while self._prefix_lru and (
                len(self._prefix_lru) >= trie_max or self._prefix_lru_bytes + size > trie_budget
            ):
                _, (ev_sz, _) = self._prefix_lru.popitem(last=False)
                self._prefix_lru_bytes = max(0, self._prefix_lru_bytes - ev_sz)
            self._prefix_lru[lru_key] = (size, state)
            self._prefix_lru_bytes += size
        if self.store is not None:
            writer = getattr(self.store, "write_async", self.store.write)
            if not n:
                writer(prefix_key, state)
            writer(joint_key, {"hidden": value})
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
