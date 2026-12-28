# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Streamed Qwen3-VL prompt encoder for Elite-44L.

H3 only needs hidden state 50, so the encoder keeps the vision tower plus the first
50 decoder layers and drops lm_head and the final norm. The 32B language tower is
never materialised at once: weights are converted once from the local Q4_K_M GGUF into
per-layer safetensors and then streamed one layer at a time. The visual module,
the active language layer and intermediate tensors share the selected device.

    python scripts/elite44l/qwen_cpu.py convert          # one-time GGUF -> per-layer cache
    python scripts/elite44l/qwen_cpu.py check            # validate against a cached sample
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from bundle_paths import GGUF_PATH, MODELS_DIR, CACHE_DIR, H3_MODEL_DIR, setup_sys_path  # noqa: E402

setup_sys_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

GGUF = GGUF_PATH
TOKENIZER_DIR = MODELS_DIR / "qwen_text_encoder"
VISION = TOKENIZER_DIR / "model.visual.safetensors"
CACHE = TOKENIZER_DIR / "llm_layers"

LAYERS = 50
LAYER_MAP = {
    "attn_norm": "input_layernorm.weight",
    "attn_q": "self_attn.q_proj.weight",
    "attn_k": "self_attn.k_proj.weight",
    "attn_v": "self_attn.v_proj.weight",
    "attn_output": "self_attn.o_proj.weight",
    "attn_q_norm": "self_attn.q_norm.weight",
    "attn_k_norm": "self_attn.k_norm.weight",
    "ffn_norm": "post_attention_layernorm.weight",
    "ffn_gate": "mlp.gate_proj.weight",
    "ffn_up": "mlp.up_proj.weight",
    "ffn_down": "mlp.down_proj.weight",
}


def convert(gguf: Path = GGUF, out: Path = CACHE, layers: int = LAYERS, dtype=torch.bfloat16) -> None:
    """Dequantise the GGUF once into per-layer safetensors so later runs only mmap."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    out.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(str(gguf), "r")
    index = {t.name: t for t in reader.tensors}
    if (
        reader.fields["general.architecture"].contents() != "qwen3vl"
        or reader.fields["qwen3vl.block_count"].contents() < layers
        or tuple(index["token_embd.weight"].shape) != (5120, 151936)
    ):
        raise ValueError("Expected Qwen3-VL-32B-Instruct Q4_K_M for H3")

    def take(name: str) -> torch.Tensor:
        tensor = index[name]
        # Bound temporary float32 allocations even for the 151936-row embedding.
        result = torch.empty(tuple(reversed(tensor.shape.tolist())), dtype=dtype)
        for start in range(0, len(result), 2048):
            array = dequantize(tensor.data[start : start + 2048], tensor.tensor_type)
            result[start : start + 2048].copy_(torch.from_numpy(np.array(array, copy=True, order="C")))
        return result

    def save(path, mapping):
        if path.is_file():
            with safe_open(path, framework="pt", device="cpu") as f:
                if set(f.keys()) == set(mapping) and all(
                    tuple(f.get_slice(k).get_shape()) == tuple(reversed(index[src].shape.tolist()))
                    and f.get_tensor(k).dtype == dtype
                    for k, src in mapping.items()
                ):
                    return
            raise ValueError(f"Incompatible Qwen cache file: {path}")
        tmp = path.with_suffix(".partial")
        save_file({key: take(src) for key, src in mapping.items()}, tmp)
        tmp.replace(path)

    started = time.perf_counter()
    save(out / "embed_tokens.safetensors", {"weight": "token_embd.weight"})
    print("embed_tokens 完成", f"{time.perf_counter() - started:.0f}s", flush=True)
    for layer in range(layers):
        target = out / f"layer_{layer:02d}.safetensors"
        save(target, {attr: f"blk.{layer}.{name}.weight" for name, attr in LAYER_MAP.items()})
        print(f"layer {layer:02d} 完成", f"{time.perf_counter() - started:.0f}s", flush=True)


from avatar.conditioning_cache import default_cache
from avatar.h3.prompt_cache import PromptEncoder


class QwenStreamEncoder(PromptEncoder):
    """The Turbo layer export and optional original H3 text weights share one encoder."""

    def __init__(
        self, device="cpu", dtype=None, vision=VISION, cache=CACHE, tokenizer_dir=TOKENIZER_DIR,
        *, feature_cache=None, cpu_config=None,
    ):
        source = os.getenv("JOI_QWEN_SOURCE", "gguf")
        if source not in ("gguf", "original"):
            raise ValueError("JOI_QWEN_SOURCE must be gguf or original")
        original = H3_MODEL_DIR / "text_encoder" if source == "original" else None
        if original is not None:
            tokenizer_dir = H3_MODEL_DIR / "processor"
        super().__init__(tokenizer_dir=tokenizer_dir, vision=vision, layer_dir=cache,
                         h3_text=original, device=device, dtype=dtype,
                         feature_cache=feature_cache if feature_cache is not None else default_cache(),
                         cpu_config=cpu_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("convert", "check"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--case", default="04")
    args = parser.parse_args()
    if args.action == "convert":
        convert()
        return
    from PIL import Image
    from avatar.h3.model import unpatchify_video
    from avatar.h3.pipeline import component_config, load_component
    from avatar.h3.vae import PIXEL_MEAN, PIXEL_STD, MiniMaxH3VideoVAE, channel_stats

    sample = torch.load(CACHE_DIR / f"sample-{int(args.case):08d}.pt", weights_only=True, map_location="cpu")
    block = sample["ref_blocks"][0]
    latent = unpatchify_video(
        sample["visual_anchor"], block["latent_t"], block["latent_h"], block["latent_w"]
    )
    vae_dir = MODELS_DIR / "MiniMax-H3" / "vae"
    vae = load_component(MiniMaxH3VideoVAE, vae_dir, **component_config(vae_dir)).eval()
    with torch.inference_mode():
        raw = latent.float() * channel_stats(vae.latents_std, latent) + channel_stats(
            vae.latents_mean, latent
        )
        video = vae.decode_clip(raw)
        video = (video * channel_stats(PIXEL_STD, video) + channel_stats(PIXEL_MEAN, video)).clamp(0, 1)
    frame = video[0, :, 0]
    image = Image.fromarray((frame.permute(1, 2, 0) * 255).round().byte().numpy())
    print("参考图", image.size, flush=True)
    del vae
    encoder = QwenStreamEncoder(device=args.device)
    started = time.perf_counter()
    embeds, tags = encoder.encode("check", [image])
    print(f"编码 {tuple(embeds.shape)} 用时 {time.perf_counter() - started:.1f}s", flush=True)
    cached = sample["segments"][0]
    ours = embeds[tags == 0].float()
    theirs = cached["prompt_embeds"][cached["text_tags"] == 0].float()
    print("图像 token 行数", tuple(ours.shape), tuple(theirs.shape))
    if ours.shape == theirs.shape:
        cos = torch.nn.functional.cosine_similarity(ours.flatten(), theirs.flatten(), dim=0)
        print(
            f"图像 token 余弦相似度 {cos:.6f}  相对 RMS "
            f"{((ours - theirs).square().mean().sqrt() / theirs.square().mean().sqrt()):.5f}"
        )
    else:
        print("图像 token 数不一致")


if __name__ == "__main__":
    main()
