# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL feature extraction and input processing used by MiniMax-H3."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from .attention import attention

VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656

PRESENTATION_TEXT_TAG = 1
PRESENTATION_VIDEO_TAG = 0

MINIMAX_H3_FPS = 24
MINIMAX_H3_TEXT_ENCODER_LAYERS = 50
QWEN_VIDEO_SAMPLE_FPS = 2
QWEN_TEMPORAL_PATCH = 2

TEXT_DIM = 5120
TEXT_FFN_DIM = 25600
TEXT_HEADS = 64
TEXT_KV_HEADS = 8
TEXT_HEAD_DIM = 128
TEXT_VOCAB_SIZE = 151936
TEXT_ROPE_THETA = 5_000_000
TEXT_MROPE_SECTIONS = (24, 20, 20)

VISION_DIM = 1152
VISION_FFN_DIM = 4304
VISION_HEADS = 16
VISION_LAYERS = 27
VISION_PATCH = 16
VISION_MERGE = 2
VISION_POSITIONS = 2304
VISION_DEEPSTACK_LAYERS = (8, 16, 24)


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int, frames: int = 1
) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    resized_height = round(height / factor) * factor
    resized_width = round(width / factor) * factor
    rounded_frames = round(frames / QWEN_TEMPORAL_PATCH) * QWEN_TEMPORAL_PATCH if frames > 1 else 1
    if rounded_frames * resized_height * resized_width > max_pixels:
        scale = math.sqrt(frames * height * width / max_pixels)
        resized_height = max(factor, math.floor(height / scale / factor) * factor)
        resized_width = max(factor, math.floor(width / scale / factor) * factor)
    elif rounded_frames * resized_height * resized_width < min_pixels:
        scale = math.sqrt(min_pixels / (frames * height * width))
        resized_height = math.ceil(height * scale / factor) * factor
        resized_width = math.ceil(width * scale / factor) * factor
    return resized_height, resized_width


def vision_patches(frames: torch.Tensor, config: dict, *, video: bool) -> tuple[torch.Tensor, torch.Tensor]:
    frame_count, _, height, width = frames.shape
    factor = config["patch_size"] * config["merge_size"]
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor,
        config["size"]["shortest_edge"],
        config["size"]["longest_edge"],
        frame_count if video else 1,
    )
    frames = TF.resize(
        frames, (resized_height, resized_width), interpolation=InterpolationMode.BICUBIC, antialias=True
    )
    mean = torch.tensor(config["image_mean"], dtype=torch.float32) * 255
    std = torch.tensor(config["image_std"], dtype=torch.float32) * 255
    frames = TF.normalize(frames.float(), mean, std)

    temporal_patch = config["temporal_patch_size"]
    padding = -frame_count % temporal_patch
    if padding:
        frames = torch.cat((frames, frames[-1:].expand(padding, -1, -1, -1)))
    grid_t = frames.shape[0] // temporal_patch
    grid_h = resized_height // config["patch_size"]
    grid_w = resized_width // config["patch_size"]
    merge = config["merge_size"]
    patches = frames.view(
        grid_t,
        temporal_patch,
        3,
        grid_h // merge,
        merge,
        config["patch_size"],
        grid_w // merge,
        merge,
        config["patch_size"],
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return patches.reshape(grid_t * grid_h * grid_w, -1), torch.tensor([grid_t, grid_h, grid_w])


class Qwen3VLProcessor:
    def __init__(self, path: str | Path):
        path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.image_config = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.video_config = json.loads((path / "video_preprocessor_config.json").read_text(encoding="utf-8"))

    def images(self, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        outputs = [
            vision_patches(TF.pil_to_tensor(image.convert("RGB")).unsqueeze(0), self.image_config, video=False)
            for image in images
        ]
        pixels = torch.cat([output[0] for output in outputs])
        grid = torch.stack([output[1] for output in outputs])
        counts = (grid.prod(dim=1) // self.image_config["merge_size"] ** 2).tolist()
        return pixels, grid, counts

    def videos(self, videos: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        outputs = [
            vision_patches(torch.from_numpy(video).permute(0, 3, 1, 2).contiguous(), self.video_config, video=True)
            for video in videos
        ]
        pixels = torch.cat([output[0] for output in outputs])
        grid = torch.stack([output[1] for output in outputs])
        merge = self.video_config["merge_size"] ** 2
        counts = [(int(height) * int(width)) // merge for _, height, width in grid]
        return pixels, grid, counts


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryFrequencies(torch.nn.Module):
    def __init__(self, dim: int, theta: float):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.register_buffer("inv_freq", self.build_inv_freq(), persistent=False)

    def build_inv_freq(self, device=None) -> torch.Tensor:
        steps = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
        return 1.0 / self.theta ** (steps / self.dim)

    def forward(self, length: int) -> torch.Tensor:
        positions = torch.arange(length, dtype=torch.float32, device=self.inv_freq.device)
        return torch.outer(positions, self.inv_freq)

    def _apply(self, fn, recurse=True):
        if self.inv_freq.is_meta:
            self.inv_freq = self.build_inv_freq("cpu")
        super()._apply(fn, recurse=recurse)
        self.inv_freq = self.inv_freq.to(self.inv_freq.device, torch.float32)
        return self


class VisionPatchEmbed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv3d(
            3,
            VISION_DIM,
            kernel_size=(QWEN_TEMPORAL_PATCH, VISION_PATCH, VISION_PATCH),
            stride=(QWEN_TEMPORAL_PATCH, VISION_PATCH, VISION_PATCH),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 3, QWEN_TEMPORAL_PATCH, VISION_PATCH, VISION_PATCH)
        return self.proj(x.to(self.proj.weight.dtype)).view(-1, VISION_DIM)


class VisionMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_fc1 = torch.nn.Linear(VISION_DIM, VISION_FFN_DIM, bias=True)
        self.linear_fc2 = torch.nn.Linear(VISION_FFN_DIM, VISION_DIM, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = torch.nn.Linear(VISION_DIM, VISION_DIM * 3, bias=True)
        self.proj = torch.nn.Linear(VISION_DIM, VISION_DIM, bias=True)
        self.head_dim = VISION_DIM // VISION_HEADS

    def forward(self, x: torch.Tensor, chunk_lengths: list[int], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).view(-1, 3, VISION_HEADS, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        q_dtype, k_dtype = q.dtype, k.dtype
        q, k = q.float(), k.float()
        cos = cos.unsqueeze(1).float()
        sin = sin.unsqueeze(1).float()
        q = (q * cos + rotate_half(q) * sin).to(q_dtype)
        k = (k * cos + rotate_half(k) * sin).to(k_dtype)
        outputs = []
        offset = 0
        for length in chunk_lengths:
            stop = offset + length
            current = attention(
                q[offset:stop].transpose(0, 1).unsqueeze(0),
                k[offset:stop].transpose(0, 1).unsqueeze(0),
                v[offset:stop].transpose(0, 1).unsqueeze(0),
                scale=self.head_dim**-0.5,
            )
            outputs.append(current.transpose(1, 2).reshape(length, VISION_DIM))
            offset = stop
        return self.proj(torch.cat(outputs))


class VisionBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(VISION_DIM, eps=1e-6)
        self.norm2 = torch.nn.LayerNorm(VISION_DIM, eps=1e-6)
        self.attn = VisionAttention()
        self.mlp = VisionMLP()

    def forward(self, x: torch.Tensor, chunk_lengths: list[int], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), chunk_lengths, cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionPatchMerger(torch.nn.Module):
    def __init__(self, *, postshuffle_norm: bool):
        super().__init__()
        merged_dim = VISION_DIM * VISION_MERGE**2
        self.postshuffle_norm = postshuffle_norm
        self.norm = torch.nn.LayerNorm(merged_dim if postshuffle_norm else VISION_DIM, eps=1e-6)
        self.linear_fc1 = torch.nn.Linear(merged_dim, merged_dim)
        self.linear_fc2 = torch.nn.Linear(merged_dim, TEXT_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.postshuffle_norm:
            x = self.norm(x.view(-1, VISION_DIM * VISION_MERGE**2))
        else:
            x = self.norm(x).view(-1, VISION_DIM * VISION_MERGE**2)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = VisionPatchEmbed()
        self.pos_embed = torch.nn.Embedding(VISION_POSITIONS, VISION_DIM)
        self.rotary_pos_emb = RotaryFrequencies(VISION_DIM // VISION_HEADS // 2, 10_000)
        self.blocks = torch.nn.ModuleList([VisionBlock() for _ in range(VISION_LAYERS)])
        self.merger = VisionPatchMerger(postshuffle_norm=False)
        self.deepstack_merger_list = torch.nn.ModuleList(
            [VisionPatchMerger(postshuffle_norm=True) for _ in VISION_DEEPSTACK_LAYERS]
        )

    def interpolate_positions(self, grid: torch.Tensor) -> torch.Tensor:
        side = int(VISION_POSITIONS**0.5)
        outputs = []
        for frames, height, width in grid.tolist():
            rows = torch.linspace(0, side - 1, height)
            columns = torch.linspace(0, side - 1, width)
            row0, column0 = rows.int(), columns.int()
            row1, column1 = (row0 + 1).clip(max=side - 1), (column0 + 1).clip(max=side - 1)
            dr, dc = rows - row0, columns - column0
            indices = torch.stack(
                (
                    (row0[:, None] * side + column0[None]).flatten(),
                    (row0[:, None] * side + column1[None]).flatten(),
                    (row1[:, None] * side + column0[None]).flatten(),
                    (row1[:, None] * side + column1[None]).flatten(),
                )
            ).to(self.pos_embed.weight.device)
            weights = torch.stack(
                (
                    ((1 - dr)[:, None] * (1 - dc)[None]).flatten(),
                    ((1 - dr)[:, None] * dc[None]).flatten(),
                    (dr[:, None] * (1 - dc)[None]).flatten(),
                    (dr[:, None] * dc[None]).flatten(),
                )
            ).to(self.pos_embed.weight.device, self.pos_embed.weight.dtype)
            positions = (self.pos_embed(indices) * weights[:, :, None]).sum(0)
            positions = positions.repeat(frames, 1)
            positions = positions.view(
                frames, height // VISION_MERGE, VISION_MERGE, width // VISION_MERGE, VISION_MERGE, VISION_DIM
            )
            outputs.append(positions.permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
        return torch.cat(outputs)

    def rotary_positions(self, grid: torch.Tensor) -> torch.Tensor:
        table = self.rotary_pos_emb(int(grid[:, 1:].max()))
        outputs = []
        for frames, height, width in grid.tolist():
            rows = torch.arange(height, device=grid.device)
            columns = torch.arange(width, device=grid.device)
            rows = rows.view(height // VISION_MERGE, VISION_MERGE)
            columns = columns.view(width // VISION_MERGE, VISION_MERGE)
            rows = rows[:, None, :, None].expand(-1, width // VISION_MERGE, -1, VISION_MERGE)
            columns = columns[None, :, None, :].expand(height // VISION_MERGE, -1, VISION_MERGE, -1)
            coordinates = torch.stack((rows, columns), dim=-1).reshape(-1, 2).repeat(frames, 1)
            outputs.append(table[coordinates].flatten(1))
        return torch.cat(outputs)

    def forward(self, pixels: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(pixels)
        x = x + self.interpolate_positions(grid)
        rotary = self.rotary_positions(grid)
        rotary = torch.cat((rotary, rotary), dim=-1)
        cos, sin = rotary.cos(), rotary.sin()
        chunk_lengths = [int(height * width) for frames, height, width in grid.tolist() for _ in range(frames)]
        deepstack = []
        for index, block in enumerate(self.blocks):
            x = block(x, chunk_lengths, cos, sin)
            if index in VISION_DEEPSTACK_LAYERS:
                deepstack.append(self.deepstack_merger_list[VISION_DEEPSTACK_LAYERS.index(index)](x))
        return self.merger(x), deepstack


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).to(dtype)


class TextRotaryEmbedding(RotaryFrequencies):
    def __init__(self):
        super().__init__(TEXT_HEAD_DIM, TEXT_ROPE_THETA)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = self.inv_freq[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        frequencies = (frequencies @ position_ids[:, :, None].float()).transpose(2, 3)
        mixed = frequencies[0].clone()
        for dimension, offset in enumerate((1, 2), start=1):
            mixed[..., offset : TEXT_MROPE_SECTIONS[dimension] * 3 : 3] = frequencies[
                dimension, ..., offset : TEXT_MROPE_SECTIONS[dimension] * 3 : 3
            ]
        embeddings = torch.cat((mixed, mixed), dim=-1)
        return embeddings.cos().to(x.dtype), embeddings.sin().to(x.dtype)


class TextAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(TEXT_DIM, TEXT_HEADS * TEXT_HEAD_DIM, bias=False)
        self.k_proj = torch.nn.Linear(TEXT_DIM, TEXT_KV_HEADS * TEXT_HEAD_DIM, bias=False)
        self.v_proj = torch.nn.Linear(TEXT_DIM, TEXT_KV_HEADS * TEXT_HEAD_DIM, bias=False)
        self.o_proj = torch.nn.Linear(TEXT_HEADS * TEXT_HEAD_DIM, TEXT_DIM, bias=False)
        self.q_norm = RMSNorm(TEXT_HEAD_DIM)
        self.k_norm = RMSNorm(TEXT_HEAD_DIM)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, length, TEXT_HEADS, TEXT_HEAD_DIM)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, length, TEXT_KV_HEADS, TEXT_HEAD_DIM)).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, TEXT_KV_HEADS, TEXT_HEAD_DIM).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        repeats = TEXT_HEADS // TEXT_KV_HEADS
        k = k[:, :, None].expand(-1, -1, repeats, -1, -1).reshape(batch, TEXT_HEADS, length, TEXT_HEAD_DIM)
        v = v[:, :, None].expand(-1, -1, repeats, -1, -1).reshape(batch, TEXT_HEADS, length, TEXT_HEAD_DIM)
        x = attention(q, k, v, scale=TEXT_HEAD_DIM**-0.5, is_causal=True)
        return self.o_proj(x.transpose(1, 2).reshape(batch, length, -1))


class TextMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(TEXT_DIM, TEXT_FFN_DIM, bias=False)
        self.up_proj = torch.nn.Linear(TEXT_DIM, TEXT_FFN_DIM, bias=False)
        self.down_proj = torch.nn.Linear(TEXT_FFN_DIM, TEXT_DIM, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TextDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TextAttention()
        self.mlp = TextMLP()
        self.input_layernorm = RMSNorm(TEXT_DIM)
        self.post_attention_layernorm = RMSNorm(TEXT_DIM)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(TEXT_VOCAB_SIZE, TEXT_DIM)
        self.layers = torch.nn.ModuleList([TextDecoderLayer() for _ in range(MINIMAX_H3_TEXT_ENCODER_LAYERS)])
        self.rotary_emb = TextRotaryEmbedding()
        self.stream_layers = False

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        visual_mask: torch.Tensor | None,
        deepstack: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        cos, sin = self.rotary_emb(x, position_ids)
        for index, layer in enumerate(self.layers):
            if self.stream_layers:
                # Leave the mmap-backed state on the host. Only one decoder layer
                # needs a CUDA copy, and we never copy its weights back to RAM.
                state = {k: v.to(x.device, x.dtype if v.is_floating_point() else v.dtype)
                         for k, v in layer.state_dict().items()}
                x = torch.func.functional_call(layer, state, (x, cos, sin), strict=True)
                del state
            else:
                x = layer(x, cos, sin)
            if deepstack is not None and index < len(deepstack):
                x[visual_mask] = x[visual_mask].clone() + deepstack[index].to(x.dtype)
        return x


class FeatureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = VisionModel()
        self.language_model = TextModel()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.language_model.embed_tokens(input_ids)
        image_mask = input_ids == IMAGE_TOKEN_ID
        video_mask = input_ids == VIDEO_TOKEN_ID
        image_deepstack = video_deepstack = None
        if pixel_values is not None:
            image_features, image_deepstack = self.visual(pixel_values, image_grid_thw)
            x[image_mask] = image_features.to(x.dtype)
        if pixel_values_videos is not None:
            video_features, video_deepstack = self.visual(pixel_values_videos, video_grid_thw)
            x[video_mask] = video_features.to(x.dtype)

        visual_mask = image_mask | video_mask
        if image_deepstack is not None and video_deepstack is not None:
            deepstack = []
            for image_features, video_features in zip(image_deepstack, video_deepstack):
                features = image_features.new_empty((int(visual_mask.sum()), TEXT_DIM))
                features[image_mask[visual_mask]] = image_features
                features[video_mask[visual_mask]] = video_features
                deepstack.append(features)
        else:
            deepstack = image_deepstack if image_deepstack is not None else video_deepstack
        return self.language_model(x, position_ids, visual_mask if deepstack is not None else None, deepstack)


class MiniMaxH3TextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FeatureModel()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        mm_token_type_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        position_ids = qwen3vl_position_ids(
            input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask
        )
        return self.model(input_ids, position_ids, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw)[
            0
        ]


def multimodal_token_type_ids(input_ids: torch.Tensor) -> torch.Tensor:
    token_types = torch.zeros_like(input_ids)
    token_types[input_ids == IMAGE_TOKEN_ID] = 1
    token_types[input_ids == VIDEO_TOKEN_ID] = 2
    return token_types


def qwen3vl_position_ids(input_ids, token_types, image_grid, video_grid, attention_mask):
    """Build the M-RoPE positions expected by Qwen3-VL."""
    if video_grid is not None:
        video_grid = torch.repeat_interleave(video_grid, video_grid[:, 0], dim=0)
        video_grid = video_grid.clone()
        video_grid[:, 0] = 1
    grid_iters = {
        1: iter(image_grid) if image_grid is not None else None,
        2: iter(video_grid) if video_grid is not None else None,
    }
    position_ids = torch.zeros(
        3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=input_ids.device
    )
    for batch_index, types in enumerate(token_types):
        mask = attention_mask[batch_index].bool()
        groups = []
        for modality, group in itertools.groupby(enumerate(types[mask].tolist()), lambda item: item[1]):
            group = list(group)
            groups.append((modality, group[0][0], group[-1][0] + 1))

        current = 0
        positions = []
        for modality, start, stop in groups:
            if modality == 0:
                length = stop - start
                positions.append(torch.arange(length, device=input_ids.device).view(1, -1).expand(3, -1) + current)
                current += length
                continue
            grid = next(grid_iters[modality])
            frames = int(grid[0])
            height = int(grid[1]) // VISION_MERGE
            width = int(grid[2]) // VISION_MERGE
            time = torch.arange(frames, device=input_ids.device)
            rows = torch.arange(height, device=input_ids.device) + current
            columns = torch.arange(width, device=input_ids.device) + current
            time, rows, columns = torch.meshgrid(time, rows, columns, indexing="ij")
            vision = torch.stack((time, rows, columns), dim=0).reshape(3, -1)
            vision[0] += current
            positions.append(vision)
            current += max(height, width)
        position_ids[:, batch_index, mask] = torch.cat(positions, dim=1)
    return position_ids


class Presentation:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.tags: list[int] = []

    def add(self, ids: list[int], tag: int) -> None:
        self.ids += ids
        self.tags += [tag] * len(ids)

    def text(self, text: str) -> None:
        self.add(self.tokenizer.encode(text, add_special_tokens=False).ids, PRESENTATION_TEXT_TAG)

    def vision(self, pad_token: str, count: int) -> None:
        start = self.tokenizer.token_to_id(VISION_START)
        pad = self.tokenizer.token_to_id(pad_token)
        end = self.tokenizer.token_to_id(VISION_END)
        self.add([start] + [pad] * count + [end], PRESENTATION_VIDEO_TAG)

    def build(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.ids, dtype=torch.long), torch.tensor(self.tags, dtype=torch.long)


def presentation_t2va(tokenizer, prompt: str):
    p = Presentation(tokenizer)
    p.text(prompt)
    return p.build()


def presentation_fl2va(tokenizer, prompt: str, image_counts):
    p = Presentation(tokenizer)
    for index, count in enumerate(image_counts, start=1):
        p.text(f"<Picture {index}>: ")
        p.vision(IMAGE_PAD, count)
    p.text(prompt)
    return p.build()


def presentation_ref2va(tokenizer, prompt: str, labels, image_counts, video_counts, video_times):
    p = Presentation(tokenizer)
    images = iter(image_counts)
    videos = iter(zip(video_counts, video_times))
    for kind, index in labels:
        if kind == "image":
            p.text(f"<Picture {index}>: ")
            p.vision(IMAGE_PAD, next(images))
        elif kind == "audio":
            p.text(f"<Audio {index}>: ")
        else:
            count, times = next(videos)
            p.text(f"<Video {index}>: ")
            for timestamp in times:
                p.text(f"<{timestamp:.1f} seconds>")
                p.vision(VIDEO_PAD, count)
    p.text(prompt)
    return p.build()


def sample_qwen_video_frames(frames):
    stride = round(MINIMAX_H3_FPS / QWEN_VIDEO_SAMPLE_FPS)
    indices = range(0, len(frames), stride)
    if len(indices) < QWEN_TEMPORAL_PATCH:
        minimum = (QWEN_TEMPORAL_PATCH - 1) * stride + 1
        raise ValueError(
            f"a reference video must contain at least {minimum} frames at {MINIMAX_H3_FPS} fps "
            f"for Qwen's temporal patch size {QWEN_TEMPORAL_PATCH}; got {len(frames)}"
        )
    times = [index / QWEN_VIDEO_SAMPLE_FPS for index in range(len(indices))]
    times += [times[-1]] * (-len(times) % QWEN_TEMPORAL_PATCH)
    block_times = [
        (times[index] + times[index + QWEN_TEMPORAL_PATCH - 1]) / 2
        for index in range(0, len(times), QWEN_TEMPORAL_PATCH)
    ]
    return [frames[index] for index in indices], block_times


def is_text_encoder_weight(key: str) -> bool:
    """Select the Qwen weights needed to produce hidden state 50."""
    prefix = "model.language_model.layers."
    if key == "lm_head.weight" or key.startswith("model.language_model.norm."):
        return False
    if key.startswith(prefix):
        return int(key[len(prefix) :].split(".", 1)[0]) < MINIMAX_H3_TEXT_ENCODER_LAYERS
    return True
