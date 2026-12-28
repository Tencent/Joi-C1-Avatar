# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 video and audio autoencoders."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

from .attention import attention

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

# fmt: off
VIDEO_LATENTS_MEAN = [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
                      -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
                      -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
                      -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
                      -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                      -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
VIDEO_LATENTS_STD = [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
                     1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
                     0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
                     0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
                     2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
                     3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]
AUDIO_LATENTS_MEAN = [-0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373,
                      0.08179686214561671, -0.35782641352446604, 0.040623809960919084, -0.01552534501956604,
                      -0.223362481667332, 0.1821006842509091, 0.2941778783780663, -0.07901167601970885,
                      -0.056815072777201, -0.3699028221860095, -0.31616315591624855, 0.5905951377425391,
                      -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
                      -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344,
                      0.02868032184767538, -0.21217779266454084, -0.1678263169941987, 0.3221287889040614,
                      -0.1223055851554907, 0.4356604928128464, -0.0502599202236253, 0.3979258376211797]
AUDIO_LATENTS_STD = [1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828,
                     1.6390226546605453, 2.7788298348882177, 1.7659090095747236, 1.6199757612137327,
                     2.6336525640336896, 1.8539356672817833, 2.5056497896915633, 1.811019237886178,
                     1.9579657790720237, 1.6685498243529284, 1.4922469314453364, 3.298670198067373,
                     1.9491804496832168, 1.8720003270431442, 1.8334080103291832, 1.6488070416529093,
                     1.6176957696319716, 1.9131449234774398, 1.5695245398428617, 1.6943659940415912,
                     1.8318420762504692, 1.5540637421583379, 1.9344930328968526, 1.599198216109855,
                     1.718045989838149, 1.6307219190837705, 1.8661226051202384, 1.5613768203168363]
# fmt: on


def channel_stats(values, tensor: torch.Tensor) -> torch.Tensor:
    return torch.tensor(values, device=tensor.device, dtype=torch.float32).view(1, -1, *([1] * (tensor.ndim - 2)))


def randn_like_shape(tensor: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    if generator is not None and generator.device.type != tensor.device.type:
        return torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype).to(tensor.device)
    return torch.randn(tensor.shape, generator=generator, device=tensor.device, dtype=tensor.dtype)


class DiagonalGaussianDistribution:
    def __init__(self, moments: torch.Tensor) -> None:
        self.mean, self.logvar = moments.chunk(2, dim=1)
        self.logvar = self.logvar.clamp(-30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def mode(self) -> torch.Tensor:
        return self.mean

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.mean + self.std * randn_like_shape(self.mean, generator)


class VideoCausalConv3d(nn.Conv3d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        spatial_padding: int = 0,
        temporal_padding: int = 0,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0)
        self.spatial_padding = spatial_padding
        self.temporal_padding = temporal_padding
        self.spatial_padding_mode = spatial_padding_mode

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_padding:
            padding = self.spatial_padding
            hidden_states = F.pad(
                hidden_states, (padding, padding, padding, padding, 0, 0), mode=self.spatial_padding_mode
            )
        if self.temporal_padding:
            hidden_states = F.pad(hidden_states, (0, 0, 0, 0, self.temporal_padding, 0))
        return F.conv3d(hidden_states, self.weight, self.bias, self.stride, dilation=self.dilation)


class VideoGroupNorm(nn.GroupNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 1, 3, 4).contiguous()
        hidden_states = hidden_states.view(batch * frames, channels, 1, height, width)
        hidden_states = super().forward(hidden_states)
        hidden_states = hidden_states.view(batch, frames, channels, height, width)
        return hidden_states.permute(0, 2, 1, 3, 4).contiguous()


class VideoResnetBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels, norm_num_groups, norm_eps, spatial_padding_mode) -> None:
        super().__init__()
        self.norm1 = VideoGroupNorm(norm_num_groups, in_channels, eps=norm_eps)
        self.conv1 = VideoCausalConv3d(
            in_channels,
            out_channels,
            3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.norm2 = VideoGroupNorm(norm_num_groups, out_channels, eps=norm_eps)
        self.conv2 = VideoCausalConv3d(
            out_channels,
            out_channels,
            3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.conv_shortcut = VideoCausalConv3d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.conv1(F.silu(self.norm1(hidden_states)))
        hidden_states = self.conv2(F.silu(self.norm2(hidden_states)))
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return residual + hidden_states


class VideoDownsample3d(nn.Module):
    def __init__(self, channels, temporal_stride, spatial_stride, spatial_padding_mode) -> None:
        super().__init__()
        self.spatial_stride = spatial_stride
        self.spatial_padding_mode = spatial_padding_mode
        self.conv = VideoCausalConv3d(
            channels,
            channels,
            3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_stride == 2:
            hidden_states = F.pad(hidden_states, (0, 1, 0, 1, 0, 0), mode=self.spatial_padding_mode)
        return self.conv(hidden_states)


class VideoDownBlock3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_layers,
        temporal_downsample_factor,
        spatial_downsample_factor,
        norm_num_groups,
        norm_eps,
        spatial_padding_mode,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                VideoResnetBlock3d(
                    in_channels if index == 0 else out_channels,
                    out_channels,
                    norm_num_groups,
                    norm_eps,
                    spatial_padding_mode,
                )
                for index in range(num_layers)
            ]
        )
        self.downsamplers = None
        if temporal_downsample_factor * spatial_downsample_factor > 1:
            self.downsamplers = nn.ModuleList(
                [
                    VideoDownsample3d(
                        out_channels, temporal_downsample_factor, spatial_downsample_factor, spatial_padding_mode
                    )
                ]
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class VideoEncoder3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        block_out_channels,
        layers_per_block,
        spatial_downsample_factors,
        temporal_downsample_factors,
        norm_num_groups,
        norm_eps,
        spatial_padding_mode,
    ) -> None:
        super().__init__()
        self.conv_in = VideoCausalConv3d(
            in_channels,
            block_out_channels[0],
            3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        block_in_channels = (block_out_channels[0],) + tuple(block_out_channels[:-1])
        self.down_blocks = nn.ModuleList(
            [
                VideoDownBlock3d(
                    block_in_channels[index],
                    block_out_channels[index],
                    layers_per_block,
                    temporal_downsample_factors[index],
                    spatial_downsample_factors[index],
                    norm_num_groups,
                    norm_eps,
                    spatial_padding_mode,
                )
                for index in range(len(block_out_channels))
            ]
        )
        self.norm_out = VideoGroupNorm(norm_num_groups, block_out_channels[-1], eps=norm_eps)
        self.conv_out = VideoCausalConv3d(
            block_out_channels[-1],
            out_channels,
            3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        for block in self.down_blocks:
            hidden_states = block(hidden_states)
        return self.conv_out(F.silu(self.norm_out(hidden_states)))


class VideoRope(nn.Module):
    def __init__(self, dim: int, theta: float = 100.0) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq", 1.0 / theta ** torch.arange(0, 1, 6 / dim, dtype=torch.float32), persistent=False
        )

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = 2.0 * math.pi * position_ids[:, :, :, None] * self.inv_freq[None, None, None]
        angles = angles.flatten(2, 3).tile(2).unsqueeze(2)
        return angles.cos(), angles.sin()


class VideoAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = heads * dim_head
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim), nn.Dropout(0.0)])

    def forward(self, hidden_states: torch.Tensor, rope) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(2, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(2, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(2, (self.heads, -1))
        with torch.autocast(hidden_states.device.type, enabled=False):
            query = self.norm_q(query.float()).to(query.dtype)
            key = self.norm_k(key.float()).to(key.dtype)

        cos, sin = (tensor.to(query.dtype) for tensor in rope)
        rotary_dim = cos.shape[-1]
        rotated_query, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
        rotated_key, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
        query_first, query_second = rotated_query.chunk(2, dim=-1)
        key_first, key_second = rotated_key.chunk(2, dim=-1)
        query = torch.cat(
            (rotated_query * cos + torch.cat((-query_second, query_first), dim=-1) * sin, query_pass), dim=-1
        )
        key = torch.cat((rotated_key * cos + torch.cat((-key_second, key_first), dim=-1) * sin, key_pass), dim=-1)
        hidden_states = attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        ).transpose(1, 2)
        return self.to_out[0](hidden_states.flatten(2, 3))


class VideoSwiGLU(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * F.silu(gate)


class VideoFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int) -> None:
        super().__init__()
        self.net = nn.ModuleList([VideoSwiGLU(dim, dim * mult), nn.Dropout(0.0), nn.Linear(dim * mult, dim)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            hidden_states = layer(hidden_states)
        return hidden_states


class VideoTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, ffn_mult: int, eps: float) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.attn = VideoAttention(dim, heads, dim_head, eps)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ff = VideoFeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))

    def forward(self, hidden_states: torch.Tensor, rope) -> torch.Tensor:
        with torch.autocast(hidden_states.device.type, enabled=False):
            norm = self.norm1(hidden_states.float()).to(hidden_states.dtype)
        hidden_states = hidden_states + self.attn(norm, rope) * self.scale1
        with torch.autocast(hidden_states.device.type, enabled=False):
            norm = self.norm2(hidden_states.float()).to(hidden_states.dtype)
        return hidden_states + self.ff(norm) * self.scale2


class VideoDecoder3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        patch_size,
        patch_size_t,
        num_layers,
        num_attention_heads,
        attention_head_dim,
        num_register_tokens,
        ffn_mult,
        rope_theta,
        rope_dim_ratio,
        norm_eps,
    ) -> None:
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens
        self.rope = VideoRope(int(attention_head_dim * rope_dim_ratio), rope_theta)
        self.proj_in = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim))
        self.transformer_blocks = nn.ModuleList(
            [
                VideoTransformerBlock(dim, num_attention_heads, attention_head_dim, ffn_mult, norm_eps)
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, eps=norm_eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(batch, frames * height * width, channels)
        hidden_states = self.proj_in(hidden_states)
        num_patches = hidden_states.shape[1]
        hidden_states = torch.cat(
            (
                hidden_states,
                self.register_tokens.expand(batch, -1, -1),
                torch.zeros_like(hidden_states[:, :1]),
            ),
            dim=1,
        )
        axes = [
            2.0 * (torch.arange(0.5, size, device=hidden_states.device) / size) - 1.0
            for size in (frames, height, width)
        ]
        position_ids = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 2)
        position_ids = position_ids.unsqueeze(0).expand(batch, -1, -1)
        suffix = position_ids.new_zeros((batch, self.num_register_tokens + 1, 3))
        rope = self.rope(torch.cat((position_ids, suffix), dim=1))
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, rope)
        hidden_states = self.proj_out(self.norm_out(hidden_states))[:, :num_patches]
        hidden_states = hidden_states.view(
            batch, frames, height, width, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return hidden_states.reshape(
            batch, self.out_channels, frames * self.patch_size_t, height * self.patch_size, width * self.patch_size
        )


class MiniMaxH3VideoVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        latent_channels: int = 24,
        block_out_channels=(128, 256, 256, 512, 512, 1024),
        layers_per_block: int = 2,
        spatial_downsample_factors=(2, 2, 2, 2, 1, 1),
        temporal_downsample_factors=(1, 2, 2, 1, 1, 1),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
        decoder_num_layers: int = 36,
        decoder_num_attention_heads: int = 32,
        decoder_attention_head_dim: int = 64,
        decoder_num_register_tokens: int = 4,
        decoder_ffn_mult: int = 4,
        decoder_rope_theta: float = 100.0,
        decoder_rope_dim_ratio: float = 0.75,
        decoder_norm_eps: float = 1e-5,
        clip_length: int = 17,
        token_drop: int = 3,
        latents_mean=VIDEO_LATENTS_MEAN,
        latents_std=VIDEO_LATENTS_STD,
    ) -> None:
        super().__init__()
        self.latents_mean = tuple(latents_mean)
        self.latents_std = tuple(latents_std)
        self.clip_length = clip_length
        self.token_drop = token_drop
        self.spatial_compression_ratio = math.prod(spatial_downsample_factors)
        self.temporal_compression_ratio = math.prod(temporal_downsample_factors)
        self.encoder = VideoEncoder3d(
            in_channels,
            2 * latent_channels,
            tuple(block_out_channels),
            layers_per_block,
            tuple(spatial_downsample_factors),
            tuple(temporal_downsample_factors),
            norm_num_groups,
            norm_eps,
            spatial_padding_mode,
        )
        self.quant_conv = nn.Conv3d(2 * latent_channels, 2 * latent_channels, 1)
        self.post_quant_conv = nn.Conv3d(latent_channels, latent_channels, 1)
        self.decoder = VideoDecoder3d(
            latent_channels,
            out_channels,
            self.spatial_compression_ratio,
            self.temporal_compression_ratio,
            decoder_num_layers,
            decoder_num_attention_heads,
            decoder_attention_head_dim,
            decoder_num_register_tokens,
            decoder_ffn_mult,
            decoder_rope_theta,
            decoder_rope_dim_ratio,
            decoder_norm_eps,
        )
        self.frame_pre_padding = (-clip_length) % self.temporal_compression_ratio
        self.tokens_chunk_size = math.ceil(clip_length / self.temporal_compression_ratio)
        self.token_overlap = (-token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(
            self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding,
            0,
        )
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_overlap_height = 64
        self.tile_sample_min_overlap_width = 64

    def enable_tiling(self, tile_size: int | None = 256, tile_overlap: int = 64) -> None:
        self.tile_sample_min_height = self.tile_sample_min_width = tile_size
        self.tile_sample_min_overlap_height = self.tile_sample_min_overlap_width = tile_overlap

    def split_tiles(self, length: int, tile_size: int | None, min_overlap: int):
        if tile_size is None or tile_size >= length:
            return [0], [length], []
        num_tiles = math.ceil(length / tile_size)
        while tile_size * num_tiles - min_overlap * (num_tiles - 1) < length:
            num_tiles += 1
        overlaps = [min_overlap] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - length
        for index in range(remaining // self.spatial_compression_ratio):
            overlaps[index % (num_tiles - 1)] += self.spatial_compression_ratio
        starts = [0]
        for overlap in overlaps:
            starts.append(starts[-1] + tile_size - overlap)
        return starts, [tile_size] * num_tiles, overlaps

    @staticmethod
    def blend(left: torch.Tensor, right: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        extent = min(left.shape[dim], right.shape[dim], extent)
        positions = torch.arange(extent, device=right.device, dtype=right.dtype)
        shape = [1] * left.ndim
        shape[dim] = extent
        left_weight = (1.0 - positions / extent).view(shape)
        right_weight = (positions / extent).view(shape)
        left_slice = [slice(None)] * left.ndim
        left_slice[dim] = slice(-extent, None)
        right_slice = [slice(None)] * right.ndim
        right_slice[dim] = slice(0, extent)
        blended = left[tuple(left_slice)] * left_weight + right[tuple(right_slice)] * right_weight
        if extent == right.shape[dim]:
            return blended
        right_slice[dim] = slice(extent, None)
        return torch.cat((blended, right[tuple(right_slice)]), dim=dim)

    def stitch_tiles(self, tiles, height_overlaps, width_overlaps):
        result_rows = []
        for row_index, row in enumerate(tiles):
            result_row = []
            for column_index, tile in enumerate(row):
                if row_index:
                    tile = self.blend(tiles[row_index - 1][column_index], tile, height_overlaps[row_index - 1], -2)
                if column_index:
                    tile = self.blend(row[column_index - 1], tile, width_overlaps[column_index - 1], -1)
                if row_index < len(tiles) - 1:
                    tile = tile[..., : -height_overlaps[row_index], :]
                if column_index < len(row) - 1:
                    tile = tile[..., :, : -width_overlaps[column_index]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def encode_clip(self, sample: torch.Tensor) -> torch.Tensor:
        height_starts, height_sizes, height_overlaps = self.split_tiles(
            sample.shape[-2], self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        width_starts, width_sizes, width_overlaps = self.split_tiles(
            sample.shape[-1], self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = []
        for top, height in zip(height_starts, height_sizes):
            row = []
            for left, width in zip(width_starts, width_sizes):
                tile = sample[..., top : top + height, left : left + width]
                row.append(self.quant_conv(self.encoder(tile)))
            tiles.append(row)
        height_overlaps = [value // self.spatial_compression_ratio for value in height_overlaps]
        width_overlaps = [value // self.spatial_compression_ratio for value in width_overlaps]
        return self.stitch_tiles(tiles, height_overlaps, width_overlaps)

    def decode_clip(self, latents: torch.Tensor) -> torch.Tensor:
        height = latents.shape[-2] * self.spatial_compression_ratio
        width = latents.shape[-1] * self.spatial_compression_ratio
        height_starts, height_sizes, height_overlaps = self.split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        width_starts, width_sizes, width_overlaps = self.split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        ratio = self.spatial_compression_ratio
        tiles = []
        for top, tile_height in zip(height_starts, height_sizes):
            row = []
            for left, tile_width in zip(width_starts, width_sizes):
                tile = latents[
                    ...,
                    top // ratio : top // ratio + tile_height // ratio,
                    left // ratio : left // ratio + tile_width // ratio,
                ]
                row.append(self.decoder(self.post_quant_conv(tile)))
            tiles.append(row)
        return self.stitch_tiles(tiles, height_overlaps, width_overlaps)

    def encode_chunks(self, sample: torch.Tensor) -> torch.Tensor:
        frames = sample.shape[2]
        if frames == 1:
            return self.encode_clip(sample)
        if frames % self.clip_length:
            padding = sample[:, :, -1:].repeat(1, 1, (-frames) % self.clip_length, 1, 1)
            sample = torch.cat((sample, padding), dim=2)
        moments = torch.cat([self.encode_clip(clip) for clip in sample.split(self.clip_length, dim=2)], dim=2)
        return moments[:, :, : -self.token_drop] if self.token_drop else moments

    def decode_chunks(self, latents: torch.Tensor) -> torch.Tensor:
        chunk_tokens = self.tokens_chunk_size
        temporal_ratio = self.temporal_compression_ratio
        chunk_frames = chunk_tokens * temporal_ratio
        num_tokens = latents.shape[2] + self.token_drop
        pad_tokens = (-num_tokens) % chunk_tokens
        num_chunks = (num_tokens + pad_tokens) // chunk_tokens - int(self.token_drop > 0)
        if pad_tokens:
            latents = torch.cat((latents, latents[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)), dim=2)
        decoded_chunks = []
        overlap = None
        for index in range(num_chunks):
            start = index * chunk_tokens
            clip = self.decode_clip(latents[:, :, start : start + chunk_tokens + self.token_overlap])
            for part in range(int(self.token_drop > 0) + 1):
                frame_start = part * chunk_frames
                chunk = clip[:, :, frame_start : frame_start + chunk_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if part == 0:
                    if overlap is not None:
                        chunk = self.blend(overlap, chunk, self.frame_overlap, -3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)
        decoded = torch.cat(decoded_chunks, dim=2)
        if pad_tokens:
            intra_tail = self.clip_length % temporal_ratio
            tokens_before_pad = latents.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail if intra_tail and (tokens_before_pad + offset) % chunk_tokens == 0 else temporal_ratio
                for offset in range(pad_tokens)
            )
            decoded = decoded[:, :, :-pad_frames]
        return decoded

    def encode(self, sample: torch.Tensor) -> DiagonalGaussianDistribution:
        return DiagonalGaussianDistribution(self.encode_chunks(sample.float()))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decode_chunks(latents.float())

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor, tile_size=256, tile_overlap=64):
        self.enable_tiling(tile_size, tile_overlap)
        mean = channel_stats(PIXEL_MEAN, video)
        std = channel_stats(PIXEL_STD, video)
        posterior = self.encode((video.float() - mean) / std)
        generator = torch.Generator().manual_seed(42)
        latents = posterior.sample(generator=generator).to(torch.float16).float().cpu()
        mean = channel_stats(self.latents_mean, latents)
        std = channel_stats(self.latents_std, latents)
        return (latents - mean) / std

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor, tile_size=256, tile_overlap=64):
        self.enable_tiling(tile_size, tile_overlap)
        mean = channel_stats(self.latents_mean, latents)
        std = channel_stats(self.latents_std, latents)
        video = self.decode(latents.float() * std + mean)
        mean = channel_stats(PIXEL_MEAN, video)
        std = channel_stats(PIXEL_STD, video)
        return (video.float() * std + mean).clamp(0, 1)


class AudioDiagonalGaussianDistribution:
    def __init__(self, mean: torch.Tensor, logs: torch.Tensor) -> None:
        self.mean = mean
        self.logs = logs
        self.std = logs.exp()

    def mode(self) -> torch.Tensor:
        return self.mean

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.mean + self.std * randn_like_shape(self.mean, generator)


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    half_size = kernel_size // 2
    attenuation = 2.285 * (half_size - 1) * math.pi * (4 * half_width) + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    if kernel_size % 2 == 0:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size
    kernel = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    return (kernel / kernel.sum()).view(1, 1, kernel_size)


class AudioSnake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * hidden_states).pow(2)


class AudioSnakeBeta(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.exp().view(1, -1, 1)
        beta = self.beta.exp().view(1, -1, 1)
        return hidden_states + (beta + 1e-9).reciprocal() * torch.sin(alpha * hidden_states).pow(2)


class AudioLowPassFilter1d(nn.Module):
    def __init__(self, cutoff: float, half_width: float, stride: int, kernel_size: int) -> None:
        super().__init__()
        self.pad_left = kernel_size // 2 - int(kernel_size % 2 == 0)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        channels = hidden_states.shape[1]
        hidden_states = F.pad(hidden_states, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)


class AudioUpsample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12) -> None:
        super().__init__()
        self.ratio = ratio
        self.stride = ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        self.register_buffer("filter", kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, kernel_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        channels = hidden_states.shape[1]
        hidden_states = F.pad(hidden_states, (self.pad, self.pad), mode="replicate")
        hidden_states = self.ratio * F.conv_transpose1d(
            hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels
        )
        return hidden_states[..., self.pad_left : -self.pad_right]


class AudioDownsample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12) -> None:
        super().__init__()
        self.lowpass = AudioLowPassFilter1d(0.5 / ratio, 0.6 / ratio, ratio, kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lowpass(hidden_states)


class AudioActivation1d(nn.Module):
    def __init__(self, activation: nn.Module) -> None:
        super().__init__()
        self.act = activation
        self.upsample = AudioUpsample1d()
        self.downsample = AudioDownsample1d()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(hidden_states)))


class AudioResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            AudioSnake1d(dim),
            weight_norm(nn.Conv1d(dim, dim, 7, dilation=dilation, padding=3 * dilation)),
            AudioSnake1d(dim),
            weight_norm(nn.Conv1d(dim, dim, 1)),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = self.block(hidden_states)
        padding = (hidden_states.shape[-1] - residual.shape[-1]) // 2
        if padding:
            hidden_states = hidden_states[..., padding:-padding]
        return hidden_states + residual


class AudioEncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            AudioResidualUnit(dim // 2, 1),
            AudioResidualUnit(dim // 2, 3),
            AudioResidualUnit(dim // 2, 9),
            AudioSnake1d(dim // 2),
            weight_norm(nn.Conv1d(dim // 2, dim, 2 * stride, stride=stride, padding=math.ceil(stride / 2))),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.block(hidden_states)


class AudioEncoder(nn.Module):
    def __init__(self, dim: int, rates, latent_dim: int) -> None:
        super().__init__()
        layers = [weight_norm(nn.Conv1d(1, dim, 7, padding=3))]
        for rate in rates:
            dim *= 2
            layers.append(AudioEncoderBlock(dim, rate))
        layers.extend((AudioSnake1d(dim), weight_norm(nn.Conv1d(dim, latent_dim, 3, padding=1))))
        self.block = nn.Sequential(*layers)
        left = right = 0
        hop = 1
        for layer in self.block.modules():
            if isinstance(layer, nn.Conv1d):
                left += layer.padding[0] * hop
                right += ((layer.kernel_size[0] - 1) * layer.dilation[0] - layer.padding[0]) * hop
                hop *= layer.stride[0]
        self.context_steps = math.ceil(max(left, right) / hop)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.block(hidden_states)


class AudioGeGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        return self.w2(self.act(self.w0(hidden_states)) * self.w1(hidden_states))


class AudioCausalAttention(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(in_dim))
        self.v_bias = nn.Parameter(torch.zeros(in_dim))
        self.register_buffer("zero_k_bias", torch.zeros(in_dim))
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, hidden_states: torch.Tensor, kv_cache=None) -> torch.Tensor:
        batch, sequence, _ = hidden_states.shape
        qkv = F.linear(hidden_states, self.qkv.weight, torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
        query, key, value = qkv.reshape(batch, sequence, 3, self.num_heads, self.head_dim).unbind(2)
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        if kv_cache is None:
            hidden_states = attention(query, key, value, is_causal=True).transpose(1, 2)
        else:
            current = (key, value)
            if kv_cache:
                key = torch.cat([entry[0] for entry in kv_cache] + [key], dim=2)
                value = torch.cat([entry[1] for entry in kv_cache] + [value], dim=2)
            positions = torch.arange(key.shape[2], device=key.device)
            mask = positions[None, :] <= positions[-sequence:, None]
            hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=mask).transpose(1, 2)
            kv_cache.append(current)
        hidden_states = hidden_states.mean(dim=2)
        return self.proj(F.adaptive_avg_pool1d(hidden_states, self.out_dim))


class AudioAttentionProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = AudioCausalAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = AudioGeGLU(out_dim, out_dim * 2)

    def forward(self, hidden_states: torch.Tensor, kv_cache=None) -> torch.Tensor:
        hidden_states = self.proj(self.norm3(hidden_states)) + self.attn(self.norm1(hidden_states), kv_cache)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class AudioAMPBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels, channels, kernel_size, dilation=dilation, padding=(kernel_size - 1) * dilation // 2
                    )
                )
                for dilation in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=(kernel_size - 1) // 2))
                for _ in dilations
            ]
        )
        self.activations = nn.ModuleList(
            [AudioActivation1d(AudioSnakeBeta(channels)) for _ in range(2 * len(dilations))]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, self.activations[::2], self.activations[1::2]):
            hidden_states = hidden_states + conv2(act2(conv1(act1(hidden_states))))
        return hidden_states


class AudioDecoder(nn.Module):
    def __init__(self, in_channels, dim, rates, kernel_sizes, resblock_kernel_sizes, resblock_dilation_sizes) -> None:
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(rates)
        self.conv_pre = weight_norm(nn.Conv1d(in_channels, dim, 7, padding=3))
        self.ups = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        weight_norm(
                            nn.ConvTranspose1d(
                                dim // (2**index),
                                dim // (2 ** (index + 1)),
                                kernel,
                                rate,
                                padding=(kernel - rate) // 2,
                            )
                        )
                    ]
                )
                for index, (rate, kernel) in enumerate(zip(rates, kernel_sizes))
            ]
        )
        self.resblocks = nn.ModuleList()
        for index in range(self.num_upsamples):
            channels = dim // (2 ** (index + 1))
            for kernel, dilations in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(AudioAMPBlock(channels, kernel, dilations))
        self.activation_post = AudioActivation1d(AudioSnakeBeta(channels))
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3, bias=False))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_pre(hidden_states)
        for index in range(self.num_upsamples):
            hidden_states = self.ups[index][0](hidden_states)
            residual = sum(
                (
                    self.resblocks[index * self.num_kernels + offset](hidden_states)
                    for offset in range(self.num_kernels)
                ),
                start=torch.zeros_like(hidden_states),
            )
            hidden_states = residual / self.num_kernels
        hidden_states = self.conv_post(self.activation_post(hidden_states))
        return hidden_states.clamp(-1.0, 1.0)


AUDIO_ENCODER_RATES = (2, 4, 4, 5, 5)
AUDIO_HOP_LENGTH = math.prod(AUDIO_ENCODER_RATES)


class MiniMaxH3AudioVAE(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates=AUDIO_ENCODER_RATES,
        latent_dim: int = 2048,
        latent_channels: int = 32,
        num_attention_heads: int = 8,
        decoder_dim: int = 1024,
        decoder_rates=(5, 5, 2, 2, 2, 2, 2),
        decoder_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        sampling_rate: int = 32000,
        latents_mean=AUDIO_LATENTS_MEAN,
        latents_std=AUDIO_LATENTS_STD,
    ) -> None:
        super().__init__()
        self.hop_length = math.prod(encoder_rates)
        self.sampling_rate = sampling_rate
        self.latents_mean = tuple(latents_mean)
        self.latents_std = tuple(latents_std)
        self.encoder = AudioEncoder(encoder_dim, tuple(encoder_rates), latent_dim)
        self.pre_block = AudioAttentionProjection(latent_dim, latent_channels, num_attention_heads)
        self.mean_proj = nn.Conv1d(latent_channels, latent_channels, 1)
        self.logs_proj = nn.Conv1d(latent_channels, latent_channels, 1)
        self.dec_in_proj = nn.Conv1d(latent_channels, latent_dim, 1)
        self.decoder = AudioDecoder(
            latent_dim,
            decoder_dim,
            tuple(decoder_rates),
            tuple(decoder_kernel_sizes),
            tuple(resblock_kernel_sizes),
            tuple(tuple(values) for values in resblock_dilation_sizes),
        )

    def encode(self, sample: torch.Tensor) -> AudioDiagonalGaussianDistribution:
        right_pad = (-sample.shape[-1]) % self.hop_length
        if right_pad:
            sample = F.pad(sample, (0, right_pad))
        hidden_states = self.encoder(sample.float())
        hidden_states = self.pre_block(hidden_states.transpose(1, 2)).transpose(1, 2)
        return AudioDiagonalGaussianDistribution(self.mean_proj(hidden_states), self.logs_proj(hidden_states))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.dec_in_proj(latents.float()))

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        convolution = self.encode_audio_convolution(waveform)
        return self.encode_audio_chunk(waveform, slice(None), None, convolution=convolution)

    @torch.no_grad()
    def encode_audio_convolution(self, waveform: torch.Tensor) -> torch.Tensor:
        waveform = F.pad(waveform, (0, (-waveform.shape[-1]) % self.hop_length))
        return self.encoder(waveform[:, None].float())

    @torch.no_grad()
    def encode_audio_chunk(self, waveform, latent_slice, kv_cache, *, convolution=None):
        if convolution is None:
            convolution = self.encode_audio_convolution(waveform)
        hidden = convolution[:, :, latent_slice]
        hidden = self.pre_block(hidden.transpose(1, 2), kv_cache).transpose(1, 2)
        latents = self.mean_proj(hidden).float()
        mean = channel_stats(self.latents_mean, latents)
        std = channel_stats(self.latents_std, latents)
        return (latents - mean) / std

    @torch.no_grad()
    def decode_audio(self, latents: torch.Tensor) -> torch.Tensor:
        mean = channel_stats(self.latents_mean, latents)
        std = channel_stats(self.latents_std, latents)
        waveform = self.decode(latents.float() * std + mean)
        return waveform.transpose(0, 1).float()
