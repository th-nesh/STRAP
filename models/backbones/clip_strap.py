"""CLIP ViT backbone with STRAP (layer-wise spatial / temporal) adapter placement.

Modified from https://github.com/openai/CLIP and https://github.com/linziyi96/st-adapter.

Residual block ``i`` (0-indexed) is built as follows:

    spatial_start <= i <= spatial_end    ->  SpatialAdapterBlock   (serial spatial adapter after attention)
    temporal_start <= i <= temporal_end  ->  TemporalAdapterBlock / M2ClipAdapterBlock
    otherwise                            ->  plain CLIP block (no adapter)

If a block falls in both ranges, the spatial adapter takes precedence.
"""
import functools
from collections import OrderedDict
from typing import Tuple

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import (TEMPORAL_ADAPTERS, Frame2FreqAdapter, M2ClipAdapter,
                       SpatialAdapter, STAdapter)


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class _CLIPBlock(nn.Module):
    """Pretrained CLIP residual attention block (weights are loaded later)."""

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = LayerNorm(d_model)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.size()
        H = self.attn.num_heads
        qkv = F.linear(x, weight=self.attn.in_proj_weight, bias=self.attn.in_proj_bias)
        qkv = qkv.view(B, L, H * 3, -1).permute(0, 2, 1, 3)
        q, k, v = qkv.split([H, H, H], dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 2, 1, 3).flatten(-2)
        return self.attn.out_proj(out)

    def forward(self, x: torch.Tensor, num_frames: int) -> torch.Tensor:
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TemporalAdapterBlock(_CLIPBlock):
    """Serial temporal adapter (ST-Adapter or Frame2Freq) before attention and/or MLP."""

    def __init__(self, d_model, n_head, adapter_width, adapter_kernel_size,
                 adapter_pre_attn, adapter_pre_mlp, temporal_adapter):
        super().__init__(d_model, n_head)
        if temporal_adapter == 'frame2freq':
            adapter_class = functools.partial(
                Frame2FreqAdapter, in_channels=d_model, adapter_channels=adapter_width,
                kernel_size=adapter_kernel_size, houlsby_init=True)
        else:
            adapter_class = functools.partial(
                STAdapter, in_channels=d_model, adapter_channels=adapter_width,
                kernel_size=adapter_kernel_size)
        self.adapter_pre_attn = adapter_class() if adapter_pre_attn else None
        self.adapter_pre_mlp = adapter_class() if adapter_pre_mlp else None

    def forward(self, x, num_frames):
        if self.adapter_pre_attn is not None:
            x = self.adapter_pre_attn(x, num_frames)
        x = x + self.attention(self.ln_1(x))
        if self.adapter_pre_mlp is not None:
            x = self.adapter_pre_mlp(x, num_frames)
        x = x + self.mlp(self.ln_2(x))
        return x


class M2ClipAdapterBlock(_CLIPBlock):
    """Serial M2-CLIP temporal adapter before attention and/or MLP."""

    def __init__(self, d_model, n_head, adapter_width, adapter_pre_attn,
                 adapter_pre_mlp, num_frames):
        super().__init__(d_model, n_head)
        adapter_class = functools.partial(
            M2ClipAdapter, in_channels=d_model, adapter_channels=adapter_width,
            kernel_size=3, T=num_frames)
        self.adapter_pre_attn = adapter_class() if adapter_pre_attn else None
        self.adapter_pre_mlp = adapter_class() if adapter_pre_mlp else None

    def attention(self, x):
        # M2-CLIP keeps the original nn.MultiheadAttention call.
        x = x.permute(1, 0, 2)
        x = self.attn(x, x, x, need_weights=False)[0]
        return x.permute(1, 0, 2)

    def forward(self, x, num_frames):
        if self.adapter_pre_attn is not None:
            x = self.adapter_pre_attn(x)
        x = x + self.attention(self.ln_1(x))
        if self.adapter_pre_mlp is not None:
            x = self.adapter_pre_mlp(x)
        x = x + self.mlp(self.ln_2(x))
        return x


class SpatialAdapterBlock(_CLIPBlock):
    """Frame-wise spatial adapter applied serially after attention, before the MLP."""

    def __init__(self, d_model, n_head, adapter_width):
        super().__init__(d_model, n_head)
        self.adapter_mlp = SpatialAdapter(d_model=d_model, bottleneck=adapter_width)

    def forward(self, x, num_frames):
        x = x + self.attention(self.ln_1(x))
        x = self.adapter_mlp(x)
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width, layers, heads, adapter_width, adapter_kernel_size,
                 adapter_pre_attn, adapter_pre_mlp, temporal_adapter, num_frames,
                 spatial_start, spatial_end, temporal_start, temporal_end,
                 spatial_width):
        super().__init__()
        self.width = width
        self.layers = layers
        spatial_range = (spatial_start, spatial_end) \
            if spatial_start is not None and spatial_end is not None else None
        temporal_range = (temporal_start, temporal_end) \
            if temporal_start is not None and temporal_end is not None else None

        self.resblocks = nn.ModuleList()
        for i in range(layers):
            kind = self.pick_layer_type(i, spatial_range, temporal_range)
            if kind == 'temporal' and temporal_adapter == 'm2clip':
                block = M2ClipAdapterBlock(width, heads, adapter_width, adapter_pre_attn,
                                           adapter_pre_mlp, num_frames)
            elif kind == 'temporal':
                block = TemporalAdapterBlock(width, heads, adapter_width, adapter_kernel_size,
                                             adapter_pre_attn, adapter_pre_mlp, temporal_adapter)
            elif kind == 'spatial':
                block = SpatialAdapterBlock(width, heads, spatial_width)
            else:
                block = _CLIPBlock(width, heads)
            self.resblocks.append(block)

    @staticmethod
    def pick_layer_type(i, spatial_range=None, temporal_range=None):
        if spatial_range is not None and spatial_range[0] <= i <= spatial_range[1]:
            return 'spatial'
        if temporal_range is not None and temporal_range[0] <= i <= temporal_range[1]:
            return 'temporal'
        return 'none'

    def forward(self, x: torch.Tensor, num_frames: int) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x, num_frames)
        return x


class ViT_CLIP(nn.Module):
    """Frozen CLIP ViT + STRAP adapters. Input (B, C, T, H, W) -> video feature (B, D).

    Args:
        temporal_adapter: 'st_adapter' | 'frame2freq' | 'm2clip'.
        spatial_start, spatial_end: inclusive (0-indexed) range of blocks with a
            spatial adapter, or None for no spatial adapters.
        temporal_start, temporal_end: inclusive range of blocks with a temporal
            adapter, or None for no temporal adapters.
        spatial_width: bottleneck width of the spatial adapters.
        pretrained: name of the OpenAI CLIP checkpoint passed to ``clip.load``.
    """

    def __init__(self,
                 input_resolution: int = 224,
                 patch_size: int = 16,
                 width: int = 768,
                 layers: int = 12,
                 heads: int = 12,
                 adapter_width: int = 384,
                 adapter_kernel_size: Tuple[int, int, int] = (3, 1, 1),
                 adapter_pre_attn: bool = False,
                 adapter_pre_mlp: bool = True,
                 temporal_adapter: str = 'st_adapter',
                 num_frames: int = 16,
                 spatial_start=0,
                 spatial_end=3,
                 temporal_start=4,
                 temporal_end=11,
                 spatial_width: int = 64,
                 pretrained: str = 'ViT-B/16'):
        super().__init__()
        assert temporal_adapter in TEMPORAL_ADAPTERS, temporal_adapter
        self.input_resolution = input_resolution
        self.layers = layers
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width,
                               kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(
            width, layers, heads, adapter_width, adapter_kernel_size,
            adapter_pre_attn, adapter_pre_mlp, temporal_adapter, num_frames,
            spatial_start, spatial_end, temporal_start, temporal_end, spatial_width)
        self.ln_post = LayerNorm(width)
        self.init_weights(pretrained)

    def init_weights(self, pretrained):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        # All Linear layers (including the adapters' projections) are re-initialised,
        # then the pretrained CLIP weights are loaded on top.
        self.apply(_init_weights)
        clip_model, _ = clip.load(pretrained, device="cpu")
        pretrain_dict = clip_model.visual.state_dict()
        del clip_model
        del pretrain_dict['proj']
        msg = self.load_state_dict(pretrain_dict, strict=False)
        unexpected = msg.unexpected_keys
        missing_backbone = [k for k in msg.missing_keys if 'adapter' not in k]
        assert not unexpected and not missing_backbone, (unexpected, missing_backbone)
        print(f"=> loaded OpenAI CLIP '{pretrained}' "
              f"({len(msg.missing_keys)} adapter parameters newly initialised)")

    def forward(self, x: torch.Tensor):
        B, T = x.size(0), x.size(2)
        x = x.permute(0, 2, 1, 3, 4).flatten(0, 1)
        x = self.conv1(x)
        spatial_size = tuple(x.size()[2:])
        x = x.flatten(-2).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.view(1, 1, -1).expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)

        x = self.transformer(x, T)

        x = x.contiguous().view(B, T, spatial_size[0] * spatial_size[1] + 1, x.size(-1))
        x = x[:, :, 0, :].mean(dim=1)    # CLS token averaged over frames
        return self.ln_post(x)
