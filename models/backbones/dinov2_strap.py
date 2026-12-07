"""DINOv2 backbone with STRAP (layer-wise spatial / temporal) adapter placement.

Layer ``i`` (0-indexed) of the frozen DINOv2 encoder is wrapped as follows:

    spatial_start <= i <= spatial_end    ->  DINOSpatialAdapterLayer  (parallel spatial adapter)
    temporal_start <= i <= temporal_end  ->  DINOTemporalAdapterLayer / DINOM2ClipAdapterLayer
    otherwise                            ->  unchanged DINOv2 layer

If a layer falls in both ranges, the spatial adapter takes precedence.
Set ``spatial_start=spatial_end=None`` and ``temporal_start=0, temporal_end=L-1``
for the conventional *uniform* placement.
"""
import functools

import torch
import torch.nn as nn
from transformers import Dinov2Config, Dinov2Model

from .adapters import (TEMPORAL_ADAPTERS, Frame2FreqAdapter, M2ClipAdapter,
                       SpatialAdapter, STAdapter)


class _DINOLayerWrapper(nn.Module):
    """Re-uses the (frozen) pretrained sub-modules of a ``Dinov2Layer``."""

    def __init__(self, config: Dinov2Config, num_frames, original_layer):
        super().__init__()
        self.config = config
        self.config._attn_implementation = 'sdpa'
        self.num_frames = num_frames
        self.original_layer = original_layer
        self.attention = original_layer.attention
        self.norm1 = original_layer.norm1
        self.norm2 = original_layer.norm2
        self.layer_scale1 = original_layer.layer_scale1
        self.layer_scale2 = original_layer.layer_scale2
        self.drop_path = original_layer.drop_path
        self.mlp = original_layer.mlp

    def _attn(self, hidden_states):
        out = self.attention(self.norm1(hidden_states), output_attentions=False)[0]
        return self.layer_scale1(out)


class DINOTemporalAdapterLayer(_DINOLayerWrapper):
    """Serial temporal adapter (ST-Adapter or Frame2Freq) before attention and/or MLP."""

    def __init__(self, config, d_model, adapter_width, adapter_kernel_size,
                 adapter_pre_attn, adapter_pre_mlp, num_frames, temporal_adapter,
                 original_layer):
        super().__init__(config, num_frames, original_layer)
        if temporal_adapter == 'frame2freq':
            adapter_class = functools.partial(
                Frame2FreqAdapter, in_channels=d_model, adapter_channels=adapter_width,
                kernel_size=adapter_kernel_size, houlsby_init=False)
        else:
            adapter_class = functools.partial(
                STAdapter, in_channels=d_model, adapter_channels=adapter_width,
                kernel_size=adapter_kernel_size)
        self.adapter_pre_attn = adapter_class() if adapter_pre_attn else None
        self.adapter_pre_mlp = adapter_class() if adapter_pre_mlp else None

    def forward(self, hidden_states):
        if self.adapter_pre_attn is not None:
            hidden_states = self.adapter_pre_attn(hidden_states, self.num_frames)
        hidden_states = self.drop_path(self._attn(hidden_states)) + hidden_states
        if self.adapter_pre_mlp is not None:
            hidden_states = self.adapter_pre_mlp(hidden_states, self.num_frames)
        layer_output = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
        layer_output = self.drop_path(layer_output) + hidden_states
        return (layer_output,)


class DINOM2ClipAdapterLayer(_DINOLayerWrapper):
    """Serial M2-CLIP temporal adapter before attention and/or MLP."""

    def __init__(self, config, d_model, adapter_width, adapter_pre_attn,
                 adapter_pre_mlp, num_frames, original_layer):
        super().__init__(config, num_frames, original_layer)
        adapter_class = functools.partial(
            M2ClipAdapter, in_channels=d_model, adapter_channels=adapter_width,
            kernel_size=3, T=num_frames)
        self.adapter_pre_attn = adapter_class() if adapter_pre_attn else None
        self.adapter_pre_mlp = adapter_class() if adapter_pre_mlp else None

    def forward(self, hidden_states):
        if self.adapter_pre_attn is not None:
            hidden_states = self.adapter_pre_attn(hidden_states)
        hidden_states = self.drop_path(self._attn(hidden_states)) + hidden_states
        if self.adapter_pre_mlp is not None:
            hidden_states = self.adapter_pre_mlp(hidden_states)
        layer_output = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
        layer_output = self.drop_path(layer_output) + hidden_states
        return (layer_output,)


class DINOSpatialAdapterLayer(_DINOLayerWrapper):
    """Frame-wise spatial adapter in parallel to the MLP (AdaptFormer style)."""

    def __init__(self, config, d_model, adapter_width, num_frames, original_layer):
        super().__init__(config, num_frames, original_layer)
        self.adapter_mlp = SpatialAdapter(d_model=d_model, bottleneck=adapter_width)

    def forward(self, hidden_states):
        hidden_states = self.drop_path(self._attn(hidden_states)) + hidden_states
        adapt_x = self.adapter_mlp(hidden_states, add_residual=False)
        layer_output = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
        layer_output = layer_output + adapt_x
        layer_output = self.drop_path(layer_output) + hidden_states
        return (layer_output,)


class DINOModel(nn.Module):
    """Frozen DINOv2 + STRAP adapters. Input (B, T, C, H, W) -> video feature (B, D).

    Args:
        temporal_adapter: 'st_adapter' | 'frame2freq' | 'm2clip'.
        spatial_start, spatial_end: inclusive (0-indexed) range of layers with a
            spatial adapter, or None for no spatial adapters.
        temporal_start, temporal_end: inclusive range of layers with a temporal
            adapter, or None for no temporal adapters.
        spatial_width: bottleneck width of the spatial adapters.
        pretrained: Hugging Face model id of the DINOv2 checkpoint.
    """

    def __init__(self,
                 num_frames=16,
                 feature_dim=768,
                 input_resolution=224,
                 adapter_width=384,
                 adapter_kernel_size=(3, 1, 1),
                 adapter_pre_attn=False,
                 adapter_pre_mlp=True,
                 temporal_adapter='st_adapter',
                 spatial_start=0,
                 spatial_end=5,
                 temporal_start=6,
                 temporal_end=11,
                 spatial_width=64,
                 pretrained='facebook/dinov2-base'):
        super().__init__()
        assert temporal_adapter in TEMPORAL_ADAPTERS, temporal_adapter
        self.num_frames = num_frames
        self.feature_dim = feature_dim
        self.input_resolution = input_resolution

        self.model = Dinov2Model.from_pretrained(pretrained)
        self.config = Dinov2Config.from_pretrained(pretrained)
        self.num_channels = self.config.hidden_size
        assert self.num_channels == feature_dim, (self.num_channels, feature_dim)

        spatial_range = (spatial_start, spatial_end) \
            if spatial_start is not None and spatial_end is not None else None
        temporal_range = (temporal_start, temporal_end) \
            if temporal_start is not None and temporal_end is not None else None

        self.dino_adapted_layers = nn.ModuleList()
        for i in range(self.config.num_hidden_layers):
            base_layer = self.model.encoder.layer[i]
            kind = self.pick_layer_type(i, spatial_range, temporal_range)
            if kind == 'temporal' and temporal_adapter == 'm2clip':
                layer = DINOM2ClipAdapterLayer(
                    self.config, feature_dim, adapter_width, adapter_pre_attn,
                    adapter_pre_mlp, num_frames, base_layer)
            elif kind == 'temporal':
                layer = DINOTemporalAdapterLayer(
                    self.config, feature_dim, adapter_width, adapter_kernel_size,
                    adapter_pre_attn, adapter_pre_mlp, num_frames, temporal_adapter,
                    base_layer)
            elif kind == 'spatial':
                layer = DINOSpatialAdapterLayer(
                    self.config, feature_dim, spatial_width, num_frames, base_layer)
            else:
                layer = base_layer
            self.dino_adapted_layers.append(layer)

        # ln_pre is unused in forward; it is kept so that released checkpoints load strictly.
        self.ln_pre = nn.LayerNorm(self.num_channels)
        self.ln_post = nn.LayerNorm(self.num_channels)

    @staticmethod
    def pick_layer_type(i, spatial_range=None, temporal_range=None):
        if spatial_range is not None and spatial_range[0] <= i <= spatial_range[1]:
            return 'spatial'
        if temporal_range is not None and temporal_range[0] <= i <= temporal_range[1]:
            return 'temporal'
        return 'none'

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        hidden_states = self.model.embeddings(x)
        for layer_module in self.dino_adapted_layers:
            hidden_states = layer_module(hidden_states)[0]
        # CLS token of every frame -> LayerNorm -> temporal average
        x = self.ln_post(hidden_states[:, 0, :])
        return x.view(B, T, -1).mean(dim=1)
