"""Adapter modules used by STRAP.

STRAP does not introduce a new adapter: it only decides *where* the adapters
below are placed.

Spatial adapter (frame-wise, no cross-frame interaction):
    SpatialAdapter            AdaptFormer-style bottleneck

Temporal adapters (the temporal module of each base method is kept unchanged):
    STAdapter                 ST-Adapter  (depth-wise 3D conv)
    Frame2FreqAdapter         Frame2Freq  (temporal conv + multi-scale FFT conv)
    M2ClipAdapter             M2-CLIP     (temporal conv + temporal-difference branch)

All temporal adapters take tokens of shape (B*T, 1 + H*W, C) and return the
same shape. Only patch tokens are modified; the CLS token is passed through.
"""
import math

import torch
import torch.nn as nn

# Depth-wise 3D/1D convolutions are run with cuDNN disabled (as in ST-Adapter).
DWCONV3D_DISABLE_CUDNN = True


def truncated_normal_(tensor, mean=0.0, std=0.01, trunc_std=0.02):
    """Houlsby initialisation: N(0, std^2) truncated at +-trunc_std."""
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < trunc_std) & (tmp > -trunc_std)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.mul_(std).add_(mean)
    return tensor


# ---------------------------------------------------------------------------
# Spatial adapter
# ---------------------------------------------------------------------------
class SpatialAdapter(nn.Module):
    """Bottleneck adapter applied independently to every frame (AdaptFormer)."""

    def __init__(self, d_model, bottleneck, dropout=0.1, adapter_scalar=0.1):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck
        self.scale = float(adapter_scalar)
        self.dropout = dropout

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        # LoRA-style init: the adapter starts as an identity mapping.
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        down = self.non_linear_func(self.down_proj(x))
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down) * self.scale
        return up + residual if add_residual else up


# ---------------------------------------------------------------------------
# ST-Adapter
# ---------------------------------------------------------------------------
class STAdapter(nn.Module):
    """ST-Adapter: fc -> depth-wise 3D conv over (T, H, W) -> fc."""

    def __init__(self, in_channels, adapter_channels, kernel_size):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv3d(
            adapter_channels, adapter_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=tuple(x // 2 for x in kernel_size),
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        nn.init.constant_(self.conv.weight, 0.)
        nn.init.constant_(self.conv.bias, 0.)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)

    def forward(self, x, T):
        BT, L, C = x.size()
        B = BT // T
        Ca = self.conv.in_channels
        H = W = round(math.sqrt(L - 1))
        assert L - 1 == H * W
        x_id = x
        x = x[:, 1:, :]
        x = self.fc1(x)
        x = x.view(B, T, H, W, Ca).permute(0, 4, 1, 2, 3).contiguous()

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and False
        x = self.conv(x)
        torch.backends.cudnn.enabled = cudnn_enabled

        x = x.permute(0, 2, 3, 4, 1).contiguous().view(BT, L - 1, Ca)
        x = self.fc2(x)
        x_id[:, 1:, :] += x
        return x_id


# ---------------------------------------------------------------------------
# Frame2Freq
# ---------------------------------------------------------------------------
class Frame2FreqAdapter(nn.Module):
    """Frame2Freq adapter.

    The bottleneck channels are split in half: one half goes through a
    depth-wise temporal convolution, the other through a convolution in the
    temporal Fourier domain, averaged over several window sizes.

    Args:
        houlsby_init: if True, fc1/fc2 weights use Houlsby (truncated normal)
            initialisation (used for the CLIP backbone); otherwise PyTorch's
            default initialisation is kept (used for the DINOv2 backbone).
    """

    def __init__(self, in_channels, adapter_channels, windows=(16, 8, 4),
                 kernel_size=(3, 3, 3), houlsby_init=False):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.fc2 = nn.Linear(adapter_channels, in_channels)

        self.windows = tuple(windows)
        self.Ca = adapter_channels
        Ct = adapter_channels // 2   # temporal half
        Cf = adapter_channels - Ct   # frequency half

        self.temporal_conv = nn.Conv3d(
            in_channels=Ct, out_channels=Ct,
            kernel_size=kernel_size,
            padding=tuple(k // 2 for k in kernel_size),
            groups=Ct,
        )
        self.freq_conv = nn.Conv3d(
            in_channels=2 * Cf, out_channels=2 * Cf,
            kernel_size=kernel_size,
            padding=tuple(k // 2 for k in kernel_size),
            groups=2 * Cf,
        )

        if houlsby_init:
            for m in (self.fc1, self.fc2):
                truncated_normal_(m.weight, mean=0.0, std=0.01, trunc_std=0.02)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)
        nn.init.constant_(self.temporal_conv.bias, 0.)
        nn.init.constant_(self.freq_conv.bias, 0.)

    def forward(self, x, T):
        # With 8-frame inputs the windows are halved so that T stays divisible.
        windows = (8, 4, 2) if T == 8 else self.windows

        BT, L, C = x.shape
        B = BT // T
        Ca = self.Ca
        Ct = Ca // 2
        Cf = Ca - Ct
        H = W = round(math.sqrt(L - 1))
        assert L - 1 == H * W

        x_id = x
        x = self.fc1(x[:, 1:, :])          # drop CLS -> (BT, N, Ca)
        x = x.view(B, T, H, W, Ca)
        xt, xf = x[..., :Ct], x[..., Ct:]

        # Temporal branch
        xt = self.temporal_conv(xt.permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)

        # Frequency branch (multi-resolution FFT along time)
        out_f = torch.zeros_like(xf)
        for w in windows:
            assert T % w == 0, f"T={T} not divisible by window={w}"
            chunks = T // w
            xf_chunk = xf.view(B, chunks, w, H, W, Cf)
            X = torch.fft.rfft(xf_chunk, dim=2)
            X = torch.view_as_real(X).contiguous()
            B_, chunks_, Freq, H_, W_, d, _ = X.shape
            X = X.view(B_ * chunks_, 2 * d, Freq, H_, W_)
            Y = self.freq_conv(X)
            Y = Y.view(B, chunks, Freq, H, W, d, 2)
            Y = torch.complex(Y[..., 0], Y[..., 1])
            y = torch.fft.irfft(Y, n=w, dim=2)
            out_f += y.contiguous().view(B, T, H, W, d)
        out_f = out_f / len(windows)

        out = torch.cat([xt, out_f], dim=-1).reshape(BT, H * W, Ca)
        out = self.fc2(out)
        x_id[:, 1:, :] += out
        return x_id


# ---------------------------------------------------------------------------
# M2-CLIP
# ---------------------------------------------------------------------------
class OffsetAdapter(nn.Module):
    """Temporal-difference branch of the M2-CLIP adapter."""

    def __init__(self, in_channels, adapter_channels, kernel_size, T):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv3d(
            adapter_channels, adapter_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=tuple(x // 2 for x in kernel_size),
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        self.T = T
        nn.init.constant_(self.conv.weight, 0.)
        nn.init.constant_(self.conv.bias, 0.)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)

    def forward(self, x):
        T = self.T
        BT, L, C = x.size()
        B = BT // T
        Ca = self.conv.in_channels
        H = W = round(math.sqrt(L - 1))
        assert L - 1 == H * W
        x = x[:, 1:, :].view(B, T, -1, C)
        former_id = [0] + list(range(T))[:-1]
        offset = x - x[:, former_id]
        offset = self.fc1(offset)
        offset = offset.view(B, T, H, W, Ca).permute(0, 4, 1, 2, 3).contiguous()

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        offset = self.conv(offset)
        torch.backends.cudnn.enabled = cudnn_enabled

        offset = offset.permute(0, 2, 3, 4, 1).contiguous().view(BT, L - 1, Ca)
        return self.fc2(offset)


class M2ClipAdapter(nn.Module):
    """M2-CLIP adapter: temporal 1D conv on all tokens + temporal-difference branch."""

    def __init__(self, in_channels, adapter_channels, kernel_size, T):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv1d(
            adapter_channels, adapter_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        self.T = T
        self.offset_adapter = OffsetAdapter(in_channels, adapter_channels, (1, 3, 3), T)
        nn.init.constant_(self.conv.weight, 0.)
        nn.init.constant_(self.conv.bias, 0.)
        nn.init.constant_(self.fc1.bias, 0.)
        nn.init.constant_(self.fc2.bias, 0.)

    def forward(self, x):
        offset = self.offset_adapter(x)
        T = self.T
        BT, L, C = x.size()
        B = BT // T
        Ca = self.conv.in_channels
        x_id = x.clone()
        x = self.fc1(x)
        x = x.view(B, T, L, Ca).permute(0, 2, 3, 1).contiguous().view(B * L, Ca, T)

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        x = self.conv(x)
        torch.backends.cudnn.enabled = cudnn_enabled

        x = x.permute(0, 2, 1).contiguous().view(B, L, T, Ca)
        x = x.permute(0, 2, 1, 3).contiguous().view(BT, L, Ca)
        x = self.fc2(x)
        result = x_id.clone()
        result[:, 1:, :] = x_id[:, 1:, :] + offset
        return result + x


from utils.adapters_registry import TEMPORAL_ADAPTERS  # noqa: F401
