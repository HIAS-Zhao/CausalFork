"""Causal LR encoders. Input and output use B,C,T,H,W throughout."""

import torch
from torch import nn
from torch.nn import functional as F


def prepare_dove(raw):
    """BTHWC or THWC RGB8 to BCTHW. DOVE pads time by replication, space by black."""
    if raw.ndim == 4:
        raw = raw.unsqueeze(0)
    _b, t, h, w, c = raw.shape
    if c != 3 or raw.dtype != torch.uint8:
        raise ValueError("Expected RGB8 input")
    x = raw.permute(0, 4, 1, 2, 3)
    if (1 - t) % 8:
        x = torch.cat((x, x[:, :, -1:].expand(-1, -1, (1 - t) % 8, -1, -1)), 2)
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
    return (
        x.contiguous(memory_format=torch.channels_last_3d).float().mul_(2 / 255).sub_(1)
    )


def global_stats(x):
    variance, mean = torch.var_mean(x.float(), dim=(-1, -2), unbiased=False)
    return torch.cat((mean, variance.sqrt()), dim=1).transpose(1, 2)


def frame_norm(x, norm):
    b, c, t, h, w = x.shape
    frames = x.transpose(1, 2).reshape(b * t, c, h, w)
    frames = torch.group_norm(frames, norm.num_groups, norm.weight, norm.bias, norm.eps)
    return frames.reshape(b, t, c, h, w).transpose(1, 2)


def crop_nominal(x):
    return x[..., 1:-1, :] if x.size(-2) % 4 == 2 else x


class CausalConv(nn.Conv3d):
    def __init__(self, cin, cout, kt=3, stride=(1, 1, 1)):
        super().__init__(cin, cout, (kt, 3, 3), stride, (0, 1, 1))

    def forward(self, x):
        prefix = x[:, :, :1].expand(-1, -1, self.kernel_size[0] - 1, -1, -1)
        padded = torch.cat((prefix, x), dim=2).contiguous(
            memory_format=torch.channels_last_3d
        )
        return super().forward(padded)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(16, width)
        self.film = nn.Linear(64, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.conv = CausalConv(width, width)
        self.mix = nn.Conv3d(width, width, 1)

    def forward(self, x, context):
        gain, shift = (
            self.film(context).transpose(1, 2)[..., None, None].chunk(2, dim=1)
        )
        y = frame_norm(x, self.norm) * (1 + gain) + shift
        return x + self.mix(F.silu(self.conv(F.silu(y))))


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(6, 64), nn.SiLU())
        self.front = nn.Conv3d(3, 128, (1, 3, 3), padding=(0, 1, 1))
        self.early = nn.ModuleList(Residual(128) for _ in range(2))
        self.down = CausalConv(128, 192, stride=(2, 1, 1))
        self.middle = nn.ModuleList(Residual(192) for _ in range(4))

    def forward(self, x, stats):
        context = self.context(stats)
        early = self.front(x)
        for block in self.early:
            early = block(early, context)
        y = self.down(early)
        for block in self.middle:
            y = block(y, context[:, ::2])
        return early[:, :, ::2], y, context


class SpatialAttention(nn.Module):
    def __init__(self, width=256, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(32, width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        b, c, t, h, w = x.shape
        seq = frame_norm(x, self.norm).permute(0, 2, 3, 4, 1).reshape(b * t, h * w, c)
        qkv = self.qkv(seq).view(b * t, h * w, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(b * t, h * w, c)
        )
        return x + self.out(y).reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)


class DirectEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.down = CausalConv(192, 256, stride=(2, 2, 2))
        self.deep = nn.ModuleList(Residual(256) for _ in range(4))
        self.attention = SpatialAttention()
        self.out = nn.Conv3d(256, 32, 1)
        with torch.no_grad():
            self.out.bias[16:].fill_(-8.0)

    def forward(self, x, stats=None):
        if stats is None:
            stats = global_stats(x)
        _, y, context = self.trunk(x, stats)
        y = self.down(crop_nominal(y))
        for block in self.deep:
            y = block(y, context[:, ::4])
        return self.out(self.attention(y))
