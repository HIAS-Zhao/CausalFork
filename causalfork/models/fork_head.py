import torch
import torch.nn.functional as F
from torch import nn


def conv(c_in, c_out, zero=False):
    m = nn.Conv2d(c_in, c_out, 3, padding=1)
    if zero:
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
    return m


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = conv(c, c), conv(c, c)

    def forward(self, x):
        return x + self.c2(F.silu(self.c1(x)))


class ForkHead(nn.Module):
    C_TRUNK, RED = 512, 256

    def __init__(self):
        super().__init__()
        (c4, c2, c1), (n4, n2, n1) = ((128, 64, 32), (4, 1, 3))
        self.reduce = nn.Conv2d(3 * self.C_TRUNK + 16, self.RED, 1)
        self.in4 = conv(self.RED + 3, c4)
        self.st4 = nn.ModuleList([ResBlock(c4) for _ in range(n4)])
        self.up4 = conv(c4, c2 * 4)
        self.in2 = conv(c2 + 3, c2)
        self.st2 = nn.ModuleList([ResBlock(c2) for _ in range(n2)])
        self.up2 = conv(c2, c1 * 4)
        self.in1 = conv(c1 + 3, c1)
        self.st1 = nn.ModuleList([ResBlock(c1) for _ in range(n1)])
        self.out = conv(c1, 3, zero=True)
        self.pemb = nn.Embedding(3, 16)
        nn.init.normal_(self.pemb.weight, std=0.02)
        self.film = nn.ModuleDict()
        self.film["ctx"] = nn.Linear(1056, 256)
        for name, c in (
            [("in4", c4)]
            + [(f"b4_{i}", c4) for i in range(n4)]
            + [("in2", c2)]
            + [(f"b2_{i}", c2) for i in range(n2)]
            + [("in1", c1)]
            + [(f"b1_{i}", c1) for i in range(n1)]
        ):
            layer = nn.Linear(256, 2 * c)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.film[name] = layer

    def mod(self, name, h, cvec):
        g, b = self.film[name](cvec).chunk(2, 1)
        return h * (1 + g[:, :, None, None]) + b[:, :, None, None]

    def forward(self, feat, lr4, lr2, base, stats, phase):
        parts = [feat * 0.5]
        parts.append(
            self.pemb(phase)[:, :, None, None].expand(-1, -1, *feat.shape[-2:])
        )
        cvec = F.silu(self.film["ctx"](stats))
        h = self.mod(
            "in4", self.in4(torch.cat([self.reduce(torch.cat(parts, 1)), lr4], 1)), cvec
        )
        for i, blk in enumerate(self.st4):
            h = self.mod(f"b4_{i}", blk(h), cvec)
        h = F.pixel_shuffle(self.up4(h), 2)
        h = self.mod("in2", self.in2(torch.cat([h, lr2], 1)), cvec)
        for i, blk in enumerate(self.st2):
            h = self.mod(f"b2_{i}", blk(h), cvec)
        h = F.pixel_shuffle(self.up2(h), 2)
        h = self.mod("in1", self.in1(torch.cat([h, base], 1)), cvec)
        for i, blk in enumerate(self.st1):
            h = self.mod(f"b1_{i}", blk(h), cvec)
        return base + self.out(h)


def summary(x):
    """Full-plane conditioning. x is BCTHW, B = 1."""
    var, mean = torch.var_mean(x[0].float(), dim=(2, 3))
    return torch.cat((mean.T, var.sqrt().T), 1)


def resize(x, scale):
    return F.interpolate(
        x, scale_factor=scale, mode="bicubic", align_corners=False
    ).clamp_(0, 1)


def phase_for(t):
    return torch.where(t == 0, 0, 1 + t % 2)


@torch.inference_mode()
def render_dove(head, lr_u8, zq, T, start=0, end=21, group=3):
    """Render active output frames [start,end) as GPU THWC uint8 from the same T.

    The phase center is ceil(t/2), with zero left context at frame zero. The
    right context comes from DOVE's padded tail. zq is the decoder's latent.
    """
    lr = torch.as_tensor(lr_u8, device=T.device)
    n, h, w, _ = lr.shape
    if not (0 <= start < end <= n and T.shape[0:2] == (1, 512)):
        raise ValueError("Unexpected frame range or feature shape")
    if not (T.size(2) >= (end // 2) + 2 and zq.shape[0:2] == (1, 16)):
        raise ValueError("Unexpected frame range or feature shape")
    fstats = summary(T[:, :, start // 2 : end // 2 + 1])
    zstats = summary(zq[:, :, start // 4 : (end + 2) // 4 + 1])
    features = T[0, :, :, :h, :w].permute(1, 2, 3, 0)
    blocks = []
    for lo in range(start, end, group):
        hi = min(end, lo + group)
        t = torch.arange(lo, hi, device=T.device)
        j = (t + 1) // 2
        stats = torch.cat(
            (zstats[(t + 3) // 4 - start // 4], fstats[j - start // 2]), 1
        )
        indices = torch.stack((j - 1, j, j + 1), 1)
        patch = features[indices.clamp_min(0)]
        if lo == 0:
            patch[0, 0].zero_()
        feat = patch.permute(0, 1, 4, 2, 3).reshape(hi - lo, 1536, h, w)
        low = lr[lo:hi].permute(0, 3, 1, 2).float().div_(255)
        half, base = resize(low, 2), resize(low, 4)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.is_cuda):
            rgb = head(feat, low, half, base, stats, phase_for(t))
        blocks.append(
            rgb.permute(0, 2, 3, 1).float().mul(255).round_().clamp_(0, 255).byte()
        )
    return torch.cat(blocks).contiguous()


def seed_stats(x):
    plane = x[0].float()
    return torch.cat([plane.mean((2, 3)).T, plane.std((2, 3)).T], 1)


class SeedRenderer:
    """Fold the deferred trunk bias once and keep zero context at both ends."""

    def __init__(self, head, lr, z, trunk, bias):
        feat = trunk + bias.to(trunk.dtype).view(1, -1, 1, 1, 1)
        self.padded = F.pad(feat, (0, 0, 0, 0, 1, 1))[0]
        self.z_stats, self.f_stats = seed_stats(z), seed_stats(feat)
        self.lr = torch.as_tensor(lr, device=z.device).permute(0, 3, 1, 2).float() / 255
        self.head = head

    def render(self, start=0, end=21, group=4):
        blocks = []
        for lo in range(start, end, group):
            hi = min(lo + group, end)
            t = torch.arange(lo, hi, device=self.lr.device)
            j = [(i + 1) // 2 for i in range(lo, hi)]
            feat = torch.stack(
                [self.padded[:, k : k + 3].transpose(0, 1).flatten(0, 1) for k in j]
            )
            stats = torch.cat([self.z_stats[(t + 3) // 4], self.f_stats[j]], 1)
            low = self.lr[lo:hi]
            rgb = self.head(
                feat, low, resize(low, 2), resize(low, 4), stats, phase_for(t)
            )
            blocks.append((rgb * 255).round().clamp_(0, 255).byte().permute(0, 2, 3, 1))
        return torch.cat(blocks)
