"""Schedule the last spatial upsample, residual stack and RGB layer together.

The elementary conv3d calls keep their original group boundaries. Only data
dependencies shared by consecutive groups are retained across tail stripes.
"""

import torch
from torch.nn import functional as F

from . import fast_vae as fd

FULL_LAYER_CAP = 12 * 2**30
HISTORY_CAP = 25 * 2**30


def groups(c, t, h, w, *, up=False):
    """The very same output partitions as fd.upsample and fd.conv."""
    halo = c.kernel_size[0] - 1
    channels = c.out_channels if up else max(c.in_channels, c.out_channels, 8)
    g = max(1, int(fd.LIMIT // (channels * h * w)) - halo)
    if not up and g >= t:
        return [(0, t)]
    return fd.frames(t, g, min(3, g) if halo else None)


def partitions(schedules):
    """Cut only between complete convolution calls at every layer."""
    ends = [{b for _, b in ranges} for ranges in schedules]
    shared = sorted(set.intersection(*ends))
    return list(zip([0] + shared[:-1], shared))


def packed(c):
    # Like fd.conv, pad the RGB layer to eight cuDNN output channels.
    co = max(8, c.out_channels)
    if getattr(c, "_cl", None) is None or c._cl.shape[0] != co:
        wt, bias = c.weight.detach(), c.bias.detach()
        pad = co - c.out_channels
        if pad:
            wt = torch.cat((wt, wt.new_zeros((pad, *wt.shape[1:]))))
            bias = F.pad(bias, (0, pad))
        c._cl, c._clb = wt.to(memory_format=fd.CL3), bias
    return c._cl, c._clb


class Tail:
    def __init__(self, u, up, x, full_cap=FULL_LAYER_CAP, history_cap=HISTORY_CAP):
        self.u, self.up = u, up
        self.buffers = {}
        self.enabled = False
        self.projected = 0
        if up.temporal_ratio != 1 or x.shape[0] != 1:
            return
        t, h, w = x.shape[2:]
        self.t, self.H, self.W = t, h * up.spatial_ratio, w * up.spatial_ratio
        size = self.H * self.W * x.element_size()
        layer = size * t * up.conv.out_channels
        if layer <= full_cap:
            return
        if (
            up.conv.out_channels < 8
            or up.upscale_conv.out_channels != up.conv.in_channels * up.spatial_ratio**2
        ):
            return
        convs = [up.conv]
        for block in u.b3.resnets:
            convs.extend((block.conv1, block.conv2))
            if block.conv_shortcut is not None:
                convs.append(block.conv_shortcut)
        convs.append(u.conv_out)
        self.schedule = {
            c: groups(c, t, self.H, self.W, up=c is up.conv) for c in convs
        }
        self.stripes = partitions(self.schedule.values())
        if len(self.stripes) < 2 or self.stripes[-1][1] != t:
            return
        self.max_len = max(b - a for a, b in self.stripes)
        max_halo = max(c.kernel_size[0] - 1 for c in convs)
        if any(b - a < max_halo for a, b in self.stripes[:-1]):
            return
        retained = sum(size * (c.kernel_size[0] - 1) * c.in_channels for c in convs)
        workspace = retained + sum(
            size * self.max_len * c.in_channels for c in convs if c.kernel_size[0] > 1
        )
        if workspace > history_cap:
            return
        self.enabled = True

    def _block(self, c, x, norms=None, pre=None, *, project=False, bias=False):
        n = self.b - self.a
        halo = c.kernel_size[0] - 1
        if halo:
            # Each layer owns a contiguous history+current band. Move the
            # previous suffix once, without allocating a full-length tensor.
            if c not in self.buffers:
                self.buffers[c] = fd.cl_empty(
                    c.in_channels, halo + self.max_len, self.H, self.W, x
                )
            band = self.buffers[c]
            if self.a:
                band[:, :, :halo].copy_(band[:, :, self.prev : self.prev + halo])
            fresh = band[:, :, halo : halo + n]
        else:
            if project:
                raise ValueError("Spatial upsampling must be causal")
            band = fresh = x
        if project:
            for lo, hi in self.schedule[c]:
                if self.a <= lo < self.b:
                    y = fd.conv11(fd.fix0(x[:, :, lo:hi]), self.up.upscale_conv)
                    scatter(
                        y, fresh[:, :, lo - self.a : hi - self.a], self.up.spatial_ratio
                    )
                    del y
                    self.projected += hi - lo
        elif norms is not None:
            if halo:
                fd.gn_silu(x, norms, out=fresh, pre=pre)
            else:
                band = fd.gn_silu(x, norms, pre=pre)
        elif halo:
            fresh.copy_(x)
        if halo and not self.a:
            band[:, :, :halo].copy_(fresh[:, :, :1].expand(-1, -1, halo, -1, -1))
        wt, bs = packed(c)
        out = fd.cl_empty(wt.shape[0], n, self.H, self.W, x)
        for lo, hi in self.schedule[c]:
            if self.a <= lo < self.b:
                if hi > self.b:
                    raise ValueError("Convolution split across stripes")
                l, r = lo - self.a, hi - self.a
                fd.cudnn_conv(
                    fd.fix0(band[:, :, l : r + halo]), wt, c.padding, out[:, :, l:r]
                )
        if bias:
            fd.bias_(out, bs)
        return out if c.out_channels == wt.shape[0] else out[:, : c.out_channels]

    def _resnet(self, x, r, pre):
        b1, b2 = r.conv1.bias.detach(), r.conv2.bias.detach()
        y = self._block(r.conv1, x, r.norm1, pre)
        y = self._block(r.conv2, y, r.norm2, b1)
        if r.conv_shortcut is not None:
            x = self._block(r.conv_shortcut, x)
            b2 = b2 + r.conv_shortcut.bias.detach()
            if pre is not None:
                b2 = (
                    b2
                    + r.conv_shortcut.weight.reshape(r.conv_shortcut.out_channels, -1)
                    @ pre
                )
        elif pre is not None:
            b2 = b2 + pre
        return fd.cl_add_scale(x, y, 1.0 / r.output_scale_factor, b2)

    def execute(self, x, ncdhw):
        if not self.enabled:
            raise RuntimeError("No valid tail plan")
        rgb = fd.cl_empty(self.u.conv_out.out_channels, self.t, self.H, self.W, x)
        for stripe in self.stripes:
            self.a, self.b = stripe
            y = self._block(self.up.conv, x, project=True)
            pre = self.up.conv.bias.detach()
            for r in self.u.b3.resnets:
                y = self._resnet(y, r, pre)
                pre = None
            rgb[:, :, self.a : self.b].copy_(
                self._block(self.u.conv_out, y, self.u.norm_out, pre, bias=True)
            )
            del y
            self.prev = self.b - self.a
        self.buffers.clear()
        if self.projected != self.t:
            raise RuntimeError("Each frame must be projected once")
        return rgb.contiguous() if ncdhw else rgb


CAP = 8 * 2**30
RESERVE = 16 * 2**30


def choose(t, g, halo, per_frame, budget):
    """Use contiguous bands. A refill must not copy overlapping tensor views."""
    capacity = min(t, max(0, budget) // per_frame)
    if halo < 1 or t <= 1 or capacity < min(t, g + 2 * halo):
        return 0
    return int(capacity)


def scatter(y, target, xs):
    """Write channel-to-space directly into the cache, no full shuffle temporary."""
    b, channels, t, h, w = y.shape
    c = channels // (xs * xs)
    source = y.permute(0, 2, 3, 4, 1).view(b, t, h, w, xs, xs, c)
    dest = target.permute(0, 2, 3, 4, 1).view(b, t, h, xs, w, xs, c)
    dest.copy_(source.permute(0, 1, 2, 4, 3, 5, 6))


def spatial(x, up, g):
    """Cache overlapping spatial projections while preserving convolution boundaries."""
    xs, conv = up.spatial_ratio, up.conv
    t, h, w = x.shape[2:]
    H, W = h * xs, w * xs
    ci, co, halo = conv.in_channels, conv.out_channels, conv.kernel_size[0] - 1
    if ci * xs * xs != up.upscale_conv.out_channels:
        raise ValueError("Unexpected spatial projection dimensions")
    ranges = fd.frames(t, g, min(3, g))
    planned = sum(b - max(0, a - halo) for a, b in ranges)
    per = ci * H * W * x.element_size()
    budget = CAP
    if x.is_cuda:
        free, _ = torch.cuda.mem_get_info(x.device)
        reusable = torch.cuda.memory_reserved(x.device) - torch.cuda.memory_allocated(
            x.device
        )
        # Keep room for full output, transient projected groups and cuDNN.
        budget = min(
            CAP,
            free
            + reusable
            - RESERVE
            - t * co * H * W * x.element_size()
            - 2 * min(g, t) * per,
        )
    n = choose(t, g, halo, per, budget)
    if not n or planned <= t:
        return None
    try:
        cache = fd.cl_empty(ci, n, H, W, x)
    except torch.OutOfMemoryError:
        return None
    out = fd.cl_empty(co, t, H, W, x)
    base = written = 0
    for a, b in ranges:
        # At entry [base,a) is already materialized. Move only the halo
        # at a band boundary, then append the new projections once.
        if b - base > n:
            if a - base < 2 * halo:
                raise RuntimeError("Overlapping halo move")
            cache[:, :, :halo].copy_(cache[:, :, a - base - halo : a - base])
            base = a - halo
        y = fd.conv11(fd.fix0(x[:, :, a:b]), up.upscale_conv)
        scatter(y, cache[:, :, a - base : b - base], xs)
        del y
        written += b - a
        start = a - halo
        xi = cache[:, :, max(0, start) - base : b - base]
        if start < 0:
            xi = fd.cat_frames([xi[:, :, :1]] * (-start) + [xi])
        fd.cudnn_conv(fd.fix0(xi), conv._cl, conv.padding, out[:, :, a:b])
        del xi
    if written != t:
        raise RuntimeError("Incorrect coverage")
    return out, conv._clb
