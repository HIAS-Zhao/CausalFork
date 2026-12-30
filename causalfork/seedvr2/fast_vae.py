"""Per-frame GroupNorm (+ SiLU, + a per-channel bias of the input) for channels-last 5-D tensors (1, C, T, H, W),
memory order (T, H, W, C): what the SeedVR VAE's ``causal_norm_wrapper`` + SiLU compute, in two passes over the
data (statistics, then bias + normalise + affine + SiLU).  Each program handles all channels of a block of pixels
of one frame, so that every byte is read once per pass with full cache lines.  Statistics in float32 as in the
reference kernels.

  cl_gn_silu(x, num_groups, weight, bias, eps=1e-6, silu=True, out=None, pre=None) -> out (channels-last, like x)
  cl_add_scale(x, y, scale, bias=None, out=None) -> (x + y + bias) * scale, in place into y by default
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _stats(X, BIAS, PART, HW, C, CP: tl.constexpr, NPS, BPP: tl.constexpr):
    """Program (block, frame): the (BPP, C) tile of pixels x all channels (full cache lines); the partial sums of
    x and x^2 per channel (the groups are summed on the host: tl.reshape does not keep the element order here,
    a masked reduction per group is slow and an exact-fp32 one-hot matmul is slower still)."""
    f = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    base = f * HW * C
    px = pid * BPP + tl.arange(0, BPP)
    c = tl.arange(0, CP)  # CP: C rounded up to a power of two
    m = (px < HW)[:, None] & (c < C)[None, :]
    x = (
        tl.load(X + base + (px * C)[:, None] + c[None, :], mask=m, other=0.0).to(
            tl.float32
        )
        + tl.load(BIAS + c, mask=c < C, other=0.0)[None, :]
    )
    x = tl.where(m, x, 0.0)
    tl.store(PART + (f * C + c) * 2 * NPS + pid, tl.sum(x, axis=0), mask=c < C)
    tl.store(
        PART + (f * C + c) * 2 * NPS + NPS + pid, tl.sum(x * x, axis=0), mask=c < C
    )  # the padded channels would land on the next frame


@triton.jit
def _apply(
    X,
    BIAS,
    Y,
    W,
    B,
    MEAN,
    RSTD,
    HW,
    C,
    G,
    CPG,
    CP: tl.constexpr,
    NPS,
    BPP: tl.constexpr,
    SILU: tl.constexpr,
):
    f = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    base = f * HW * C
    px = pid * BPP + tl.arange(0, BPP)
    c = tl.arange(0, CP)
    m = (px < HW)[:, None] & (c < C)[None, :]
    addr = base + (px * C)[:, None] + c[None, :]
    ok = c < C
    x = (
        tl.load(X + addr, mask=m, other=0.0).to(tl.float32)
        + tl.load(BIAS + c, mask=ok, other=0.0)[None, :]
    )
    cg = c // CPG
    y = (x - tl.load(MEAN + f * G + cg, mask=ok, other=0.0)[None, :]) * tl.load(
        RSTD + f * G + cg, mask=ok, other=0.0
    )[None, :] * tl.load(W + c, mask=ok, other=0.0)[None, :] + tl.load(
        B + c, mask=ok, other=0.0
    )[None, :]
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y + addr, y.to(Y.dtype.element_ty), mask=m)


def _bpp(c):
    """Pixels per program: 8192 // c rounded down to a power of two (tl.arange needs one)."""
    b = 8192 // c
    while b & (b - 1):
        b -= 1
    return max(1, b)


def _pow2(c):
    return 1 << (c - 1).bit_length()


def cl_gn_silu(x, num_groups, weight, bias, eps=1e-6, silu=True, out=None, pre=None):
    """x: (1, C, T, H, W) channels-last, any element offset; statistics per (frame, group) over the group's channels
    and all of the frame's pixels; the output has x's layout.  pre: a per-channel bias of x (the convolution
    that produced it ran without its bias) is included here instead of in a pass of its own."""
    _, C, T, H, W = x.shape
    if x.size(0) != 1 or not x.is_contiguous(memory_format=torch.channels_last_3d):
        raise ValueError("Expected a single channels-last video")
    if C % num_groups or any(
        v is None or v.numel() != C or not v.is_contiguous() or v.device != x.device
        for v in (weight, bias)
    ):
        raise ValueError("Incompatible normalization weights")
    if pre is not None and (
        pre.numel() != C or not pre.is_contiguous() or pre.device != x.device
    ):
        raise ValueError("Incompatible input bias")
    if out is not None and (
        out.shape != x.shape
        or out.device != x.device
        or not out.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        raise ValueError("Incompatible normalization output")
    CPG = C // num_groups
    if out is None:
        try:
            out = torch.empty(
                x.shape,
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
        except (
            torch.OutOfMemoryError
        ):  # the cache of freed blocks of other sizes: release it
            torch.cuda.empty_cache()
            out = torch.empty(
                x.shape,
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
    HW = H * W
    bpp = _bpp(C)
    nps = triton.cdiv(HW, bpp)
    part = torch.empty(T, C, 2, nps, dtype=torch.float32, device=x.device)
    pre = x.new_zeros(C) if pre is None else pre
    _stats[(nps, T)](x, pre, part, HW, C, CP=_pow2(C), NPS=nps, BPP=bpp)
    s, q = (
        part.sum(dim=3).view(T, num_groups, CPG, 2).sum(dim=2).unbind(-1)
    )  # (T, G): per channel, then per group
    L = HW * CPG
    mean = s / L
    var = (q / L - mean * mean).clamp_min(0.0)
    rstd = torch.rsqrt(var + eps)
    _apply[(nps, T)](
        x,
        pre,
        out,
        weight,
        bias,
        mean,
        rstd,
        HW,
        C,
        num_groups,
        CPG,
        CP=_pow2(C),
        NPS=nps,
        BPP=bpp,
        SILU=silu,
    )
    return out


@triton.jit
def _add_scale(X, Y, BIAS, OUT, N, C, SCALE, BLOCK: tl.constexpr):
    """out = (x + y + bias[channel]) * scale on flat channels-last tensors."""
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    a = tl.load(X + o, mask=m).to(tl.float32)
    b = tl.load(Y + o, mask=m).to(tl.float32) + tl.load(BIAS + o % C, mask=m, other=0.0)
    tl.store(OUT + o, ((a + b) * SCALE).to(OUT.dtype.element_ty), mask=m)


def cl_add_scale(x, y, scale, bias=None, out=None):
    """(x + y + bias) * scale elementwise (the decoder's residual with the convolutions' biases), one pass; out
    defaults to y (in place)."""
    out = y if out is None else out
    n = x.numel()

    def flat(t):
        return (
            t[0].permute(1, 2, 3, 0).reshape(-1)
        )  # (1, C, T, H, W) channels-last in memory order (T, H, W, C): a view

    _add_scale[(triton.cdiv(n, 4096),)](
        flat(x),
        flat(y),
        x.new_zeros(x.shape[1]) if bias is None else bias,
        flat(out),
        n,
        x.shape[1],
        scale,
        BLOCK=4096,
    )
    return out


CL3 = torch.channels_last_3d
LIMIT = 2**30  # cuDNN and PyTorch kernels are safe below 2^31 elements; stay well below


def cl(x):
    return x if x.is_contiguous(memory_format=CL3) else x.contiguous(memory_format=CL3)


def fix0(x):
    """N = 1: the batch stride is never used for addressing, but above 2^31 it breaks cuDNN's kernels."""
    return x.as_strided(x.shape, (0, *x.stride()[1:])) if x.stride(0) >= 2**31 else x


def cl_empty(c, t, h, w, like):
    """A channels-last (1, c, t, h, w) tensor; once, the cache of freed blocks of other sizes is released first."""
    for attempt in (0, 1):
        try:
            return torch.empty(
                (1, c, t, h, w), dtype=like.dtype, device=like.device, memory_format=CL3
            )
        except torch.OutOfMemoryError:
            if attempt:
                raise
            torch.cuda.empty_cache()


def cudnn_conv(x, wt, padding, out=None, stride=(1, 1, 1)):
    """cuDNN's convolution on bf16 tensors, written straight into `out` when given."""
    if out is not None:
        wt = wt.to(torch.bfloat16)
        return torch.ops.aten.cudnn_convolution.out(
            x, wt, list(padding), list(stride), [1] * 3, 1, True, False, True, out=out
        )
    return torch.ops.aten.cudnn_convolution(
        x,
        wt.to(torch.bfloat16),
        list(padding),
        list(stride),
        [1] * 3,
        1,
        True,
        False,
        True,
    )


def bias_(x, b):
    """Add a per-channel bias in place."""
    return x.add_(b.to(x.dtype).reshape(1, -1, 1, 1, 1))


def frames(t, g, first=None):
    """[(t0, t1)] frame groups of at most g frames (the first one of at most `first` frames)."""
    if first and t > first:
        return [(0, first)] + [(t0, min(t0 + g, t)) for t0 in range(first, t, g)]
    return [(t0, min(t0 + g, t)) for t0 in range(0, t, g)]


def gn_silu(x, norm, out=None, pre=None):
    """Per-frame GroupNorm then SiLU on an NDHWC tensor (the VAE's norm1/nonlinearity), fused."""
    return cl_gn_silu(
        cl(x),
        norm.num_groups,
        norm.weight,
        norm.bias,
        norm.eps,
        silu=True,
        out=out,
        pre=pre,
    )


def conv11(x, c, g=None, add_bias=True):
    """A 1x1x1 nn.Conv3d (the upsamplers' and the shortcuts' channel mixing) as a GEMM on the channels-last tensor:
    rows = pixels of a group of frames, columns = channels.  cuDNN declines this convolution on large tensors."""
    x = cl(x)
    ci, co, t, h, w = c.in_channels, c.out_channels, *x.shape[2:]
    w2, b = c.weight.reshape(co, ci), c.bias.detach()
    c._clb = b
    g = g or max(1, int(LIMIT // (max(co, ci) * h * w)))
    out = cl_empty(co, t, h, w, x)
    for t0, t1 in frames(t, g):
        y = F.linear(
            x[:, :, t0:t1].permute(0, 2, 3, 4, 1).reshape((t1 - t0) * h * w, ci),
            w2,
            b if add_bias else None,
        )
        out[:, :, t0:t1] = y.reshape(1, t1 - t0, h, w, co).permute(0, 4, 1, 2, 3)
    return out


def conv(x, c, norm=None, g=None, add_bias=True, pre=None):
    """An InflatedCausalConv3d on an NDHWC tensor, on groups of g output frames (views of the input, so that cuDNN
    sees small tensors) written into one channels-last output.  Temporal kernel 3: causal, the frames before the
    start replicated as the VAE does for a new video (only the first group needs them).  norm: apply the per-frame
    GroupNorm + SiLU to each group's input frames just before the convolution (for the largest tensors, so that no
    full-size normalised copy exists).  The output layer (3 channels) gets 5 zero output channels: cuDNN finds no
    bf16 engine for so few on large tensors.  add_bias=False leaves the bias to the caller, who folds it into
    the next normalisation or residual (no pass of its own)."""
    kt = c.kernel_size[0]
    x = cl(x)
    ci, t, h, w = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    co = max(c.out_channels, 8)
    if (
        getattr(c, "_cl", None) is None
        or c._cl.shape[0] != co
        or (c._cl.shape != c.weight.shape and co == c.out_channels)
    ):
        c._cl = (
            c.weight.detach()
            if co == c.out_channels
            else torch.cat(
                [
                    c.weight.detach(),
                    c.weight.new_zeros((co - c.out_channels, *c.weight.shape[1:])),
                ]
            )
        )
        c._cl, c._clb = (
            c._cl.to(memory_format=CL3),
            c.bias.detach()
            if co == c.out_channels
            else F.pad(c.bias.detach(), (0, co - c.out_channels)),
        )
    wt, bs = c._cl, c._clb  # (not w: the width)
    g = g or max(
        1, int(LIMIT // (max(co, ci) * h * w)) - kt + 1
    )  # input and output groups stay small
    first = min(3, g)  # the first group copies its replicated frames: keep it small
    if norm is None and g >= t:
        xi = fix0(cat_frames([x[:, :, :1]] * (kt - 1) + [x])) if kt > 1 else x
        out = cudnn_conv(xi, wt, c.padding, None)
        if add_bias:
            bias_(out, bs)
        return out if co == c.out_channels else out[:, : c.out_channels]
    out = cl_empty(co, t, h, w, x)
    for t0, t1 in frames(t, g, first if kt > 1 else None):
        s = t0 - kt + 1  # first input frame needed; before the start: replicated
        xi = x[:, :, max(s, 0) : t1]
        if norm is not None:
            xi = cl_gn_silu(
                xi,
                norm.num_groups,
                norm.weight,
                norm.bias,
                norm.eps,
                silu=True,
                pre=pre,
            )
        if s < 0:
            xi = cat_frames(
                [xi[:, :, :1]] * (-s) + [xi]
            )  # the normalisation is per frame: replicating after it is the same
        cudnn_conv(fix0(xi), wt, c.padding, out[:, :, t0:t1])
    if add_bias:
        bias_(out, bs)
    return out if co == c.out_channels else out[:, : c.out_channels]


def cat_frames(parts):
    """Concatenate along the frames into a channels-last tensor (torch.cat does not keep that layout for slices)."""
    out = cl_empty(
        parts[0].shape[1], sum(p.shape[2] for p in parts), *parts[0].shape[3:], parts[0]
    )
    t0 = 0
    for p in parts:
        out[:, :, t0 : t0 + p.shape[2]] = p
        t0 += p.shape[2]
    return out


def hand(fn, x, *args):
    """fn([x], *args) with this frame's reference to x dropped, so that fn can release it when it is done with it.
    cuDNN's autotuning leaves cached blocks of workspace sizes behind: they are released between stages."""
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 24 * 2**30:
        torch.cuda.empty_cache()
    holder = [x]
    del x
    return fn(holder, *args)


def resnet(holder, r, pre=None):
    """A ResnetBlock3D without up- or downsampling (the decoder's blocks have only those).  The convolutions run
    without their biases: `pre` (the bias of the convolution that produced the input) is folded into the first
    normalisation and the residual sum, conv1's into the second, conv2's (and the shortcut's) into the residual sum.  Returns
    (output, None).  holder: a one-element list with the input (see hand)."""
    x = holder.pop()
    b1, b2 = r.conv1.bias.detach(), r.conv2.bias.detach()
    if (
        x.numel() * x.element_size() > 12 * 2**30
    ):  # x + a normalised copy + an output would not fit: normalise per group
        h = conv(x, r.conv1, r.norm1, add_bias=False, pre=pre)
    else:
        h = conv(gn_silu(x, r.norm1, pre=pre), r.conv1, add_bias=False)
    if h.numel() * h.element_size() > 12 * 2**30:
        h = conv(h, r.conv2, r.norm2, add_bias=False, pre=b1)
    else:
        h = conv(gn_silu(h, r.norm2, out=h, pre=b1), r.conv2, add_bias=False)
    if (
        r.conv_shortcut is not None
    ):  # the residual is the shortcut of (x + pre): a linear map
        x = conv(x, r.conv_shortcut, add_bias=False)
        b2 = b2 + r.conv_shortcut.bias.detach()
        if pre is not None:
            b2 = (
                b2
                + r.conv_shortcut.weight.reshape(r.conv_shortcut.out_channels, -1) @ pre
            )
    elif pre is not None:  # the residual is x + pre itself
        b2 = b2 + pre
    return cl_add_scale(x, h, 1.0 / r.output_scale_factor, b2), None


def shuffle(y, xs, zs):
    """(1, 8C, g, H, W) channels-last, channels (x y z c) -> (1, C, g zs, H xs, W xs) channels-last."""
    b, c8, g, h, w = y.shape
    c = c8 // (xs * xs * zs)
    return (
        y.permute(0, 2, 3, 4, 1)
        .reshape(b, g, h, w, xs, xs, zs, c)
        .permute(0, 1, 6, 2, 4, 3, 5, 7)
        .reshape(b, g * zs, h * xs, w * xs, c)
        .permute(0, 4, 1, 2, 3)
    )


def upsample(holder, up, g=None):
    """An Upsample3D as a stream: for each group of output frames, the 1x1x1 convolution and the pixel shuffle
    (space x2, time x2 if temporal_up, then the duplicated frame dropped) are computed for the few input frames the
    group's causal 3x3x3 convolution reads, so that the full shuffled tensor never exists (22 GB at 1080p).
    holder: see resnet.  Returns (output, the bias of the final convolution)."""
    x = holder.pop()
    _b, _c, t, h, w = x.shape
    xs, zs = up.spatial_ratio, up.temporal_ratio
    H, W = h * xs, w * xs
    T = t * zs - (zs - 1)  # output frames
    upc, kt = up.conv, up.conv.kernel_size[0]
    if getattr(upc, "_cl", None) is None or upc._cl.shape != upc.weight.shape:
        upc._cl, upc._clb = upc.weight.detach().to(memory_format=CL3), upc.bias.detach()
    wt, bs = upc._cl, upc._clb
    g = g or max(1, int(LIMIT // (upc.out_channels * H * W)) - kt + 1)

    if zs == 1 and kt > 1:
        from .stream import spatial

        cached = spatial(x, up, g)
        if cached is not None:
            return cached

    def shuffled(a, end):
        """Physical planes [a, end) after channel-to-space/time shuffle."""
        j0, j1 = a // zs, (end + zs - 1) // zs
        planes = shuffle(conv11(fix0(x[:, :, j0:j1]), up.upscale_conv), xs, zs)
        return planes[:, :, a - zs * j0 : end - zs * j0]

    out = cl_empty(upc.out_channels, T, H, W, x)
    for f0, f1 in frames(T, g, min(3, g) if kt > 1 else None):
        start = f0 - (kt - 1)
        # Temporal shuffle drops plane 1. Every logical j <= 0 reads
        # plane 0, including the halo of a chunk starting at frame 1 or 2.
        if start <= 0:
            sh = shuffled(0, f1 + zs - 1)
            xi = cat_frames([sh[:, :, :1]] * (1 - start) + [sh[:, :, zs:]])
        else:
            xi = shuffled(start + zs - 1, f1 + zs - 1)
        cudnn_conv(fix0(xi), wt, upc.padding, out[:, :, f0:f1])
    return out, bs


class FastUpper:
    """Block 1's resnets and upsampler, blocks 2 and 3, and the output layers of the decoder."""

    def __init__(self, dec):
        self.b1, self.up1, self.b2, self.b3 = (
            dec.up_blocks[1],
            dec.up_blocks[1].upsamplers[0],
            dec.up_blocks[2],
            dec.up_blocks[3],
        )
        self.norm_out, self.conv_out = dec.conv_norm_out, dec.conv_out

    def __call__(self, f1, ncdhw=False, pre=None):
        """f1: (1, 512, 11, H/4, W/4), the trunk of level 1 (block 0's output; any layout) -> (1, 3, 21, H, W).
        pre: the pending bias of the trunk's last convolution (see FastTrunk)."""
        if (
            torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 4 * 2**30
        ):  # cached blocks of other sizes
            torch.cuda.empty_cache()  # (from other resolutions or the VAE's own path)
        x = cl(f1)
        for r in self.b1.resnets:
            x, pre = hand(resnet, x, r, pre)
        x, pre = hand(upsample, x, self.up1)
        for r in self.b2.resnets:
            x, pre = hand(resnet, x, r, pre)
        from .stream import Tail

        up = self.b2.upsamplers[0]
        plan = Tail(self, up, x)
        if plan.enabled:
            return plan.execute(x, ncdhw)
        x, pre = hand(upsample, x, up)
        for r in self.b3.resnets:
            x, pre = hand(resnet, x, r, pre)
        if x.numel() * x.element_size() <= 12 * 2**30:
            x = conv(gn_silu(x, self.norm_out, pre=pre), self.conv_out)
        else:
            x = conv(x, self.conv_out, self.norm_out, pre=pre)
        return x.contiguous() if ncdhw else x


def attention(x, attn):
    """The mid block's per-frame attention: the original module on a NCDHW copy of the (small) 1/8-resolution tensor."""
    xa = (
        x.permute(0, 2, 1, 3, 4)
        .reshape(x.shape[2], x.shape[1], *x.shape[3:])
        .contiguous()
    )  # (f, c, h, w): frames as the batch
    return cl(
        attn(xa, temb=None)[None].permute(0, 2, 1, 3, 4)
    )  # back to (1, c, f, h, w)


def downsample(holder, ds):
    """A Downsample3D (a strided causal convolution: space x2, and time x2 when temporal_down) on groups of output
    frames.  holder: see resnet.  Returns (output, None)."""
    x = holder.pop()
    c = ds.conv
    kt, st = c.kernel_size[0], c.stride[0]
    ci, t, h, w = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    co = c.out_channels
    if getattr(c, "_cl", None) is None or c._cl.shape != c.weight.shape:
        c._cl, c._clb = c.weight.detach().to(memory_format=CL3), c.bias.detach()
    wt, bs = c._cl, c._clb
    tout = (t + 2 * (kt // 2) - kt) // st + 1  # 21 -> 21 (kt 1), 11 (kt 3)
    hp, wp = (h + 1, w + 1) if ds.padding == 0 and ds.spatial_down else (h, w)
    g = max(
        1, int(LIMIT // (max(co, ci) * hp * wp) - kt + 1) // st
    )  # output frames per group
    out = cl_empty(co, tout, hp // 2, wp // 2, x)
    for t0, t1 in frames(tout, g, min(3, g) if kt > 1 else None):
        s, e = (
            st * t0 - (kt - 1),
            st * (t1 - 1) + 1,
        )  # input frames [s, e): output t reads st t - kt + 1 .. st t
        xi = x[:, :, max(s, 0) : e]
        if s < 0:
            xi = cat_frames(
                [xi[:, :, :1]] * (-s) + [xi]
            )  # before the start: replicated, as the VAE does
        if ds.padding == 0 and ds.spatial_down:
            xi = cl(
                F.pad(xi, (0, 1, 0, 1))
            )  # the VAE pads space itself (right and bottom): its convolution has no padding
        cudnn_conv(fix0(xi), wt, c.padding, out[:, :, t0:t1], stride=[st, 2, 2])
    bias_(out, bs)
    del x
    return out, None


class FastTrunk:
    """conv_in, the mid block and block 0 of the decoder."""

    def __init__(self, dec):
        self.conv_in, self.mid, self.b0 = dec.conv_in, dec.mid_block, dec.up_blocks[0]

    def __call__(self, z):
        """z: (1, 16, t, H/8, W/8) bf16, the decoder's input scale -> (1, 512, 2t-1, H/4, W/4) channels-last, pending bias."""
        x = conv(z, self.conv_in)
        x, _ = hand(resnet, x, self.mid.resnets[0])
        x = attention(x, self.mid.attentions[0])
        x, pre = hand(resnet, x, self.mid.resnets[1])
        for r in self.b0.resnets:
            x, pre = hand(resnet, x, r, pre)
        return hand(upsample, x, self.b0.upsamplers[0])


class FastDecoder:
    def __init__(self, dec):
        self.trunk, self.upper = FastTrunk(dec), FastUpper(dec)

    def __call__(self, z, ncdhw=True):
        f1, pre = self.trunk(z)
        return self.upper(f1, ncdhw=ncdhw, pre=pre)


class FastEncoder:
    """The whole encoder: (1, 3, T, H, W) in [-1, 1] bf16 (T = 4k + 1) -> the latent moments (1, 32, k + 1, H/8, W/8),
    NCDHW; sample them with DiagonalGaussianDistribution as the VAE does."""

    def __init__(self, enc):
        self.enc = enc

    def __call__(self, x):
        e = self.enc
        x, pre = conv(x, e.conv_in), None
        for blk in e.down_blocks:
            for r in blk.resnets:
                x, pre = hand(resnet, x, r, pre)
            if blk.downsamplers is not None:
                x, pre = hand(downsample, x, blk.downsamplers[0])
        x, pre = hand(resnet, x, e.mid_block.resnets[0], pre)
        x = attention(x, e.mid_block.attentions[0])
        x, pre = hand(resnet, x, e.mid_block.resnets[1])
        return conv(gn_silu(x, e.conv_norm_out, pre=pre), e.conv_out).contiguous()


def blocks(x, layers):
    pre = None
    for b in layers:
        for layer in b.resnets:
            x, pre = hand(resnet, x, layer, pre)
        if b.downsamplers is not None:
            x, pre = hand(downsample, x, b.downsamplers[0])
    return x, pre


def stem(e, x):
    x, pre = blocks(conv(x, e.conv_in), e.down_blocks[:2])
    if pre is not None:
        raise RuntimeError("Unexpected pending encoder bias")
    return x


def tail(e, x):
    x, pre = blocks(x, e.down_blocks[2:])
    x, pre = hand(resnet, x, e.mid_block.resnets[0], pre)
    x = attention(x, e.mid_block.attentions[0])
    x, pre = hand(resnet, x, e.mid_block.resnets[1])
    return conv(gn_silu(x, e.conv_norm_out, pre=pre), e.conv_out).contiguous()


def _bind(model, kind, fn):
    """Limit inference optimizations to this denoiser instance."""
    for layer in model.modules():
        if isinstance(layer, kind):
            layer.forward = fn.__get__(layer, type(layer))


def patch_adaln(model):
    from models.dit import modulation as M

    def forward(self, hid, emb, layer, mode, cache=None, branch_tag="", hid_len=None):
        idx = self.layers.index(layer)
        emb = M.rearrange(emb, "b (d l g) -> b d l g", l=len(self.layers), g=3)[
            ..., idx, :
        ]
        emb = M.expand_dims(emb, 1, hid.ndim + 1)
        if (
            emb.shape[0] != 1
        ):  # several samples: per-sample repetition (the original path)
            emb = cache(
                f"emb_repeat_{idx}_{branch_tag}",
                lambda: M.slice_inputs(
                    torch.cat(
                        [e.repeat(l, *([1] * e.ndim)) for e, l in zip(emb, hid_len)]
                    ),
                    dim=0,
                ),
            )
        shiftA, scaleA, gateA = emb.unbind(-1)
        shiftB, scaleB, gateB = (
            getattr(self, f"{layer}_shift", None),
            getattr(self, f"{layer}_scale", None),
            getattr(self, f"{layer}_gate", None),
        )
        if mode == "in":
            return hid.mul_(scaleA + scaleB).add_(shiftA + shiftB)
        if mode == "out":
            return hid.mul_(gateA + gateB)
        raise NotImplementedError

    _bind(model, M.AdaSingle, forward)


@triton.jit
def _rope(
    T,
    F,
    OUT,
    SH,
    SL,
    SD,
    L,
    ROT: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16: tl.constexpr,
):
    """One row r (= head * L + position), the head's D channels: the first ROT (interleaved pairs 2j, 2j+1) are rotated
    by the position's frequencies, the rest are copied.  Even channel 2j: t[2j] cos - t[2j+1] sin; odd: t[2j+1] cos + t[2j] sin."""
    r = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, BLOCK).to(tl.int64)
    inb, rot, odd = p < D, p < ROT, p % 2
    l = r % L
    base = (r // L) * SH + l * SL
    tail = tl.load(T + base + p * SD, mask=inb & (p >= ROT), other=0.0).to(tl.float32)
    pair = p // 2
    te = tl.load(T + base + 2 * pair * SD, mask=inb & rot, other=0.0).to(tl.float32)
    to = tl.load(T + base + (2 * pair + 1) * SD, mask=inb & rot, other=0.0).to(
        tl.float32
    )
    f = tl.load(F + l * ROT + p, mask=inb & rot, other=0.0).to(
        tl.float32
    )  # the reference casts the table to float32
    o = tl.where(
        odd == 0, te * tl.cos(f) - to * tl.sin(f), to * tl.cos(f) + te * tl.sin(f)
    )
    o = tl.where(rot, o, tail)
    if BF16:
        tl.store(OUT + r * D + p, o.to(tl.bfloat16), mask=inb)
    else:
        tl.store(OUT + r * D + p, o, mask=inb)


def rope_fused(freqs, t):
    """freqs (L, rot) float32, the reference's per-position table; t (L, h, d) any strides -> (L, h, d) view of a
    contiguous (h, L, d) tensor, the reference's layout.  The first rot channels are rotated, the rest copied."""
    L, h, d = t.shape
    rot = freqs.shape[-1]
    if freqs.numel() != L * rot or freqs.shape[0] != L or rot % 2 or rot > d:
        raise NotImplementedError((tuple(freqs.shape), (L, h, d)))
    freqs = freqs.contiguous()
    out = torch.empty((h, L, d), dtype=t.dtype, device=t.device)
    _rope[(h * L,)](
        t,
        freqs,
        out,
        t.stride(1),
        t.stride(0),
        t.stride(2),
        L,
        ROT=rot,
        D=d,
        BLOCK=max(8, triton.next_power_of_2(d)),
        BF16=t.dtype == torch.bfloat16,
        num_warps=1,
    )
    return out.permute(1, 0, 2)


def patch_rope(model):
    from models.dit import rope as R

    def forward(self, q, k, shape, cache):
        freqs = cache("rope_freqs_3d", lambda: self.get_freqs(shape))
        return rope_fused(freqs, q), rope_fused(freqs, k)

    _bind(model, R.NaRotaryEmbedding3d, forward)


@triton.jit
def _rotate(
    x,
    cosine,
    sine,
    out,
    token_stride,
    head_stride,
    dim_stride,
    length,
    rot: tl.constexpr,
    dim: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row % length
    ch = tl.arange(0, width).to(tl.int64)
    base = token * token_stride + (row // length) * head_stride
    value = tl.load(x + base + ch * dim_stride, mask=ch < dim, other=0.0).to(tl.float32)
    partner = tl.load(x + base + (ch ^ 1) * dim_stride, mask=ch < rot, other=0.0).to(
        tl.float32
    )
    c = tl.load(cosine + token * rot + ch, mask=ch < rot, other=1.0)
    s = tl.load(sine + token * rot + ch, mask=ch < rot, other=0.0)
    rotated = value * c + tl.where(ch % 2 == 0, -partner, partner) * s
    tl.store(out + row * dim + ch, tl.where(ch < rot, rotated, value), mask=ch < dim)


def rotate(x, tables):
    c, s = tables
    length, h, d = x.shape
    if (
        c.numel() != length * c.shape[-1]
        or c.shape != s.shape
        or c.shape[0] != length
        or c.shape[-1] > d
        or c.shape[-1] % 2
    ):
        raise ValueError("Unexpected rotary table")
    out = torch.empty((h, length, d), device=x.device, dtype=x.dtype)
    _rotate[(h * length,)](
        x,
        c,
        s,
        out,
        *x.stride(),
        length,
        rot=c.shape[-1],
        dim=d,
        width=triton.next_power_of_2(d),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out.permute(1, 0, 2)


@triton.jit
def _apply_rms(
    x, inv, w, out, n, dim: tl.constexpr, weighted: tl.constexpr, width: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * width + tl.arange(0, width)
    a = tl.load(x + i, i < n, 0.0).to(tl.float32)
    scale = tl.load(inv + i // dim, i < n, 0.0)
    y = a * scale
    if weighted:
        y = y * tl.load(w + i % dim).to(tl.float32)
    tl.store(out + i, y, i < n)


def patch_rms(model):
    from apex.normalization import FusedRMSNorm

    previous = FusedRMSNorm.forward

    def forward(self, x):
        if (
            (self.weight is not None and self.weight.numel() != x.size(-1))
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.numel() * x.element_size() < 256 * 2**10
        ):
            return previous(self, x)
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps).contiguous()
        x = x.contiguous()
        out = torch.empty_like(x)
        weight = self.weight if self.weight is not None else x
        _apply_rms[(triton.cdiv(x.numel(), 512),)](
            x,
            inv,
            weight,
            out,
            x.numel(),
            dim=x.size(-1),
            weighted=self.weight is not None,
            width=512,
            enable_fp_fusion=False,
        )
        return out

    _bind(model, FusedRMSNorm, forward)


def patch_3b(model):
    from models.dit_v2.modulation import AdaSingle, expand_dims
    from models.dit_v2.rope import NaMMRotaryEmbedding3d

    native_ada = AdaSingle.forward

    def ada(self, hid, emb, layer, mode, cache=None, branch_tag="", hid_len=None):
        if emb.shape[0] != 1 or hid_len is None or cache is None:
            kwargs = {"branch_tag": branch_tag, "hid_len": hid_len}
            if cache is not None:
                kwargs["cache"] = cache
            return native_ada(self, hid, emb, layer, mode, **kwargs)
        idx = self.layers.index(layer)

        def compact():
            grouped = emb.reshape(1, -1, len(self.layers), 3)[..., idx, :]
            return expand_dims(grouped, 1, hid.ndim + 1)

        # The native output head requests the same cached index as the video
        # attention branch. Preserve that lookup even though the head declares
        # only one layer. Only the repeated token dimension is elided.
        shift, scale, gate = cache(f"emb_repeat_{idx}_{branch_tag}", compact).unbind(-1)
        if mode == "in":
            return hid.mul_(scale + getattr(self, layer + "_scale")).add_(
                shift + getattr(self, layer + "_shift")
            )
        if mode == "out":
            return hid.mul_(gate + getattr(self, layer + "_gate"))
        raise ValueError(mode)

    _bind(model, AdaSingle, ada)

    def forward(self, vid_q, vid_k, vid_shape, txt_q, txt_k, txt_shape, cache):
        vf, tf = cache("mmrope_freqs_3d", lambda: self.get_freqs(vid_shape, txt_shape))

        def tables(f):
            f = f.float()
            return f.cos().contiguous(), f.sin().contiguous()

        video, text = cache("cross_mmrope_trig", lambda: (tables(vf), tables(tf)))
        return (
            rotate(vid_q, video),
            rotate(vid_k, video),
            rotate(txt_q, text),
            rotate(txt_k, text),
        )

    _bind(model, NaMMRotaryEmbedding3d, forward)


@triton.jit
def _rms(
    X,
    Y,
    W,
    L,
    DIM,
    SL,
    SH,
    NH,
    RPP: tl.constexpr,
    D: tl.constexpr,
    EPS,
    HAS_W: tl.constexpr,
):
    """Row r of L stands for token r // NH, head r % NH (offset (r // NH) * SL + (r % NH) * SH); the output is contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * RPP + tl.arange(0, RPP)
    cols = tl.arange(0, D)
    m = (rows[:, None] < L) & (cols[None, :] < DIM)
    off = (rows // NH).to(tl.int64) * SL + (rows % NH).to(tl.int64) * SH
    x = tl.load(X + off[:, None] + cols[None, :], mask=m, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, axis=1) / DIM + EPS)[:, None]
    if HAS_W:
        y = y * tl.load(W + cols, mask=cols < DIM, other=0.0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None].to(tl.int64) * DIM + cols[None, :],
        y.to(Y.dtype.element_ty),
        mask=m,
    )


def fast_rms_norm(x, weight=None, eps=1e-5):
    """RMSNorm over the last dimension of (N, dim) or (L, H, dim) tensors (unit stride in dim): float32 statistics, as
    the reference; the output is contiguous (N, dim)."""
    dim = x.shape[-1]
    if x.stride(-1) != 1:
        x = x.contiguous()
    if (
        x.dim() == 3 and not x.is_contiguous()
    ):  # heads cut out of a qkv projection: no copy
        L, NH, SL, SH = x.shape[0] * x.shape[1], x.shape[1], x.stride(0), x.stride(1)
    else:
        x = x.reshape(-1, dim)
        L, NH, SL, SH = x.shape[0], x.shape[0], 0, dim
    d = max(16, triton.next_power_of_2(dim))
    rpp = max(1, 4096 // d)
    y = torch.empty((L, dim), dtype=x.dtype, device=x.device)
    w = weight.detach().contiguous() if weight is not None else x
    _rms[(triton.cdiv(L, rpp),)](
        x, y, w, L, dim, SL, SH, NH, RPP=rpp, D=d, EPS=eps, HAS_W=weight is not None
    )
    return y


def patch_rms_norm(model, min_bytes=256 * 2**10):
    import apex.normalization as an

    orig = an.FusedRMSNorm.forward

    def forward(self, x):
        d = x.shape[-1]  # (N, dim) or (..., dim): rows of dim channels
        fast = (
            x.is_cuda
            and x.dtype != torch.float32
            and (self.weight is None or tuple(self.weight.shape) == (d,))
            and x.numel() * x.element_size() >= min_bytes
        )
        if fast:
            return fast_rms_norm(
                x.reshape(x.shape[0], -1, d) if x.dim() > 2 else x,
                self.weight,
                self.eps,
            ).reshape(x.shape)
        return orig(self, x)

    _bind(model, an.FusedRMSNorm, forward)
    return orig
