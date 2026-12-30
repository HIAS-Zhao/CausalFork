"""Inference GroupNorm kernels for contiguous SeedVR2 VAE activations."""

import torch
import triton
import triton.language as tl

BLOCK = 4096
MIN_BYTES = 64 * 2**20
_ORIG_GN = {}


@triton.jit
def _gn_stats(X, PART, BASE, HW, STRIDE, NPS, CPG, BLOCK: tl.constexpr):
    """Flattened (row * CPG + seg, pid): one BLOCK of one channel segment of one (sample, frame, group) row."""
    program = tl.program_id(0).to(tl.int64)
    r2, pid = program // NPS, program % NPS
    row, seg = r2 // CPG, r2 % CPG
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    x = tl.load(X + tl.load(BASE + row) + seg * STRIDE + offs, mask=m, other=0.0).to(
        tl.float32
    )
    tl.store(PART + r2 * 2 * NPS + pid, tl.sum(x, axis=0))
    tl.store(PART + r2 * 2 * NPS + NPS + pid, tl.sum(x * x, axis=0))


@triton.jit
def _gn_apply(
    X,
    Y,
    W,
    B,
    MEAN,
    RSTD,
    BASE,
    HW,
    STRIDE,
    NPS,
    G,
    CPG,
    BLOCK: tl.constexpr,
    SILU: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    r2, pid = program // NPS, program % NPS
    row, seg = r2 // CPG, r2 % CPG
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    addr = tl.load(BASE + row) + seg * STRIDE + offs
    x = tl.load(X + addr, mask=m, other=0.0).to(tl.float32)
    c = (row % G) * CPG + seg  # one channel per program
    y = (x - tl.load(MEAN + row)) * tl.load(RSTD + row) * tl.load(W + c) + tl.load(
        B + c
    )
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(Y + addr, y.to(Y.dtype.element_ty), mask=m)


def _run(x, y, base, hw, stride, cpg, rows, num_groups, weight, bias, eps, silu):
    dev = x.device
    nps = triton.cdiv(hw, BLOCK)
    part = torch.empty(rows, cpg, 2, nps, device=dev, dtype=torch.float32)
    _gn_stats[(rows * cpg * nps,)](x, part, base, hw, stride, nps, cpg, BLOCK=BLOCK)
    s, q = part.sum(dim=(1, 3)).unbind(-1)
    L = hw * cpg
    mean = s / L
    var = (q / L - mean * mean).clamp_min(0.0)
    rstd = torch.rsqrt(var + eps)
    w = weight if weight is not None else x.new_ones(num_groups * cpg)
    b = bias if bias is not None else x.new_zeros(num_groups * cpg)
    _gn_apply[(rows * cpg * nps,)](
        x,
        y,
        w,
        b,
        mean,
        rstd,
        base,
        hw,
        stride,
        nps,
        num_groups,
        cpg,
        BLOCK=BLOCK,
        SILU=silu,
    )
    return y


def fast_group_norm(x, num_groups, weight=None, bias=None, eps=1e-6, silu=False):
    """GroupNorm over the channel dimension of a (N, C, *) tensor."""
    shape = x.shape
    x = x.contiguous()
    cpg = shape[1] // num_groups
    rows = shape[0] * num_groups
    hw = x[0].numel() // shape[1]  # elements per channel
    base = torch.arange(rows, device=x.device, dtype=torch.int64) * (hw * cpg)
    return _run(
        x,
        torch.empty_like(x),
        base,
        hw,
        hw,
        cpg,
        rows,
        num_groups,
        weight,
        bias,
        eps,
        silu,
    )


def fast_group_norm_frames(x, num_groups, weight=None, bias=None, eps=1e-6):
    """GroupNorm of a (B, C, T, H, W) tensor with statistics per (sample, frame, group), i.e. what
    ``rearrange(x, "b c t h w -> (b t) c h w")`` followed by GroupNorm computes, without the two copies."""
    B, C, T, H, W = x.shape
    cpg = C // num_groups
    x = x.contiguous()
    rows = B * T * num_groups
    r = torch.arange(rows, device=x.device, dtype=torch.int64)
    t, g = (r // num_groups) % T, r % num_groups
    base = (
        (r // (T * num_groups)) * C + g * cpg
    ) * T * H * W + t * H * W  # first element of the row
    return _run(
        x,
        torch.empty_like(x),
        base,
        H * W,
        T * H * W,
        cpg,
        rows,
        num_groups,
        weight,
        bias,
        eps,
        False,
    )


def _use_fast(x):
    return (
        torch.is_inference_mode_enabled()
        and x.is_cuda
        and x.dim() >= 2
        and x.dtype != torch.float32
        and x.numel() * x.element_size() >= MIN_BYTES
    )


def _fast_forward(self, x):
    if _use_fast(x):
        return fast_group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
    return _ORIG_GN["forward"](self, x)


def _fast_functional(input, num_groups, weight=None, bias=None, eps=1e-5):
    if _use_fast(input):
        return fast_group_norm(input, num_groups, weight, bias, eps)
    return _ORIG_GN["functional"](input, num_groups, weight, bias, eps)


def patch_group_norm():
    """nn.GroupNorm.forward and F.group_norm use the Triton kernels for large non-fp32 CUDA tensors (however the
    layer was created or imported)."""
    if not _ORIG_GN:
        _ORIG_GN["forward"] = torch.nn.GroupNorm.forward
        _ORIG_GN["functional"] = torch.nn.functional.group_norm
    torch.nn.GroupNorm.forward = _fast_forward
    torch.nn.functional.group_norm = _fast_functional
    return _ORIG_GN["forward"]


def patch_norm_wrappers():
    """Replace ``causal_norm_wrapper`` in the VAE modules by a copy-free version for GroupNorm on 5-D tensors."""
    import models.video_vae_v3.modules.attn_video_vae as ava
    import models.video_vae_v3.modules.video_vae as vv

    orig = ava.causal_norm_wrapper
    if getattr(orig, "_optimized", False):
        return orig

    def fast_wrapper(norm_layer, x):
        if isinstance(norm_layer, torch.nn.GroupNorm) and x.dim() == 5 and _use_fast(x):
            return fast_group_norm_frames(
                x,
                norm_layer.num_groups,
                norm_layer.weight,
                norm_layer.bias,
                norm_layer.eps,
            )
        return orig(norm_layer, x)

    fast_wrapper._optimized = True
    ava.causal_norm_wrapper = fast_wrapper
    vv.causal_norm_wrapper = fast_wrapper
    return orig
