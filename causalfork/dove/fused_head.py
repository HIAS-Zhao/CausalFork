"""BF16 layout and modulation kernels with a PyTorch reference path."""

import torch
import torch.nn.functional as F

from ..models.fork_head import render_dove

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@torch.inference_mode()
def render(head, lr, zq, T, start=0, end=21, group=3):
    lr = torch.as_tensor(lr, device=T.device)
    if not (
        0 <= start < end <= len(lr)
        and group > 0
        and T.ndim == 5
        and zq.ndim == 5
        and lr.ndim == 4
        and lr.size(-1) == 3
        and T.shape[:2] == (1, 512)
        and T.size(2) >= end // 2 + 2
        and lr.shape[1] <= T.size(3)
        and lr.shape[2] <= T.size(4)
        and zq.shape[:2] == (1, 16)
        and zq.size(2) > (end + 2) // 4
    ):
        raise ValueError("Invalid frame range or trunk support")
    if (
        triton is not None
        and T.is_cuda
        and T.dtype == torch.bfloat16
        and T.is_contiguous()
        and T.numel() < 2**31
        and group * lr.size(1) * lr.size(2) * 1552 < 2**31
        and head.reduce.weight.is_contiguous(memory_format=torch.channels_last)
    ):
        return _fast(head, lr, zq, T, start, end, group)
    return render_dove(head, lr, zq, T, start, end, group)


if triton is not None:

    @triton.jit
    def _triplets(
        x, emb, out, C, F, first, W: tl.constexpr, H: tl.constexpr, S: tl.constexpr
    ):
        block = tl.program_id(0)
        t = tl.program_id(1)
        pi = block // 49 * 32 + tl.arange(0, 32)
        ci = block % 49 * 32 + tl.arange(0, 32)
        valid = pi < W * H
        p = pi // W * S + pi % W
        if block % 49 < 48:
            j = (t + first + 1) // 2 + block % 49 // 16 - 1
            v = tl.load(
                x + (ci[:, None] % 512) * C + j * F + p[None, :],
                mask=(j >= 0) & valid[None, :],
                other=0.0,
            )
            tl.store(
                out + (t * W * H + pi[:, None]) * 1552 + ci[None, :],
                tl.trans(v) * 0.5,
                mask=valid[:, None],
            )
        else:
            e = tl.load(emb + t * 16 + tl.arange(0, 16))
            tl.store(
                out
                + (t * W * H + pi[:, None]) * 1552
                + 1536
                + tl.arange(0, 16)[None, :],
                e[None, :],
                mask=valid[:, None],
            )

    @triton.jit
    def _mod(x, skip, gb, out, N, C: tl.constexpr, ADD: tl.constexpr):
        i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        t = tl.program_id(1)
        v = tl.load(x + t * N + i, mask=i < N, other=0.0)
        if ADD:
            residual = tl.load(skip + t * N + i, mask=i < N, other=0.0)
            v = (v.to(tl.float32) + residual.to(tl.float32)).to(tl.bfloat16)
        g = tl.load(gb + t * 2 * C + i % C)
        b = tl.load(gb + t * 2 * C + C + i % C)
        gain = (g.to(tl.float32) + 1.0).to(tl.bfloat16)
        a = (v.to(tl.float32) * gain.to(tl.float32)).to(tl.bfloat16)
        y = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
        tl.store(out + t * N + i, y, mask=i < N)

    def mod(x, gb, skip=None):
        if not (
            x.is_contiguous(memory_format=torch.channels_last)
            and gb.is_contiguous()
            and x.dtype == torch.bfloat16
            and gb.numel() == x.size(0) * 2 * x.size(1)
            and gb.device == x.device
            and (
                skip is None
                or (
                    skip.shape == x.shape
                    and skip.device == x.device
                    and skip.is_contiguous(memory_format=torch.channels_last)
                )
            )
        ):
            raise ValueError("Invalid modulation layout")
        y = torch.empty_like(x)
        n = x[0].numel()
        _mod[(triton.cdiv(n, 1024), len(x))](
            x,
            x if skip is None else skip,
            gb,
            y,
            n,
            x.size(1),
            skip is not None,
            enable_fp_fusion=False,
        )
        return y

    def forward_rest(head, packed, lr4, lr2, base, stats):
        cvec = F.silu(head.film["ctx"](stats))
        h = head.reduce(packed)
        for k, low in [(4, lr4), (2, lr2), (1, base)]:
            if k != 4:
                h = F.pixel_shuffle(getattr(head, "up" + str(2 * k))(h), 2)
            h = mod(
                getattr(head, "in" + str(k))(torch.cat([h, low.to(h.dtype)], 1)),
                head.film["in" + str(k)](cvec),
            )
            for i, blk in enumerate(getattr(head, "st" + str(k))):
                h = mod(blk.c2(F.silu(blk.c1(h))), head.film[f"b{k}_{i}"](cvec), h)
        return base + head.out(h)

    def _fast(head, lr, zq, T, start=0, end=21, group=3):
        from ..models.fork_head import phase_for, resize, summary

        _n, h, w, _ = lr.shape
        fstats = summary(T[:, :, start // 2 : end // 2 + 1])
        zstats = summary(zq[:, :, start // 4 : (end + 2) // 4 + 1])
        t = torch.arange(start, end, device=T.device)
        j = (t + 1) // 2
        stats = torch.cat(
            (zstats[(t + 3) // 4 - start // 4], fstats[j - start // 2]), 1
        )
        low = lr[start:end].permute(0, 3, 1, 2).float().div_(255)
        half, base = resize(low, 2), resize(low, 4)
        emb = head.pemb(phase_for(t)).contiguous()
        blocks = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for a in range(0, end - start, group):
                b = min(end - start, a + group)
                mat = torch.empty(
                    (b - a, h, w, 1552), dtype=torch.bfloat16, device=T.device
                )
                _triplets[(triton.cdiv(h * w, 32) * 49, b - a)](
                    T,
                    emb[a:],
                    mat,
                    T.stride(1),
                    T.stride(2),
                    a + start,
                    w,
                    h,
                    T.stride(3),
                )
                y = forward_rest(
                    head,
                    mat.permute(0, 3, 1, 2),
                    low[a:b],
                    half[a:b],
                    base[a:b],
                    stats[a:b],
                )
                blocks.append(
                    y.permute(0, 2, 3, 1)
                    .float()
                    .mul(255)
                    .round_()
                    .clamp_(0, 255)
                    .byte()
                )
                del mat, y
        return torch.cat(blocks).contiguous()
