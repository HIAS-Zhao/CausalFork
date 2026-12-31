"""Local RGB8 agreement in decibels."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def tile_psnr(a, b, k=128, edges=True):
    if a.shape != b.shape or a.ndim != 4 or a.shape[-1] != 3:
        raise ValueError("Expected matching THWC frames")
    err = (a.float() - b.float()).square().mean(-1).unsqueeze(1)
    cells = F.avg_pool2d(err, k, k, ceil_mode=edges, count_include_pad=False)
    return 10 * torch.log10(65025 / cells.clamp_min(1e-6))


def relative_rms(pred, ref, dove=False):
    """Compare unscaled frame-zero means in BCTHW posteriors."""
    x, y = (v[:, :16, :1] for v in (pred, ref))
    if dove:
        err = (x.float() - y.float()).square().mean()
        power = y.float().square().mean().clamp_min(1e-9)
        return (err / power).sqrt().item()
    x, y = x[0, :, 0].float(), y[0, :, 0].float()
    err = (x - y).square().mean(0)
    power = y.square().mean(0)
    return (err.mean() / power.mean().clamp_min(1e-9)).sqrt().item()


def _db(mse):
    return 10 * np.log10(65025.0 / np.maximum(mse, 1e-6))


def seed_prefix(pred, ref):
    """Five-frame Checked probe over complete 128-pixel tiles."""
    n, h, w, _ = pred.shape
    if n != 5 or pred.shape != ref.shape or min(h, w) < 128:
        raise ValueError("Expected five aligned frames with complete tiles")
    h, w = h // 128 * 128, w // 128 * 128
    err = (pred[:, :h, :w].float() - ref[:, :h, :w].float()).square()
    mse = err.reshape(n, h // 128, 128, w // 128, 128, 3).mean((2, 4, 5))
    return float(_db(mse.cpu().numpy()).mean())


def window_agreement(sr_win, ref_win, is_tail=False):
    """Compare aligned RGB8 frames. Tail inputs contain only newly delivered frames."""
    if (
        len(sr_win) != len(ref_win)
        or not 1 <= len(sr_win) <= 21
        or (not is_tail and len(sr_win) != 21)
    ):
        raise ValueError("Expected a full 21-frame window or a nonempty tail")
    q, total, pixels = [], 0, 0
    for sr, ref in zip(sr_win, ref_win, strict=True):
        sr, ref = np.asarray(sr), np.asarray(ref)
        if (
            sr.shape != ref.shape
            or sr.ndim != 3
            or sr.shape[-1] != 3
            or sr.dtype != np.uint8
            or ref.dtype != np.uint8
        ):
            raise ValueError("Expected aligned RGB8 reference frames")
        errors = []
        for y in range(0, len(sr), 128):
            for x in range(0, sr.shape[1], 128):
                tile = np.s_[y : y + 128, x : x + 128]
                sse = round(cv2.norm(sr[tile], ref[tile], cv2.NORM_L2SQR))
                total += sse
                errors.append(sse / sr[tile].size)
        pixels += sr.size
        q.append(_db(errors).mean())
    tail = float(np.mean(q[-5:]))
    prefix = None if is_tail else float(np.mean(q[:5]))
    suffix = None if is_tail else float(np.mean(q[5:]))
    return {
        "prefix": prefix,
        "suffix": suffix,
        "tail": tail,
        "segment": tail if is_tail else min(prefix, suffix, tail),
        "pooled": float(_db(total / pixels)),
    }
