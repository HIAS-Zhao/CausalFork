"""Posterior alignment and mixed-target reconstruction losses."""

import torch
import torch.nn.functional as F


def crop_loss(pred, target):
    """SeedVR2 warm start before full-frame alignment."""

    def moment(x, y):
        x, y = x.float(), y.float()
        power = y.square().mean((2, 3, 4), keepdim=True).clamp_min(0.0625)
        return ((x - y).square() / power).mean() + 0.1 * (
            1 - F.cosine_similarity(x, y, dim=1).mean()
        )

    return 0.95 * moment(pred[:, :16], target[:, :16]) + 0.05 * moment(
        pred[:, 16:], target[:, 16:]
    )


def feature_loss(p, target, mean):
    """Supplementary Eq. (5), identical per-example/channel scaling on both resolutions."""
    target = target.float()
    scale = target.square().mean((2, 3, 4), keepdim=True).clamp_min(0.0625).rsqrt()
    d = (p.float() - target) * scale
    loss = d.square().mean()
    if mean:
        loss = loss + 0.1 * d.abs().mean() + 0.2 * d.mean((-2, -1)).square().mean()
        loss = loss + 0.05 * (d.diff(dim=-1).abs().mean() + d.diff(dim=-2).abs().mean())
    return loss


def posterior_alignment_loss(p, target):
    if p.shape != target.shape or p.size(1) != 32:
        raise ValueError("Expected aligned B,32,T,H,W moments")
    mu, lv = p.chunk(2, 1)
    ref, logvar = target.chunk(2, 1)
    cosine = F.cosine_similarity(mu.float(), ref.float(), dim=1).mean()
    return 0.95 * (
        feature_loss(mu, ref, True) + 0.1 * (1 - cosine)
    ) + 0.05 * feature_loss(lv, logvar, False)


class MixedGTLoss(torch.nn.Module):
    """Eq. (4). Frozen AlexNet LPIPS and VGG DISTS, exact transferred weights."""

    weights = (1.0, 0.24, 0.35, 0.15)

    def __init__(self):
        super().__init__()
        import lpips
        from torchmetrics.functional.image import (
            structural_similarity_index_measure as ssim,
        )
        from torchmetrics.functional.image.dists import DISTSNetwork

        self.ssim = ssim
        self.alex = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
        self.dists = DISTSNetwork().eval().requires_grad_(False)

    def forward(self, raw, teacher, gt):
        # Uniform mean of a doubled batch = 0.5 * (teacher loss + GT loss).
        x = torch.cat((raw.float(), raw.float()))
        y = torch.cat((teacher, gt))
        rgb = x.clamp(0, 1)
        terms = [
            ((x - y).square() + 1e-6).sqrt().mean() - 0.001,
            1 - self.ssim(rgb, y, data_range=1.0),
            self.alex(2 * rgb - 1, 2 * y - 1).mean(),
            self.dists(rgb, y, require_grad=True).mean(),
        ]
        return sum(w * v for w, v in zip(self.weights, terms))
