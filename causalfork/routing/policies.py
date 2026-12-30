"""Balanced first-frame decisions and Checked shot inheritance."""

from dataclasses import dataclass

import numpy as np

from .agreement import relative_rms, seed_prefix, tile_psnr


def balanced(q, tiles, u=1.0):
    cells = np.asarray(tiles, dtype=np.float64).ravel()
    if (
        not len(cells)
        or not np.isfinite(cells).all()
        or not np.isfinite([q, u]).all()
        or u <= 0
    ):
        raise ValueError("Invalid first-frame score or scale")
    p1, p10 = np.quantile(cells, [0.01, 0.10])
    if q < 27 * u or p1 < 18 * u or np.mean(cells < 20) >= 0.05:
        return "restart"
    if q < 32 * u or p10 < 23 * u or np.mean(cells < 22) >= 0.05:
        return "switch_head"
    return "accept"


def first_frame(pred, local, u=1.0):
    return balanced(
        tile_psnr(pred[:1], local[:1]).mean().item(),
        tile_psnr(pred[:1], local[:1], 64).cpu().numpy(),
        u,
    )


def histogram(frame):
    sample = frame[::4, ::4].reshape(-1, 3)
    counts = np.histogramdd(sample, bins=(8, 8, 8), range=((0, 256),) * 3)[0]
    return (counts.ravel() / len(sample)).astype(np.float32)


def distance(a, b):
    return float(np.sqrt(max(0.0, 1.0 - np.sqrt(a * b).sum())))


@dataclass
class Checked:
    """Keep one instance per video. Encoder checks always run."""

    tau_e: float = 0.19804663956165314
    tau_d: float = 33.42
    inherit_shots: bool = True
    dove: bool = False
    anchor: float | None = None
    previous: np.ndarray | None = None

    def reencode(self, pred, original):
        return relative_rms(pred, original, self.dove) > self.tau_e

    def probe(self, raw, overlap=False):
        prev = self.previous
        self.previous = histogram(raw[-1])
        return (
            not self.inherit_shots
            or overlap
            or prev is None
            or self.anchor is None
            or self.tau_d <= self.anchor < self.tau_d + 1
            or distance(prev, histogram(raw[0])) > 0.14
        )

    def compare(self, pred, local):
        self.anchor = (
            tile_psnr(pred[:5], local[:5], edges=False).mean().item()
            if self.dove
            else seed_prefix(pred[:5], local[:5])
        )
        return self.accept

    @property
    def accept(self):
        return self.anchor is not None and self.anchor >= self.tau_d
