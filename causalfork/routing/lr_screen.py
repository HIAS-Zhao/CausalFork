"""Screen a buffered LR window for persistent high-frequency detail."""

import numpy as np


def _luma(rgb):
    # Integer approximation to luma, rounded in 8-bit code values.
    y = np.add(rgb[..., 0], rgb[..., 2], dtype=np.int16)
    y += rgb[..., 1]
    y += rgb[..., 1]
    y += 2
    y >>= 2
    return y


def _tiles(values):
    # 16x16 means at stride 8. Only complete tiles enter the counts.
    h, w = (n // 8 for n in values.shape)
    b = values[: 8 * h, : 8 * w].reshape(h, 8, w, 8).sum((1, 3), dtype=np.int32)
    return (b[1:, 1:] + b[:-1, 1:] + b[1:, :-1] + b[:-1, :-1]) / 256.0


def lr_screen(raw):
    """Return True to bypass the student for a 21 x H x W x 3 RGB8 NumPy array."""
    if (
        raw.ndim != 4
        or raw.shape[0] != 21
        or raw.shape[3] != 3
        or raw.dtype != np.uint8
        or min(raw.shape[1:3]) < 16
    ):
        raise ValueError("Expected 21 RGB8 LR frames of at least 16x16 pixels")
    end = _luma(raw[20])
    pad = np.pad(end, 1, mode="edge")
    lap = 4 * end
    lap -= pad[2:, 1:-1]
    lap -= pad[:-2, 1:-1]
    lap -= pad[1:-1, 2:]
    lap -= pad[1:-1, :-2]
    np.abs(lap, out=lap)
    energy = _tiles(lap)
    extreme = energy >= 192
    textured = energy >= 96

    def support(i, j):
        a, b = _luma(raw[i]), _luma(raw[j])
        lo = np.minimum(np.minimum(a, b), end)
        hi = np.maximum(np.maximum(a, b), end)
        # The denominator includes all 256 pixels, even when few are stable.
        fixed = _tiles(lap * ((hi - lo) <= 16))
        mask = extreme | (textured & (fixed >= 40))
        return int(np.count_nonzero(mask))

    wide = support(10, 15)
    late = support(16, 18)
    return max(wide, late) >= 4
