"""Full-resolution RGB temporal errors on adjacent displayed frames. All inputs are unpadded RGB uint8."""

import random
from functools import lru_cache

import cv2
import numpy as np
import torch

PAIR_METRICS = ("warp", "s_delta_lp")


def finite_mean(values):
    """Return the mean and support count over the same finite observations."""
    valid = [v for v in values if v is not None and np.isfinite(v)]
    return (float(np.mean(valid)), len(valid)) if valid else (None, 0)


@lru_cache(maxsize=4)
def _grid(h, w):
    return np.stack(
        np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)),
        axis=-1,
    )


def _inside(xy, h, w):
    x, y = xy[..., 0], xy[..., 1]
    return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def flow(prev_lr, current_lr):
    """Inverse map from current to previous HR. Same flow field/mask across output policies."""
    if not (
        prev_lr.dtype == current_lr.dtype == np.uint8
        and prev_lr.shape == current_lr.shape
    ):
        raise ValueError("Expected matching LR frames in RGB8")
    h, w = prev_lr.shape[:2]
    a, b = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in [prev_lr, current_lr]]

    def fb(u, v):
        return cv2.calcOpticalFlowFarneback(u, v, None, 0.5, 4, 15, 3, 5, 1.2, 0)

    f = fb(a, b)
    g = fb(b, a)
    xy = _grid(h, w) + g
    fp = cv2.remap(f, xy, None, cv2.INTER_LINEAR)
    valid = _inside(xy, h, w) & (
        np.sum((g + fp) ** 2, axis=-1) <= 0.01 * np.sum(g**2 + fp**2, axis=-1) + 0.5
    )
    H, W = 4 * h, 4 * w
    full = _grid(H, W) + 4 * cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(valid.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    mask[~_inside(full, H, W)] = 0
    return full, mask


def warp(prev_sr, current_sr, maps, valid):
    """Mean absolute warp error in 0..255 RGB units after bilinear resampling, averaged over retained pixels."""
    if not (
        prev_sr.shape == current_sr.shape == (*valid.shape, 3)
        and valid.dtype == np.uint8
    ):
        raise ValueError("Warp mask does not match SR frames")
    n = cv2.countNonZero(valid)
    if not n:
        return None
    pred = cv2.remap(prev_sr.astype(np.float32), maps, None, cv2.INTER_LINEAR)
    return cv2.norm(pred, current_sr.astype(np.float32), cv2.NORM_L1, valid) / (3 * n)


def psnr(a, b):
    mse = cv2.norm(a, b, cv2.NORM_L2SQR) / a.size
    return 99.0 if mse == 0 else float(10 * np.log10(65025 / mse))


def ssim(a, b):
    """RGB population SSIM with an 11-pixel Gaussian window and valid support."""

    def smooth(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    a, b = a.astype(np.float64), b.astype(np.float64)
    x, y = smooth(a), smooth(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    v = smooth(a * a) + smooth(b * b) - x * x - y * y
    cov = smooth(a * b) - x * y
    return float(
        (((2 * x * y + c1) * (2 * cov + c2)) / ((x * x + y * y + c1) * (v + c2))).mean()
    )


NR = ("musiq", "clipiqa", "maniqa", "niqe")


def grid(h, w, size):
    rows, cols = h // size, w // size
    top, left = (h % size) // 2, (w % size) // 2
    return [(top + r * size, left + c * size) for r in range(rows) for c in range(cols)]


class Moments:
    def __init__(self, dim=2048):
        self.count = 0
        self.sum_x = np.zeros(dim, np.float64)
        self.sum_xxT = np.zeros((dim, dim), np.float64)

    def update(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.sum_x.size or not np.isfinite(x).all():
            raise ValueError("Invalid pool3 features")
        self.count += len(x)
        self.sum_x += x.sum(axis=0)
        self.sum_xxT += x.T @ x

    def merge(self, other):
        if self.sum_x.shape != other.sum_x.shape:
            raise ValueError("Mismatched feature dimensions")
        self.count += other.count
        self.sum_x += other.sum_x
        self.sum_xxT += other.sum_xxT
        return self

    def gaussian(self):
        if self.count < 2:
            raise ValueError("Covariance requires at least two samples")
        mu = self.sum_x / self.count
        cov = (self.sum_xxT - np.outer(self.sum_x, mu)) / (self.count - 1)
        return mu, (cov + cov.T) * 0.5


def factor(stats):
    mean, cov = stats.gaussian()
    values, vec = np.linalg.eigh(cov)
    tol = max(1.0, values[-1]) * len(values) * np.finfo(float).eps
    if values[0] < -tol:
        raise ArithmeticError(f"Indefinite covariance {values[0]}")
    keep = values > tol
    return mean, float(values.sum()), vec[:, keep] * np.sqrt(values[keep])


def frechet(a, b):
    # Nuclear norm of L_a.T @ L_b is tr(sqrt(C_a^{1/2} C_b C_a^{1/2})).
    ma, ta, la = a
    mb, tb, lb = b
    cross = np.linalg.svd(la.T @ lb, compute_uv=False).sum()
    value = np.square(ma - mb).sum() + ta + tb - 2 * cross
    if value < -1e-8 * max(1.0, ta + tb):
        raise ArithmeticError(f"Negative Frechet distance {value}")
    return float(max(0.0, value))


def distances(pools):
    return {
        name: frechet(factor(a), factor(b)) if min(a.count, b.count) >= 2 else None
        for name, (a, b) in pools.items()
    }


class Metrics:
    """FP32 neural scores and independent FP64 FID pools for one dataset."""

    def __init__(self, device, paired):
        import lpips
        import pyiqa

        self.clip_index = 0
        self.device = device
        self.alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
        self.nr = {k: pyiqa.create_metric(k, device=device).eval() for k in NR}
        self.pools = {}
        if paired:
            from pytorch_fid.inception import InceptionV3
            from torchmetrics.functional.image.dists import DISTSNetwork

            self.dists = DISTSNetwork().eval().to(device)
            self.fid = (
                InceptionV3([3], resize_input=False, use_fid_inception=True)
                .to(device)
                .float()
                .eval()
            )
            self.pools = {
                k: (Moments(), Moments()) for k in ("patch_fid_299", "frame_fid")
            }

    def tensor(self, image):
        return (
            torch.as_tensor(image, device=self.device).permute(2, 0, 1)[None].float()
            / 255
        )

    @torch.inference_mode()
    def scores(self, sr, gt, prev, index):
        x = self.tensor(sr)
        result = {}
        for k, model in self.nr.items():
            seed = 202700 + 21 * self.clip_index + index
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            result[k] = model(x).item()
        if index % 3 == 0:
            result["musiq_stride3"] = result["musiq"]
        if prev is not None:
            result["s_delta_lp"] = self.alex(
                2 * x - 1, 2 * self.tensor(prev) - 1
            ).item()
        if gt is not None:
            y = self.tensor(gt)
            result.update(
                lpips=self.alex(2 * x - 1, 2 * y - 1).item(),
                dists=self.dists(x, y).item(),
            )
        return result

    def update_fid(self, sr, gt):
        for view, states in self.pools.items():
            for state, rgb in zip(states, (sr, gt)):
                state.update(self.features(torch.from_numpy(np.stack(rgb)), view))

    def distances(self):
        return distances(self.pools)

    def features(self, rgb, view):
        result = []
        size = {"patch_fid_299": 299, "frame_fid": None}[view]
        h, w = rgb.shape[1:3]
        coords = grid(h, w, size) if size else [(0, 0)]
        if not coords:
            return np.empty((0, 2048), dtype=np.float32)
        # Chunk before conversion, keeping even the largest 1080p view bounded.
        with (
            torch.inference_mode(),
            torch.autocast("cuda", enabled=False),
            torch.backends.cudnn.flags(
                enabled=True,
                benchmark=False,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ),
        ):
            for frames in rgb.split(2):
                tiles = (
                    [frames[:, y : y + size, x : x + size] for y, x in coords]
                    if size
                    else [frames]
                )
                for batch in torch.cat(tiles).split(32):
                    inp = (
                        batch.to(self.device)
                        .permute(0, 3, 1, 2)
                        .contiguous()
                        .float()
                        .div_(255)
                    )
                    if size != 299:
                        inp = torch.nn.functional.interpolate(
                            inp,
                            (299, 299),
                            mode="bicubic",
                            align_corners=False,
                            antialias=True,
                        ).clamp_(0, 1)
                    out = self.fid(inp)[0].flatten(1)
                    if out.dtype != torch.float32 or out.shape != (len(batch), 2048):
                        raise ValueError("Expected 2048 FP32 pool features per sample")
                    result.append(out.cpu().numpy())
        return np.concatenate(result)
