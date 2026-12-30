"""Restore an RGB clip in 21-frame windows and write lossless PNGs."""

import argparse
import re
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch


def frames(path):
    shape = None
    for i, frame in enumerate(_decode(path)):
        if shape is None:
            shape = frame.shape
        if frame.shape != shape:
            raise ValueError(f"Inconsistent dimensions at frame {i} of {path}")
        yield frame


def _decode(path):
    if path.is_dir():

        def key(p):
            return [
                int(k) if k.isdigit() else k.lower() for k in re.split(r"(\d+)", p.name)
            ]

        for p in sorted(path.iterdir(), key=key):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Cannot decode {p}")
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        if not path.is_file():
            raise FileNotFoundError(path)
        stream = cv2.VideoCapture(str(path))
        try:
            if not stream.isOpened():
                raise ValueError(f"Cannot open {path}")
            expected = stream.get(cv2.CAP_PROP_FRAME_COUNT)
            count = 0
            while True:
                ok, bgr = stream.read()
                if not ok:
                    if (
                        np.isfinite(expected)
                        and expected > 0
                        and count != round(expected)
                    ):
                        raise ValueError(
                            f"Decoded {count} of {expected:g} frames in {path}"
                        )
                    break
                if bgr is None:
                    raise ValueError(f"Cannot decode frame {count} of {path}")
                count += 1
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            stream.release()


def windows(source):
    """Return the input window and the slice of newly delivered frames."""
    buf = deque(maxlen=21)
    count = 0
    for count, frame in enumerate(source, 1):
        buf.append(frame)
        if count % 21 == 0:
            yield np.stack(buf), slice(0, 21)
    if not count:
        raise ValueError("Empty input")
    if count < 21:
        buf.extend([buf[-1]] * (21 - count))
        yield np.stack(buf), slice(0, count)
    elif count % 21:
        yield np.stack(buf), slice(21 - count % 21, 21)


def active_window(raw, hd_active_crop=False):
    if hd_active_crop and raw.shape[1:3] == (270, 480):
        raw = raw[:, 1:-1]
    h, w = raw.shape[1:3]
    dy, dx = (-h) % 4, (-w) % 4
    y, x = dy // 2, dx // 2
    padded = np.pad(raw, ((0, 0), (y, dy - y), (x, dx - x), (0, 0)), mode="reflect")
    return (
        np.ascontiguousarray(padded),
        slice(4 * y, 4 * (y + h)),
        slice(4 * x, 4 * (x + w)),
    )


@torch.inference_mode()
def smoke(args):
    from causalfork.dove.fused_head import render
    from causalfork.models import load_students
    from causalfork.models.direct import prepare_dove
    from causalfork.models.fork_head import SeedRenderer

    dove = args.backbone == "dove"
    direct, head = load_students(args.checkpoints, "dove" if dove else "seedvr2", "cpu")
    raw = torch.randint(256, (21, 8, 8, 3), dtype=torch.uint8)
    x = prepare_dove(raw) if dove else raw.permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    z = direct(x)[:, :16]
    trunk = torch.randn(1, 512, 13 if dove else 11, *x.shape[-2:])
    out = (
        render(head, raw, z, trunk)
        if dove
        else SeedRenderer(head, raw, z, trunk, torch.zeros(512)).render()
    )
    print(tuple(z.shape), tuple(out.shape), out.dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="LR video or frame folder")
    p.add_argument("--output", type=Path, help="New PNG directory")
    p.add_argument("--weights", type=Path, help="Frozen backbone directory")
    p.add_argument(
        "--checkpoints",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
    )
    p.add_argument(
        "--backbone", choices=["seedvr2-7b", "seedvr2-3b", "dove"], default="seedvr2-7b"
    )
    p.add_argument(
        "--policy",
        choices=["fast_exact", "exact", "fast", "balanced", "checked"],
        default="balanced",
    )
    p.add_argument(
        "--hd-active-crop",
        action="store_true",
        help="Crop 270x480 to 268x480 for the HD-1080p benchmark (1072x1920 output)",
    )
    p.add_argument("--no-inherit-shots", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise both learned modules with synthetic conditioning on CPU",
    )
    args = p.parse_args()
    dove = args.backbone == "dove"
    if args.policy == ("fast_exact" if dove else "exact"):
        p.error("Incompatible backbone and exact policy")
    if args.dry_run:
        smoke(args)
        return
    if not all([args.input, args.output, args.weights]):
        p.error("Provide --input, --output and --weights")
    if args.output.exists():
        p.error("Use a new output directory")
    if not torch.cuda.is_available():
        p.error("Inference requires CUDA")
    if dove:
        from causalfork.dove.pipeline import DovePipeline

        pipe = DovePipeline(args.weights, args.checkpoints)
    else:
        from causalfork.seedvr2.pipeline import SeedPipeline

        pipe = SeedPipeline(
            args.weights,
            args.checkpoints,
            args.backbone[-2:],
            not args.no_inherit_shots,
        )
    args.output.mkdir(parents=True)
    index = 0
    for block, (raw, take) in enumerate(windows(frames(args.input))):
        window, ys, xs = active_window(raw, args.hd_active_crop)
        if min(window.shape[1:3]) < 32:
            p.error("Expected LR dimensions of at least 32")
        out = pipe(window, block, args.policy, bool(take.start))
        for rgb in out[take, ys, xs].cpu().numpy():
            if not cv2.imwrite(str(args.output / f"{index:06d}.png"), rgb[:, :, ::-1]):
                raise OSError("Cannot write output frame")
            index += 1


if __name__ == "__main__":
    main()
