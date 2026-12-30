"""Paired patch distillation with full-window conditioning."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import random

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from causalfork.models.fork_head import ForkHead, phase_for, resize, seed_stats, summary
from causalfork.training import optimize, options
from causalfork.training.losses import MixedGTLoss


def sample(record, dove, patch=64, teacher_only=False):
    if "position" in record:
        t, y, x = record["position"]
    else:
        t = random.randrange(21)
        h, w = record["lr"].shape[1:3]
        if "region" in record and min(h, w) >= 80:
            idx, slot = record["region"]
            rng = random.Random(7405 + idx)
            points = [
                (4 * rng.randrange(h // 4 - 19), 4 * rng.randrange(w // 4 - 19))
                for _ in range(30)
            ]
            y, x = points[0]
            if slot:
                y, x = next(
                    ((i, j) for i, j in points if abs(i - y) >= 64 or abs(j - x) >= 64),
                    points[1],
                )
            y += random.randrange(81 - patch)
            x += random.randrange(81 - patch)
        else:
            y, x = [random.randrange(n - patch + 1) for n in (h, w)]
    j = (t + 1) // 2
    z, features = record["latent"], record["trunk"]
    stats_fn = summary if dove else seed_stats
    stats = torch.cat([stats_fn(z)[(t + 3) // 4], stats_fn(features)[j]])[None]
    low = record["lr"][t].permute(2, 0, 1)[None].float() / 255
    planes = features[0, :, max(0, j - 1) : j + 2, y : y + patch, x : x + patch]
    planes = F.pad(planes, (0, 0, 0, 0, int(j == 0), int(j + 1 == features.size(2))))
    feat = planes.transpose(0, 1).reshape(1, 1536, patch, patch).float()

    def crop(im, s):
        return im[..., s * y : s * (y + patch), s * x : s * (x + patch)]

    def target(key):
        return crop(record[key][t].permute(2, 0, 1)[None], 4).float() / 255

    return (
        feat,
        crop(low, 1),
        crop(resize(low, 2), 2),
        crop(resize(low, 4), 4),
        stats,
        phase_for(torch.tensor([t])),
        target("teacher"),
        *(() if teacher_only else (target("gt"),)),
    )


def main():
    args = options(True)
    net = ForkHead()
    dove = args.backbone == "dove"
    if args.dry_run:
        record = {
            "lr": torch.randint(256, (21, 8, 8, 3), dtype=torch.uint8),
            "latent": torch.randn(1, 16, 7 if dove else 6, 4, 4),
            "trunk": torch.randn(1, 512, 13 if dove else 11, 8, 8),
            "teacher": torch.zeros(21, 32, 32, 3),
            "gt": torch.ones(21, 32, 32, 3),
        }
        batch = sample(record, dove, 8)
        pred = net(*batch[:6])
        pred.mean().backward()
        print(tuple(pred.shape))
        return
    if args.init:
        net.load_state_dict(load_file(args.init))
    prior = not dove and args.init is None
    loss = None if prior else MixedGTLoss().to(args.device)

    def objective(model, records, crop):
        patches = (sample(record, dove, teacher_only=prior) for record in records)
        batch = [
            torch.cat(items).to(args.device) for items in zip(*patches, strict=True)
        ]
        with torch.autocast("cuda", torch.bfloat16, enabled=batch[0].is_cuda):
            pred = model(*batch[:6])
        if prior:
            return ((pred.float() - batch[6]).square() + 1e-6).sqrt().mean() - 0.001
        return loss(pred, *batch[6:])

    refine = not dove and not prior
    steps = args.steps if args.steps is not None else (4000 if refine else 10000)
    schedule = [
        (
            "head",
            steps,
            8 if dove else (64 if prior else 48),
            1e-4 if refine else 3e-4,
            5e-6 if refine else 1e-5,
        )
    ]
    optimize(net, args, schedule, objective, 0.01, 1.0, 0.997 if refine else 0.998)


if __name__ == "__main__":
    main()
