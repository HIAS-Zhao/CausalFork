"""Train the LR posterior predictor from frozen, unscaled moments."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import random

import torch

from causalfork.models.direct import (
    DirectEncoder,
    crop_nominal,
    global_stats,
    prepare_dove,
)
from causalfork.training import optimize, options
from causalfork.training.losses import crop_loss, posterior_alignment_loss


def sample(record, dove, crop):
    raw = record["lr"]
    x = (
        prepare_dove(raw)
        if dove
        else raw.permute(3, 0, 1, 2)[None].float().mul_(2 / 255).sub_(1)
    )
    stats = global_stats(x)
    target = record["moments"]
    if crop:
        x = crop_nominal(x)
        y, z = [2 * random.randrange((n - 64) // 2 + 1) for n in x.shape[-2:]]
        x = x[..., y : y + 64, z : z + 64]
        target = target[..., y // 2 : y // 2 + 32, z // 2 : z // 2 + 32]
    return x, stats, target


def main():
    args = options(False)
    net = DirectEncoder()
    dove = args.backbone == "dove"
    if args.dry_run:
        raw = torch.randint(256, (21, 8, 8, 3), dtype=torch.uint8)
        x = (
            prepare_dove(raw)
            if dove
            else raw.permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        )
        pred = net(x)
        loss = posterior_alignment_loss(pred, torch.randn_like(pred))
        loss.backward()
        print(tuple(pred.shape), float(loss.detach()))
        return

    def objective(model, records, crop):
        patches = (sample(record, dove, crop) for record in records)
        x, ctx, target = (
            torch.cat(items).to(args.device) for items in zip(*patches, strict=True)
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            pred = model(x, ctx)
        return (crop_loss if crop and not dove else posterior_alignment_loss)(
            pred, target
        )

    schedule = [
        ("crop", args.crop_steps, 8 if dove else 24, 6e-4, 1.2e-5),
        (
            "whole",
            args.full_steps
            if args.full_steps is not None
            else (1200 if dove else 1500),
            1 if dove else 4,
            1.5e-4,
            5e-6,
        ),
    ]
    optimize(net, args, schedule, objective, 0.0001, 2.0, 0.995)


if __name__ == "__main__":
    main()
