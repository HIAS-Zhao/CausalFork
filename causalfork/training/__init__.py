"""Shared training utilities for cached teacher windows."""

import argparse
import copy
import inspect
import math
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def options(head):
    p = argparse.ArgumentParser(
        description="Pretrain ForkHead or refine it with Mixed-GT"
        if head
        else "Train Direct on crops and full windows"
    )
    p.add_argument("--backbone", choices=["seedvr2", "dove"], default="seedvr2")
    p.add_argument(
        "--data", type=Path, help="Directory of teacher windows in safetensors format"
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("fork_head.safetensors" if head else "direct.safetensors"),
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int)
    p.add_argument("--dry-run", action="store_true")
    if head:
        p.add_argument(
            "--init",
            type=Path,
            help="SeedVR2 prior for Mixed-GT refinement (omit to pretrain)",
        )
        p.add_argument("--steps", type=int)
    else:
        p.add_argument("--crop-steps", type=int, default=5000)
        p.add_argument("--full-steps", type=int)
    args = p.parse_args()
    if not args.dry_run:
        if args.data is None or not args.data.is_dir():
            p.error("Provide --data")
        if args.output.exists():
            p.error("Choose a new output file")
    if args.seed is None:
        args.seed = (
            20261216 if args.backbone == "dove" else (27531 if head else 20261208)
        )
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    return args


class Windows:
    """Draw equal numbers of examples per LR height."""

    def __init__(self, path):
        groups = {}
        self.indices = {}
        for i, p in enumerate(sorted(path.glob("*.safetensors"))):
            self.indices[p] = i
            with safe_open(p, framework="pt") as f:
                h = f.get_slice("lr").get_shape()[1]
            groups.setdefault(h, []).append(p)
        self.groups = [groups[h] for h in sorted(groups)]
        self.ring = []
        if not self.groups:
            raise ValueError("No training windows found")

    def refresh(self, seed, epoch):
        """Replace 16 of 32 Direct windows every 250 updates."""
        rng = random.Random(seed + epoch)
        fresh = []
        for i in range(16):
            group = self.groups[i % len(self.groups)]
            available = [p for p in group if p not in self.ring and p not in fresh]
            if available and len(group) % 4 == 0:
                # Four successive records per source in the full training cache.
                while True:
                    path = group[4 * rng.randrange(len(group) // 4) + rng.randrange(4)]
                    if path in available:
                        break
            else:
                path = rng.choice(available or group)
            fresh.append(path)
        self.ring = (self.ring + fresh)[-32:]

    def direct(self, seed, step, batch, whole):
        if step % 250 == 0:
            epoch = step // 250 + (21 if whole else 0)
            if step == 0:
                self.refresh(seed, epoch)
            self.refresh(seed, epoch + 1)
        random.seed((seed + int(whole)) * 10000 + step)
        if not whole:
            for _ in range(batch):
                yield load_file(random.choice(self.ring))
            return
        for i, group in enumerate(self.groups):
            n = len(range(i, batch, len(self.groups)))
            pool = list(dict.fromkeys(p for p in self.ring if p in group)) or group
            for path in (
                random.sample(pool, n) if len(pool) >= n else random.choices(pool, k=n)
            ):
                yield load_file(path)

    def head(self, seed, step, batch):
        serial = step // 16
        slots = range(max(0, serial - 1), serial + 1)
        rng = np.random.default_rng([seed, step + 1, 92])
        for i, group in enumerate(self.groups):
            n = len(range(i, batch, len(self.groups)))
            for key, count in zip(
                slots, rng.multinomial(n, [1 / len(slots)] * len(slots)), strict=True
            ):
                if not count:
                    continue
                blocks = 4 if len(group) % 4 == 0 else 1
                epoch, offset = divmod(key, len(group) // blocks)
                source = np.random.default_rng([seed, i, epoch]).permutation(
                    len(group) // blocks
                )[offset]
                block = np.random.default_rng([seed, key, i, 17]).integers(blocks)
                record = load_file(group[source * blocks + block])
                h, w = record["lr"].shape[1:3]
                coords = [
                    rng.integers(limit, size=count) for limit in (21, h - 63, w - 63)
                ]
                for pos in zip(*coords, strict=True):
                    yield {**record, "position": tuple(map(int, pos))}

    def dove(self, seed, step, batch, phase, offset):
        random.seed(seed * 100000 + offset + step + 1)
        for i in range(batch):
            group = self.groups[(step if phase == "whole" else i) % len(self.groups)]
            if phase == "whole":
                cycle, j = divmod(step // len(self.groups), len(group))
                order = group.copy()
                random.Random(
                    seed * 100000 + len(self.groups) * cycle + step % len(self.groups)
                ).shuffle(order)
                yield load_file(order[j])
            elif phase == "head":
                idx, slot = divmod(random.randrange(2 * len(group)), 2)
                path = group[idx]
                yield {**load_file(path), "region": (self.indices[path], slot)}
            else:
                yield load_file(random.choice(group))


def optimize(net, args, schedule, objective, decay, cap, beta):
    data = Windows(args.data)
    if torch.device(args.device).type == "cuda":
        net.to(
            memory_format=torch.channels_last
            if schedule[0][0] == "head"
            else torch.channels_last_3d
        )
    net.to(args.device)
    avg = copy.deepcopy(net).requires_grad_(False).eval()
    offset = 0
    for name, steps, batch, high, low in schedule:
        if steps < 1:
            raise ValueError("Expected positive step count")
        net.load_state_dict(avg.state_dict())
        kwargs = {}
        if "fused" in inspect.signature(torch.optim.AdamW).parameters:
            kwargs["fused"] = torch.device(args.device).type == "cuda"
        opt = torch.optim.AdamW(net.parameters(), lr=high, weight_decay=decay, **kwargs)
        crop = name == "crop"
        for step in range(steps):
            length = steps if crop and args.backbone == "seedvr2" else max(1, steps - 1)
            rate = low + 0.5 * (high - low) * (1 + math.cos(math.pi * step / length))
            opt.param_groups[0]["lr"] = (
                rate * min(1.0, (step + 1) / 50) if crop else rate
            )
            opt.zero_grad(set_to_none=True)
            total = 0.0
            if args.backbone == "dove":
                samples = data.dove(args.seed, step, batch, name, offset)
            elif name == "head":
                samples = data.head(args.seed, step, batch)
            else:
                samples = data.direct(args.seed, step, batch, not crop)
            if args.backbone == "dove":
                micro = batch
            elif name == "head":
                micro = 8 if args.init else 32
            else:
                micro = 6 if crop else (2 if len(data.groups) == 2 else 1)
            for start in range(0, batch, micro):
                count = min(micro, batch - start)
                loss = objective(net, islice(samples, count), crop) * (count / batch)
                loss.backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), cap, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                for a, p in zip(avg.parameters(), net.parameters(), strict=True):
                    a.lerp_(p, 1 - beta)
            if (step + 1) % 25 == 0 or step + 1 == steps:
                print(name, step + 1, float(total))
        offset += steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.cpu().contiguous() for k, v in avg.state_dict().items()}, args.output
    )
