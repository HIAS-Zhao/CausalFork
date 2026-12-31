"""Evaluate delivered RGB frames per video, pooling FID within each dataset."""

import argparse
import contextlib
import json
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch

from causalfork.evaluation.metrics import (
    PAIR_METRICS,
    Metrics,
    Moments,
    distances,
    finite_mean,
    flow,
    psnr,
    ssim,
    warp,
)
from causalfork.routing.agreement import window_agreement
from infer import frames

DATASETS = ("UDM10", "HD-1080p", "REDS30", "YouHQ40")


def evaluate(source, net=None, dataset=None, ref_source=None):
    references = iter(ref_source) if ref_source is not None else None
    sr_win, ref_win, windows = [], [], []

    def finish_window(is_tail):
        score = window_agreement(sr_win, ref_win, is_tail)
        windows.append(dict(is_tail=is_tail, frames=len(sr_win), **score))
        sr_win.clear()
        ref_win.clear()

    scores = defaultdict(list, warp=[])
    if net is not None:
        scores["s_delta_lp"] = []
    prior = None
    sr_batch, gt_batch = [], []
    count = 0
    for i, (lr, sr, gt) in enumerate(source):
        if lr is None or sr is None:
            raise ValueError("Different frame counts")
        if dataset == "HD-1080p" and sr.shape[:2] == (1072, 1920):
            if lr.shape[:2] == (270, 480):
                lr = lr[1:-1]
            if gt is not None and gt.shape[:2] == (1080, 1920):
                gt = gt[4:-4]
        if references is not None:
            ref = next(references, None)
            if ref is None:
                raise ValueError("Reference has fewer frames")
            sr_win.append(sr)
            ref_win.append(ref)
            if len(sr_win) == 21:
                finish_window(False)
        h, w = lr.shape[:2]
        if sr.shape != (4 * h, 4 * w, 3) or (gt is not None and gt.shape != sr.shape):
            raise ValueError("Expected aligned active 4x RGB frames")
        if prior is not None:
            scores["warp"].append(warp(prior[1], sr, *flow(prior[0], lr)))
        if gt is not None:
            scores["psnr"].append(psnr(sr, gt))
            scores["ssim"].append(ssim(sr, gt))
        if net is not None:
            for k, v in net.scores(
                sr, gt, None if prior is None else prior[1], i
            ).items():
                scores[k].append(v)
            if gt is not None:
                sr_batch.append(sr)
                gt_batch.append(gt)
                if len(sr_batch) == 8:
                    net.update_fid(sr_batch, gt_batch)
                    sr_batch, gt_batch = [], []
        prior = lr, sr
        count += 1
    if not count:
        raise ValueError("Empty sequence")
    if sr_batch:
        net.update_fid(sr_batch, gt_batch)
    result = {"frames": count}
    for key, values in scores.items():
        result[key], valid = finite_mean(values)
        if key in PAIR_METRICS:
            result[key + "_pairs"] = valid
    if references is not None:
        if next(references, None) is not None:
            raise ValueError("Reference has extra frames")
        if sr_win:
            finish_window(True)
        result.update(windows=windows, **miss_counts(windows))
    return result


def sequence(lr, sr, gt):
    if gt is None:
        for x, y in zip_longest(frames(lr), frames(sr)):
            yield x, y, None
    else:
        for row in zip_longest(frames(lr), frames(sr), frames(gt)):
            if any(v is None for v in row):
                raise ValueError("Different frame counts")
            yield row


def miss_counts(windows):
    counts = {}
    for key in ("segment", "pooled"):
        counts[key + "_misses"] = {
            str(db): sum(w[key] < db for w in windows) for db in (26, 30)
        }
    return counts


def aggregate(rows):
    result = {}
    for key in set().union(*rows) - {
        "frames",
        "windows",
        "segment_misses",
        "pooled_misses",
        *(name + "_pairs" for name in PAIR_METRICS),
    }:
        values = [
            (r[key], r[key + "_pairs"] if key in PAIR_METRICS else 1)
            for r in rows
            if r.get(key) is not None and np.isfinite(r[key])
        ]
        count = sum(weight for _, weight in values)
        if key in PAIR_METRICS:
            result[key + "_pairs"] = count
        result[key] = (
            float(np.average([a for a, b in values], weights=[b for a, b in values]))
            if count
            else None
        )
        if key == "warp":
            result["warp_pair_mean"] = result[key]
            result["warp_video_mean"] = (
                float(np.mean([v for v, _ in values])) if values else None
            )
    if any("windows" in row for row in rows):
        windows = [w for r in rows for w in r["windows"]]
        result.update(miss_counts(windows), window_count=len(windows))
        for name, tail in (("full", False), ("tail", True)):
            subset = [w for w in windows if w["is_tail"] == tail]
            result[name] = dict(window_count=len(subset), **miss_counts(subset))
    return result


def report(results, output):
    payload = json.dumps(results, allow_nan=False, indent=2, sort_keys=True)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("lr", "sr", "gt"):
        p.add_argument(
            "--" + name, type=Path, help="Root containing dataset/video/frame.png"
        )
    p.add_argument(
        "--reference",
        type=Path,
        help="Exact SR root with matching dataset/video subfolders",
    )
    p.add_argument("--output", type=Path, help="Write JSON to this file")
    p.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    p.add_argument(
        "--basic", action="store_true", help="Only compute PSNR, SSIM and warp"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        lr = np.zeros((16, 16, 3), np.uint8)
        hr = np.zeros((64, 64, 3), np.uint8)
        report(
            evaluate(
                [(lr, hr, hr)] * 3, ref_source=[hr] * 3 if args.reference else None
            ),
            args.output,
        )
        return
    if not args.lr or not args.sr:
        p.error("Provide --lr and --sr")
    with contextlib.redirect_stdout(sys.stderr):
        results = benchmark(args, p)
    report(results, args.output)


def benchmark(args, p):
    results, pooled, all_rows = {}, {}, []

    for ds in args.dataset:
        paired = ds != "YouHQ40"
        if paired and not args.gt:
            p.error("Paired datasets require --gt")
        clips = sorted(p.name for p in (args.lr / ds).iterdir() if p.is_dir())
        if not clips:
            raise ValueError(f"No sequences in {ds}")
        net = None if args.basic else Metrics(args.device, paired)
        videos = {}
        for ci, name in enumerate(clips):
            if net:
                net.clip_index = ci
            videos[name] = evaluate(
                sequence(
                    args.lr / ds / name,
                    args.sr / ds / name,
                    args.gt / ds / name if paired else None,
                ),
                net,
                ds,
                frames(args.reference / ds / name) if args.reference else None,
            )
        summary = aggregate(list(videos.values()))
        if net:
            summary.update(net.distances())
            for key, pair in net.pools.items():
                if key not in pooled:
                    pooled[key] = (Moments(), Moments())
                for target, source in zip(pooled[key], pair, strict=True):
                    target.merge(source)
        all_rows.extend(videos.values())
        results[ds] = {"videos": videos, "summary": summary}
        del net
    results["overall"] = aggregate(all_rows)
    results.update({"pooled_paired_" + k: v for k, v in distances(pooled).items()})
    return results


if __name__ == "__main__":
    main()
