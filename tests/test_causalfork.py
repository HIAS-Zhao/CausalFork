"""Offline consistency checks. No denoiser weights or downloads required."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from causalfork.dove.fused_head import render
from causalfork.evaluation.metrics import Moments, factor, frechet, grid
from causalfork.models import DirectEncoder, ForkHead
from causalfork.models.direct import crop_nominal, prepare_dove
from causalfork.models.fork_head import SeedRenderer, resize
from causalfork.routing.agreement import relative_rms, tile_psnr
from causalfork.routing.lr_screen import lr_screen
from causalfork.routing.policies import Checked, balanced
from causalfork.seedvr2.pipeline import SeedPipeline
from causalfork.training.losses import MixedGTLoss, posterior_alignment_loss
from infer import active_window, windows

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"
torch.set_num_threads(2)


@pytest.mark.parametrize("backbone", ["seedvr2", "dove"])
@pytest.mark.parametrize(
    "name,count,total", [("direct", 96, 14927776), ("fork_head", 71, 3155923)]
)
def test_checkpoint(backbone, name, count, total):
    file = CK / f"{backbone}_{name}.safetensors"
    manifest = {
        n: d
        for d, n in (
            line.split() for line in (CK / "SHA256SUMS").read_text().splitlines()
        )
    }
    assert file.stat().st_size < 60000000
    assert hashlib.sha256(file.read_bytes()).hexdigest() == manifest[file.name]
    with safe_open(file, framework="pt") as f:
        assert f.metadata() is None
    state = load_file(file)
    model = DirectEncoder() if name == "direct" else ForkHead()
    assert len(state) == count and sum(v.numel() for v in model.parameters()) == total
    model.load_state_dict(state, strict=True)
    for key, tensor in model.state_dict().items():
        assert state[key].dtype == torch.float32 and torch.isfinite(tensor).all()
        assert torch.equal(tensor, state[key])


@torch.inference_mode()
def test_causal():
    net = DirectEncoder().eval()
    assert (net.out.bias[16:] == -8).all()
    net.load_state_dict(load_file(CK / "seedvr2_direct.safetensors"))
    x = torch.randn(1, 3, 21, 8, 8)
    orig = net(x)
    assert orig.shape == (1, 32, 6, 4, 4)
    for k in (0, 3, 4, 9, 16, 19):
        alt = x.clone()
        alt[:, :, k + 1 :] = torch.randn_like(alt[:, :, k + 1 :])
        n = k // 4 + 1
        assert (net(alt)[:, :, :n] - orig[:, :, :n]).abs().max().item() == 0.0


def test_padding():
    raw = torch.randint(256, (21, 18, 20, 3), dtype=torch.uint8)
    x = prepare_dove(raw)
    assert x.shape == (1, 3, 25, 32, 32)
    assert torch.equal(x[:, :, 20], x[:, :, 24]) and torch.all(x[..., 20:] == -1)
    assert crop_nominal(torch.zeros(1, 3, 1, 270, 480)).size(-2) == 268
    padded, y, z = active_window(np.zeros((21, 270, 480, 3), np.uint8))
    assert padded.shape == (21, 272, 480, 3)
    assert (y, z) == (slice(4, 1084), slice(0, 1920))
    padded, y, z = active_window(
        np.zeros((21, 270, 480, 3), np.uint8), hd_active_crop=True
    )
    assert padded.shape == (21, 268, 480, 3) and y.stop == 1072 and z.stop == 1920


@torch.inference_mode()
def test_renderer():
    net = ForkHead().eval()
    low = torch.randint(256, (21, 8, 8, 3), dtype=torch.uint8)
    z = torch.randn(1, 16, 7, 4, 4)
    trunk = torch.randn(1, 512, 13, 8, 8)
    base = resize(low.permute(0, 3, 1, 2).float() / 255, 4)
    target = (base * 255).round().byte().permute(0, 2, 3, 1)
    seed = SeedRenderer(net, low, z[:, :, :6], trunk[:, :, :11], torch.zeros(512))
    for output in [render(net, low, z, trunk), seed.render()]:
        assert output.dtype == torch.uint8 and output.shape == (21, 32, 32, 3)
        assert torch.equal(output, target)
    net.out.bias.fill_(0.1)
    changed = seed.render(0, 1)
    assert torch.equal(changed, seed.render(0, 1)) and not torch.equal(
        changed, target[:1]
    )


def test_screen():
    raw = np.zeros((21, 24, 24, 3), np.uint8)
    assert not lr_screen(raw)
    checker = (np.indices((24, 24)).sum(0) % 2)[..., None]
    raw[-1] = checker * 255
    assert lr_screen(raw)
    assert not lr_screen(raw[:, :23])
    raw[:-1] = 80
    raw[-1] = checker * 32
    assert not lr_screen(raw)
    raw[[16, 18]] = 16
    assert lr_screen(raw)
    raw[[16, 18]] = 80
    assert not lr_screen(raw)
    raw[[10, 15]] = raw[-1]
    assert lr_screen(raw)


def test_edges():
    a = torch.zeros(5, 129, 130, 3, dtype=torch.uint8)
    b = a.clone()
    b[:, 128:] = 255
    q = tile_psnr(a, b)
    assert q.shape == (5, 1, 2, 2) and q[:, :, 1].max() == 0
    assert tile_psnr(a, b, edges=False).mean().item() == pytest.approx(
        10 * np.log10(65025 / 1e-6)
    )
    assert tile_psnr(a, b, 64).shape == (5, 1, 3, 3)


@pytest.mark.parametrize("u", [1.0, 1.04])
def test_balanced(u):
    good = [40] * 100
    assert balanced(27 * u - 0.001, good, u) == "restart"
    assert balanced(27 * u, good, u) == "switch_head"
    assert balanced(32 * u, good, u) == "accept"
    assert balanced(40, [18 * u - 0.01] * 2 + good[:98], u) == "restart"
    assert balanced(40, [19] * 5 + good[:95], u) == "restart"
    assert balanced(40, [21] * 5 + good[:95], u) == "switch_head"
    assert balanced(40, [21] * 4 + good[:96], u) == "accept"
    assert balanced(40, [23 * u - 0.01] * 20 + good, u) == "switch_head"
    assert balanced(40, [23 * u] * 20 + good, u) == "accept"


@pytest.mark.parametrize("e,d", [(0.19804664, 33.42), (0.12, 35.6)])
def test_checked(e, d):
    gate = Checked(e, d)
    x = torch.ones(1, 32, 6, 3, 4)
    assert gate.reencode(x * (1 + e + 0.001), x)
    assert not gate.reencode(x * (1 + e - 0.001), x)
    a = np.zeros((21, 32, 32, 3), np.uint8)
    assert gate.probe(a)
    gate.anchor = d - 0.001
    assert not gate.accept and not gate.probe(a)
    gate.anchor = d
    assert gate.accept and gate.probe(a)
    gate.anchor = d + 1
    assert not gate.probe(a) and gate.probe(a, True)
    assert gate.probe(a + 255)
    gate.inherit_shots = False
    assert gate.probe(a + 255)


def test_dove_checked_rms():
    gate = Checked(0.12, 35.6, inherit_shots=False, dove=True)
    x = torch.ones(1, 32, 7, 4, 4, dtype=torch.bfloat16)
    zeros = torch.zeros_like(x)
    assert relative_rms(zeros, zeros, dove=True) == 0.0
    assert not gate.reencode(zeros, zeros)
    assert relative_rms(x, zeros, dove=True) == pytest.approx(1 / np.sqrt(1e-9))
    assert gate.reencode(x, zeros)
    assert not gate.reencode(x * 1.11, x)
    assert gate.reencode(x * 1.13, x)

    # 1 - 1/512 rounds to 1 in BF16. The common sample count cancels in FP32.
    y = x / 512
    y[:, 16:] = 1
    y[:, :, 1:] = 1
    a, b = x[:, :16, :1].float(), y[:, :16, :1].float()
    expected = torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b)
    assert relative_rms(x, y, dove=True) == expected.item() == 511.0


@pytest.mark.parametrize(
    "diff,expected", [(0, "accept"), (8, "switch_head"), (32, "restart")]
)
def test_trunk_reuse(monkeypatch, diff, expected):
    pipe = SeedPipeline.__new__(SeedPipeline)
    pipe.head = None
    pipe.u = 1.0
    raw = np.zeros((21, 32, 32, 3), np.uint8)

    def upper(x, pre, ncdhw):
        return torch.zeros(1, 3, 1 if x.size(2) == 1 else 21, 128, 128)

    pipe.decoder = SimpleNamespace(
        trunk=Mock(return_value=(torch.zeros(1, 1, 11), None)),
        upper=Mock(side_effect=upper),
    )
    student = Mock()
    student.render.side_effect = lambda start, end, **kwargs: torch.full(
        (end - start, 128, 128, 3), 128 + diff if not start else 42, dtype=torch.uint8
    )
    monkeypatch.setattr("causalfork.seedvr2.pipeline.SeedRenderer", lambda *a: student)
    result = pipe.decode(torch.empty(1, 16, 6, 16, 16), raw, "balanced", False)
    assert pipe.decoder.trunk.call_count == 1
    assert pipe.decoder.upper.call_count == (2 if expected == "switch_head" else 1)
    if expected == "restart":
        assert result is None
    else:
        assert result.shape == (21, 128, 128, 3) and result[0].min() == 128
        assert result[1:].max() == (42 if expected == "accept" else 128)


@pytest.mark.parametrize("n", [1, 20, 21, 22, 32, 42, 84, 85])
def test_delivery(n):
    result = list(windows(range(n)))
    assert all(len(x) == 21 for x, _ in result)
    assert np.array_equal(np.concatenate([x[keep] for x, keep in result]), np.arange(n))


def test_losses():
    target = torch.ones(1, 32, 2, 3, 4)
    pred = (target * 2).requires_grad_()
    loss = posterior_alignment_loss(pred, target)
    assert loss.item() == pytest.approx(0.95 * 1.3 + 0.05)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert MixedGTLoss.weights == (1.0, 0.24, 0.35, 0.15)
    obj = MixedGTLoss.__new__(MixedGTLoss)
    torch.nn.Module.__init__(obj)
    obj.ssim = lambda x, y, **kw: 1 - (x - y).abs().mean()
    obj.alex = lambda x, y: (x - y).abs()
    obj.dists = lambda x, y, **kw: (x - y).square()
    x = torch.full((2, 3, 4, 4), 1.1)
    got = obj(x, torch.zeros_like(x), torch.ones_like(x))
    assert got.item() == pytest.approx(
        0.5 * (np.sqrt(1.21 + 1e-6) + np.sqrt(0.01 + 1e-6))
        - 0.001
        + 0.24 * 0.5
        + 0.35
        + 0.15 * 0.5
    )


def test_fid():
    a = Moments(2)
    b = Moments(2)
    x = np.array([[1, 2], [2, 3], [3, 5]])
    a.update(x)
    b.update(x + 1)
    assert frechet(factor(a), factor(b)) == pytest.approx(2.0)
    assert grid(600, 601, 299) == [(1, 1), (1, 300), (300, 1), (300, 300)]


@pytest.mark.parametrize(
    "script",
    [
        "infer.py",
        "evaluate.py",
        "causalfork/training/train_direct.py",
        "causalfork/training/train_fork_head.py",
    ],
)
@pytest.mark.parametrize("flag", ["--help", "--dry-run"])
def test_cli(script, flag):
    out = subprocess.run(
        [sys.executable, "-B", script, flag],
        cwd=ROOT,
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout


def test_dove_continuation(monkeypatch):
    from causalfork.dove import codec

    calls = []

    def block(dec, z, cache, lower, h=None):
        n = z.size(2)
        calls.append((lower, n))
        assert (n == 3) == (not cache)
        width = 2 * n - int(n == 3) if lower else 4 * n - 3 * int(n == 3)
        return torch.ones(len(z), 1, width, 2 if lower else 8, 2 if lower else 8), {
            "step": n
        }

    monkeypatch.setattr(codec, "block", block)
    v = SimpleNamespace(decoder=None)
    records, lower = codec.trunk_start(v, torch.zeros(1, 16, 7, 1, 1))
    front = codec.shared_range(records, 0, 2)
    first, upper = codec.upper_first_group(v, records)
    assert first.size(2) == 9
    codec.trunk_resume(v, records, lower)
    assert codec.complete_shared(records, front).size(2) == 13
    assert codec.upper_resume(v, records, first, upper).size(2) == 25
    assert not upper and not lower
    assert calls == [
        (True, 3),
        (False, 3),
        (True, 2),
        (True, 2),
        (False, 2),
        (False, 2),
    ]


@pytest.mark.parametrize(
    "tiling,h,w,tiles",
    [(True, 30, 45, 1), (True, 24, 46, 2), (True, 31, 46, 4), (False, 31, 46, 1)],
)
def test_dove_tile_boundary(tiling, h, w, tiles):
    from causalfork.dove import codec

    v = SimpleNamespace(
        use_tiling=tiling, tile_latent_min_height=30, tile_latent_min_width=45
    )
    z = torch.ones(1, 16, 7, h, w)
    grid = {}
    for keys, tile in codec.groups(z, 1, 4, v):
        grid.update(zip(keys, tile.split(1)))
    assert len(grid) == tiles
    assert torch.equal(codec.blend(grid, 1, copy=True), z)


@pytest.mark.parametrize("diff", [0, 8])
def test_dove_single_tile_decoding(monkeypatch, diff):
    from causalfork.dove import codec, pipeline

    lr = torch.zeros(21, 48, 80, 3, dtype=torch.uint8)
    z = torch.zeros(1, 16, 7, 24, 40)

    def decoder(q, conv_cache):
        assert q.shape[-2:] == (24, 40)
        frames = 4 * q.size(2) - 3 * (q.size(2) % 2)
        return torch.zeros(1, 3, frames, 192, 320), {}

    def block(dec, q, cache, lower, h=None):
        assert q.shape[-2:] == (24, 40)
        if lower:
            frames = 2 * q.size(2) - q.size(2) % 2
            return torch.zeros(1, 1, frames, 48, 80), {}
        return dec(q, cache)

    def student(head, lr, latent, trunk, start=0, end=21):
        assert trunk.shape[-2:] == (48, 80)
        value = 42 if start else 128 + diff
        return torch.full((end - start, 192, 320, 3), value, dtype=torch.uint8)

    monkeypatch.setattr(codec, "block", block)
    monkeypatch.setattr(pipeline, "render", student)
    pipe = pipeline.DovePipeline.__new__(pipeline.DovePipeline)
    pipe.v = SimpleNamespace(
        use_tiling=True,
        tile_latent_min_height=30,
        tile_latent_min_width=45,
        post_quant_conv=None,
        decoder=decoder,
        encode=lambda x: SimpleNamespace(latent_dist=z),
    )
    pipe.latent = lambda dist, seed: dist
    pipe.head = None
    pipe.u = 1.04
    pipe.checked = Checked(0.12, 35.6, inherit_shots=False, dove=True)
    exact = pipe.exact(lr, 666)
    assert exact.shape == (21, 192, 320, 3)
    fast = student(None, lr, z, codec.shared(codec.trunk(pipe.v, z, 4)))
    assert fast.shape == exact.shape
    for out, prefix in [(pipe.balanced(lr, z), 1), (pipe.check_decoder(lr, z), 5)]:
        assert out.shape == exact.shape
        assert torch.equal(out[:prefix], exact[:prefix])
        assert torch.all(out[prefix:] == (128 if diff else 42))
    assert pipe.checked.accept == (diff == 0)


@pytest.mark.parametrize("diff", [0, 8, 32])
def test_dove_routes(monkeypatch, diff):
    from causalfork.dove import codec, pipeline

    pipe = pipeline.DovePipeline.__new__(pipeline.DovePipeline)
    pipe.v = pipe.head = None
    pipe.u = 1.04
    mock = Mock()
    monkeypatch.setattr(codec, "trunk_start", lambda *a: ([], []))
    monkeypatch.setattr(codec, "shared_range", lambda *a: None)
    monkeypatch.setattr(codec, "complete_shared", lambda *a: None)
    monkeypatch.setattr(codec, "trunk_resume", mock)
    monkeypatch.setattr(
        codec, "upper", lambda v, a, limit=21: torch.zeros(1, 3, limit, 128, 128)
    )
    monkeypatch.setattr(
        pipeline,
        "render",
        lambda h, lr, z, T, a, b: torch.full(
            (b - a, 128, 128, 3), 128 + diff if a == 0 else 42, dtype=torch.uint8
        ),
    )
    out = pipe.balanced(torch.zeros(21, 32, 32, 3), None)
    assert mock.call_count == int(diff != 32)
    if diff == 32:
        assert out is None
    else:
        assert out[0].min() == 128 and out[1:].max() == (42 if diff == 0 else 128)


def test_seed_restart(monkeypatch):
    import contextlib

    monkeypatch.setattr(
        torch, "autocast", lambda *a, **kwargs: contextlib.nullcontext()
    )
    pipe = SeedPipeline.__new__(SeedPipeline)
    pipe.checked = Checked()
    pipe.seed = Mock()
    pipe.encode = Mock(return_value=torch.zeros(1, 32, 6, 4, 4))
    pipe.gaussian = lambda m: SimpleNamespace(sample=lambda: m[:, :16])
    pipe.shift, pipe.scale = 0.0, 1.0
    pipe.diffuse = Mock(side_effect=lambda x: x)
    pipe.decode = Mock(side_effect=[None, torch.ones(1)])
    raw = np.zeros((21, 32, 32, 3), np.uint8)
    assert pipe(raw, 2).item() == 1
    assert [call.args for call in pipe.seed.call_args_list] == [(708,), (708,)]
    assert [call.args[1] for call in pipe.encode.call_args_list] == [
        "balanced",
        "fast_exact",
    ]
    assert pipe.diffuse.call_count == 2


def test_folder_benchmark(tmp_path):
    import cv2

    from evaluate import evaluate, sequence

    low, sr, gt = [tmp_path / name for name in ("lr", "sr", "gt")]
    for folder in (low, sr, gt):
        folder.mkdir()
        size = 32 if folder == low else 128
        for i in (1, 10, 2):
            assert cv2.imwrite(
                str(folder / f"{i}.png"), np.full((size, size, 3), i, np.uint8)
            )
    stats = evaluate(sequence(low, sr, gt))
    assert stats == {
        "frames": 3,
        "psnr": 99.0,
        "ssim": 1.0,
        "warp": 4.5,
        "warp_pairs": 2,
    }


@pytest.fixture
def decoder_ops(monkeypatch):
    """Exercise PyTorch scheduling on CPU even in a core-only installation."""
    import importlib.util

    if importlib.util.find_spec("triton") is None:
        triton = SimpleNamespace(
            jit=lambda fn: fn, language=SimpleNamespace(constexpr=int)
        )
        monkeypatch.setitem(sys.modules, "triton", triton)
        monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    from causalfork.seedvr2 import fast_vae

    return fast_vae


@pytest.mark.parametrize("g", [1, 2, 3, 21])
@torch.inference_mode()
def test_temporal_shuffle(decoder_ops, monkeypatch, g):
    from torch.nn import functional as F

    torch.manual_seed(1234)
    x = torch.randn(1, 4, 11, 3, 5, dtype=torch.float64)
    up = SimpleNamespace(
        spatial_ratio=2,
        temporal_ratio=2,
        upscale_conv=torch.nn.Conv3d(4, 64, 1).double(),
        conv=torch.nn.Conv3d(8, 8, 3, padding=(0, 1, 1)).double(),
    )

    def conv(x, wt, padding, out):
        out.copy_(F.conv3d(x, wt, padding=padding))

    monkeypatch.setattr(decoder_ops, "cudnn_conv", conv)
    # Convert (x,y,z,c) projection channels to PyTorch's (z,c,x,y).
    y = up.upscale_conv(x)[0].reshape(2, 2, 2, 8, 11, 3, 5)
    y = y.permute(4, 2, 3, 0, 1, 5, 6).reshape(22, 32, 3, 5)
    planes = F.pixel_shuffle(y, 2)
    logical = torch.cat([planes[:1], planes[2:]]).transpose(0, 1)[None]
    ref = up.conv(F.pad(logical, (0, 0, 0, 0, 2, 0), mode="replicate"))
    got, bias = decoder_ops.upsample([x], up, g=g)
    torch.testing.assert_close(
        got + bias.view(1, -1, 1, 1, 1), ref, rtol=1e-12, atol=1e-12
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GroupNorm")
@torch.inference_mode()
def test_folded_bias_partial_tile():
    pytest.importorskip("triton")
    from causalfork.seedvr2.fast_vae import CL3, cl_gn_silu
    from causalfork.seedvr2.norm import fast_group_norm_frames

    torch.manual_seed(17)
    x = torch.randn(1, 32, 3, 17, 19, device="cuda").to(memory_format=CL3)
    weight, bias, pre = torch.randn(3, 32, device="cuda")
    # Balanced channel pairs give exactly representable moments even in a
    # partial block. Every padded lane would otherwise contribute 0.5.
    exact = torch.ones_like(x)
    exact[:, ::2].neg_()
    shift = pre.new_full((32,), 0.5)
    ref = torch.nn.functional.group_norm(
        (exact[0].transpose(0, 1) + 0.5).contiguous(), 8, eps=0
    )
    got = cl_gn_silu(
        exact,
        8,
        torch.ones_like(weight),
        torch.zeros_like(bias),
        eps=0,
        silu=False,
        pre=shift,
    )
    assert torch.equal(got[0].transpose(0, 1), ref)

    for dtype in (torch.float32, torch.bfloat16):
        a = x.to(dtype)
        folded = a.float() + pre[None, :, None, None, None]
        ref = torch.nn.functional.group_norm(
            folded[0].transpose(0, 1).contiguous(), 8, weight, bias, 1e-6
        )
        ref = ref.transpose(0, 1)[None]
        got = cl_gn_silu(a, 8, weight, bias, silu=False, pre=pre)
        torch.testing.assert_close(
            got.float(), ref, atol=2e-5, rtol=max(torch.finfo(dtype).eps / 2, 1e-5)
        )
        plain = fast_group_norm_frames(folded, 8, weight, bias)
        torch.testing.assert_close(plain, ref, atol=2e-5, rtol=1e-5)


def test_seed_checked_boundary():
    values = np.zeros(128 * 128 * 3, np.uint8)
    values[:22721] = 8
    values[22721:22761] = 1
    np.random.default_rng(0).shuffle(values)
    pred = torch.from_numpy(values.reshape(128, 128, 3)).repeat(5, 1, 1, 1)
    gate = Checked()
    assert gate.compare(pred, torch.zeros_like(pred))
    assert gate.anchor == pytest.approx(33.4200210571, abs=1e-7)
    assert gate.tau_e == 0.19804663956165314


def test_active_evaluation(monkeypatch):
    import evaluate as ev

    lr = np.zeros((270, 480, 3), np.uint8)
    gt = np.zeros((1080, 1920, 3), np.uint8)
    monkeypatch.setattr(ev, "ssim", lambda a, b: 1.0)
    assert ev.evaluate([(lr, gt, None)], dataset="YouHQ40")["frames"] == 1
    assert ev.evaluate([(lr, gt[4:-4], gt)], dataset="HD-1080p")["psnr"] == 99
    with pytest.raises(ValueError):
        ev.evaluate([(lr, gt[4:-4], None)], dataset="YouHQ40")


def test_agreement_and_temporal_averages():
    from causalfork.evaluation.metrics import distances, warp
    from causalfork.routing.agreement import window_agreement
    from evaluate import aggregate, evaluate

    hr = np.zeros((128, 132, 3), np.uint8)
    lr = np.zeros((32, 33, 3), np.uint8)
    out = hr.copy()
    out[:, 128:] = 255
    q = window_agreement([out] * 21, [hr] * 21)
    assert q["segment"] == pytest.approx(5 * np.log10(65025 / 1e-6))
    assert q["pooled"] == pytest.approx(10 * np.log10(33))
    result = evaluate(
        [(lr, hr, None)] * 21 + [(lr, hr + 255, None)] * 6, ref_source=[hr] * 27
    )
    assert result["segment_misses"] == result["pooled_misses"] == {"26": 1, "30": 1}
    assert result["windows"][-1]["prefix"] is None
    assert result["windows"][-1]["frames"] == 6
    for n in (0, 2):
        with pytest.raises(ValueError):
            evaluate([(lr, hr, None)], ref_source=[hr] * n)
    agg = aggregate(
        [
            {
                "frames": 2,
                "warp": 2,
                "s_delta_lp": 0.2,
                "warp_pairs": 1,
                "s_delta_lp_pairs": 1,
            },
            {
                "frames": 4,
                "warp": 6,
                "s_delta_lp": 0.6,
                "warp_pairs": 3,
                "s_delta_lp_pairs": 3,
            },
        ]
    )
    assert agg["warp"] == agg["warp_pair_mean"] == 5
    assert agg["warp_video_mean"] == 4
    assert agg["s_delta_lp"] == pytest.approx(0.5)
    assert warp(hr, hr, None, np.zeros(hr.shape[:2], np.uint8)) is None
    a, b = Moments(2), Moments(2)
    a.update([[1, 2]])
    b.update([[2, 3]])
    assert distances({"fid": (a, b)})["fid"] is None
    a.merge(b)
    assert a.count == 2
    np.testing.assert_allclose(a.gaussian()[1], np.full((2, 2), 0.5))


def test_valid_pair_weights(monkeypatch):
    import evaluate as ev

    lr = np.zeros((16, 16, 3), np.uint8)
    sr = np.zeros((64, 64, 3), np.uint8)
    monkeypatch.setattr(ev, "warp", Mock(side_effect=[2, None, 8, np.inf, None]))
    net = Mock()
    delta = iter([2, np.nan, 8, None, 2])
    net.scores.side_effect = lambda sr, gt, prev, i: (
        {"s_delta_lp": next(delta)} if i else {}
    )
    a, b, empty, single = [ev.evaluate([(lr, sr, None)] * n, net) for n in (3, 2, 2, 1)]
    assert a["warp_pairs"] == a["s_delta_lp_pairs"] == 1
    summary = ev.aggregate([a, b, empty, single])
    assert summary["warp"] == summary["warp_pair_mean"] == summary["s_delta_lp"] == 5
    assert summary["warp_pairs"] == summary["s_delta_lp_pairs"] == 2
    delta_only = ev.evaluate([(lr, sr, None)] * 2, net)
    mixed = ev.aggregate([a, b, delta_only])
    assert mixed["warp"] == 5 and mixed["s_delta_lp"] == 4
    missing = ev.aggregate([empty, single])
    assert missing["warp_pairs"] == missing["s_delta_lp_pairs"] == 0
    for name in ("warp", "warp_pair_mean", "warp_video_mean", "s_delta_lp"):
        assert missing[name] is None


@pytest.mark.parametrize("tiling,width", [(True, 80), (False, 96)])
def test_single_block_encoder(tiling, width):
    pytest.importorskip("diffusers")
    from causalfork.dove import codec

    calls = []

    def encoder(x, conv_cache):
        calls.append((x.size(2), conv_cache))
        return x[:, :2, ::4, ::8, ::8].repeat(1, 16, 1, 1, 1), len(calls)

    v = SimpleNamespace(
        use_tiling=tiling,
        quant_conv=None,
        num_sample_frames_batch_size=8,
        tile_sample_min_height=240,
        tile_sample_min_width=360,
        encoder=encoder,
    )
    lr = torch.zeros(21, 48, width, 3, dtype=torch.uint8)
    prefix, states = codec.encoder_first_group(v, lr)
    dist = codec.encoder_resume(v, lr, prefix, states)
    assert calls == [(9, None), (8, 1), (8, 2)] and not states
    assert dist.mean.shape == (1, 16, 7, 24, width // 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@torch.inference_mode()
def test_grid_and_token_kernels(monkeypatch):
    pytest.importorskip("triton")
    from causalfork.seedvr2 import fast_vae as ops

    monkeypatch.setattr(ops, "_bpp", lambda c: 1)
    x = torch.ones(1, 8, 1, 1, 65537, device="cuda").to(memory_format=ops.CL3)
    x[:, ::2].neg_()
    got = ops.cl_gn_silu(x, 2, x.new_ones(8), x.new_zeros(8), eps=0, silu=False)
    assert torch.equal(got, x)
    t = torch.randn(13, 6, 32, device="cuda")[:, ::2]
    f = torch.randn(13, 16, device="cuda")
    f = f[:, ::2].repeat_interleave(2, dim=1)
    a, b = t[:, :, :16:2], t[:, :, 1:16:2]
    partner = torch.stack([-b, a], dim=-1).flatten(-2)
    ref = t.clone()
    ref[:, :, :16] = t[:, :, :16] * f[:, None].cos() + partner * f[:, None].sin()
    torch.testing.assert_close(ops.rope_fused(f, t), ref)
    torch.testing.assert_close(ops.rotate(t, (f.cos(), f.sin())), ref)
    rms = ops.fast_rms_norm(t).reshape_as(t)
    torch.testing.assert_close(
        rms, t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tail")
@torch.inference_mode()
def test_streamed_tail(monkeypatch):
    pytest.importorskip("triton")
    from causalfork.seedvr2 import fast_vae as ops
    from causalfork.seedvr2 import stream

    torch.manual_seed(47)

    def conv(n):
        return torch.nn.Conv3d(
            8, n, 3, padding=(0, 1, 1), device="cuda", dtype=torch.bfloat16
        )

    def norm():
        return torch.nn.GroupNorm(2, 8, device="cuda")

    x = torch.randn(1, 8, 11, 4, 4, device="cuda", dtype=torch.bfloat16).to(
        memory_format=ops.CL3
    )
    up = SimpleNamespace(
        spatial_ratio=2,
        temporal_ratio=1,
        conv=conv(8),
        upscale_conv=torch.nn.Conv3d(8, 32, 1, device=x.device, dtype=x.dtype),
    )
    r = SimpleNamespace(
        conv1=conv(8),
        conv2=conv(8),
        norm1=norm(),
        norm2=norm(),
        conv_shortcut=None,
        output_scale_factor=1.0,
    )
    u = SimpleNamespace(
        b3=SimpleNamespace(resnets=[r]), conv_out=conv(3), norm_out=norm()
    )
    monkeypatch.setattr(ops, "LIMIT", 5 * 8 * 8 * 8)
    plan = stream.Tail(u, up, x, full_cap=0)
    assert plan.enabled
    got = plan.execute(x, True)
    raw, pre = ops.upsample([x], up)
    monkeypatch.setattr(stream, "RESERVE", 0)
    cached, _ = stream.spatial(x, up, 3)
    assert torch.equal(cached, raw)
    y, _ = ops.resnet([raw], r, pre)
    ref = ops.conv(ops.gn_silu(y, u.norm_out), u.conv_out)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


def test_video_validation(tmp_path, monkeypatch):
    import cv2

    from infer import frames

    path = tmp_path / "input.mp4"
    path.touch()
    frame = np.zeros((8, 8, 3), np.uint8)
    for data in ([frame], [frame, frame[:4]]):
        stream = Mock()
        stream.get.return_value = 2
        stream.read.side_effect = [(True, x) for x in data] + [(False, None)]
        monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=stream))
        with pytest.raises(ValueError):
            list(frames(path))
        stream.release.assert_called_once()


@pytest.mark.parametrize(
    "init,expected",
    [(False, (10000, 64, 3e-4, 1e-5, 0.998)), (True, (4000, 48, 1e-4, 5e-6, 0.997))],
)
def test_head_schedule(tmp_path, monkeypatch, init, expected):
    from causalfork.training import train_fork_head as trainer

    args = [
        "train",
        "--backbone",
        "seedvr2",
        "--data",
        str(tmp_path),
        "--output",
        str(tmp_path / "out.safetensors"),
    ]
    if init:
        args.extend(["--init", str(CK / "seedvr2_fork_head.safetensors")])
    monkeypatch.setattr(sys, "argv", args)
    run = Mock()
    loss = Mock()
    monkeypatch.setattr(trainer, "MixedGTLoss", loss)
    monkeypatch.setattr(trainer, "optimize", run)
    trainer.main()
    assert loss.call_count == int(init)
    args = run.call_args.args
    assert (*args[2][0][1:], args[-1]) == expected


def test_training_windows(tmp_path):
    from safetensors.torch import save_file

    from causalfork.training import Windows

    for i in range(64):
        save_file(
            {"lr": torch.zeros(1, 80 + i % 2, 80, 3), "idx": torch.tensor(i)},
            tmp_path / f"{i:02}.safetensors",
        )
    w = Windows(tmp_path)
    a = list(w.direct(23, 0, 24, False))
    assert len(a) == 24 and len(set(w.ring)) == 32
    b = list(w.direct(23, 0, 4, True))
    assert len({x["idx"].item() for x in b}) == 4
    assert [x["lr"].shape[1] for x in b] == [80, 80, 81, 81]
    for draw in [
        lambda: list(w.head(23, 17, 8)),
        lambda: list(w.dove(23, 17, 8, "head", 0)),
    ]:
        items = draw()
        assert len(items) == 8
        assert [x["idx"].item() for x in items] == [x["idx"].item() for x in draw()]


def test_output_and_seed(tmp_path, monkeypatch):
    import json

    import cv2

    import evaluate
    from causalfork.evaluation.metrics import Metrics

    paths = []
    for k, size in [("lr", 32), ("sr", 128), ("reference", 128)]:
        folder = tmp_path / k / "YouHQ40" / "000"
        folder.mkdir(parents=True)
        assert cv2.imwrite(str(folder / "0.png"), np.zeros((size, size, 3), np.uint8))
        paths.extend(["--" + k, str(tmp_path / k)])
    file = tmp_path / "scores.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", *paths, "--basic", "--dataset", "YouHQ40", "--output", str(file)],
    )
    evaluate.main()
    stats = json.loads(file.read_text())["overall"]
    assert stats["pooled_misses"] == {"26": 0, "30": 0} and stats["warp"] is None
    net = Metrics.__new__(Metrics)
    net.device = "cpu"
    net.clip_index = 7
    net.nr = {"musiq": lambda _: torch.tensor(torch.initial_seed())}
    assert (
        net.scores(np.zeros((32, 32, 3), np.uint8), None, None, 4)["musiq"]
        == 202700 + 21 * 7 + 4
    )
    assert net.features(torch.zeros(1, 298, 300, 3), "patch_fid_299").shape == (0, 2048)
