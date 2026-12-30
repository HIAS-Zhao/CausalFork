"""One-step SeedVR2 with shared-trunk verification."""

import datetime
from pathlib import Path

import torch

from ..models import load_students
from ..models.fork_head import SeedRenderer
from ..routing.lr_screen import lr_screen
from ..routing.policies import Checked, first_frame


def prepare(raw):
    from data.image.transforms.divisible_crop import DivisibleCrop
    from data.image.transforms.na_resize import NaResize
    from torchvision.transforms import InterpolationMode, Normalize
    from torchvision.transforms import functional as TVF

    x = raw.cuda()
    x = x.permute(0, 3, 1, 2).float() / 255
    h, w = x.shape[-2:]
    if h % 4 == 0 and w % 4 == 0:
        x = TVF.resize(x, size=(4 * h, 4 * w), interpolation=InterpolationMode.BICUBIC)
        x = Normalize(0.5, 0.5)(x.clamp(0, 1))
    else:
        x = NaResize(
            resolution=int((16 * h * w) ** 0.5), mode="area", downsample_only=False
        )(x)
        x = Normalize(0.5, 0.5)(DivisibleCrop((16, 16))(x.clamp(0, 1)))
    return x.permute(1, 0, 2, 3).cuda()[None].bfloat16()


def to_u8(out):
    return (
        ((out[0].float().clamp(-1, 1) * 0.5 + 0.5) * 255)
        .round()
        .byte()
        .permute(1, 2, 3, 0)
    )


class SeedPipeline:
    def __init__(self, weights, checkpoints, size="7b", inherit_shots=True, u=1.0):
        from common.config import load_config
        from common.distributed import init_torch
        from common.seed import set_seed
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from models.dit_v2 import na
        from models.video_vae_v3.modules import global_config
        from projects.video_diffusion_sr.infer import VideoDiffusionInfer

        from . import fast_vae as ops
        from .norm import patch_group_norm, patch_norm_wrappers

        if size not in ("7b", "3b"):
            raise ValueError(size)
        init_torch(cudnn_benchmark=False, timeout=datetime.timedelta(hours=1))
        torch.backends.cuda.matmul.allow_tf32 = False
        self.na, self.seed = na, set_seed
        weights = Path(weights)
        cfg = load_config(f"configs_{size}/main.yaml")
        cfg.vae.checkpoint = str(weights / "ema_vae.pth")
        cfg.diffusion.cfg.scale, cfg.diffusion.cfg.rescale = 1.0, 0.0
        cfg.diffusion.timesteps.sampling.steps = 1
        self.runner = r = VideoDiffusionInfer(cfg)
        r.configure_dit_model(
            device="cuda", checkpoint=str(weights / f"seedvr2_ema_{size}.pth")
        )
        r.dit.to(torch.bfloat16).eval()
        if size == "7b":
            ops.patch_rms_norm(r.dit)
            ops.patch_adaln(r.dit)
            ops.patch_rope(r.dit)
        else:
            ops.patch_rms(r.dit)
            ops.patch_3b(r.dit)
        r.configure_vae_model()
        if hasattr(r.vae, "set_memory_limit"):
            r.vae.set_memory_limit(**cfg.vae.memory_limit)
        r.configure_diffusion()
        global_config.set_norm_limit(None)
        patch_group_norm()
        patch_norm_wrappers()
        self.encoder = ops.FastEncoder(r.vae.encoder)
        self.decoder = ops.FastDecoder(r.vae.decoder)
        self.gaussian = DiagonalGaussianDistribution
        self.dtype = getattr(torch, cfg.vae.dtype)
        self.scale, self.shift = (
            cfg.vae.scaling_factor,
            cfg.vae.get("shifting_factor", 0.0),
        )
        self.text, self.text_shape = na.flatten(
            [torch.load("pos_emb.pt", map_location="cuda", weights_only=True)]
        )
        self.direct, self.head = load_students(checkpoints, "seedvr2")
        self.checked = Checked(inherit_shots=inherit_shots)
        self.u = u

    def diffuse(self, cond):
        noise = torch.randn_like(cond)
        condition = self.runner.get_condition(noise, task="sr", latent_blur=cond)
        flat, shape = self.na.flatten([noise])
        condition = self.na.flatten([condition])[0]

        def velocity(args):
            return self.runner.dit(
                vid=torch.cat([args.x_t, condition], dim=-1),
                txt=self.text,
                vid_shape=shape,
                txt_shape=self.text_shape,
                timestep=args.t.repeat(1),
            ).vid_sample

        with torch.autocast("cuda", torch.bfloat16):
            pred = self.runner.sampler.sample(x=flat, f=velocity)
        return (
            (self.na.unflatten(pred, shape)[0] / self.scale)
            .permute(3, 0, 1, 2)[None]
            .to(self.dtype)
        )

    def encode(self, raw, policy):
        from .fast_vae import stem, tail

        host = torch.from_numpy(raw)
        if policy != "fast_exact":
            low = host.cuda().permute(3, 0, 1, 2)[None].float().mul_(2 / 255).sub_(1)
            moments = self.direct(low)
            if policy != "checked":
                return moments.contiguous()
            enc = self.runner.vae.encoder
            ref = tail(enc, stem(enc, prepare(host[:1])))
            if not self.checked.reencode(moments, ref):
                return moments.contiguous()
        return self.encoder(prepare(host))

    def decode(self, z, raw, policy, overlap):
        if policy == "fast_exact":
            return to_u8(self.decoder(z))
        probe = policy == "balanced" or (
            policy == "checked" and self.checked.probe(raw, overlap)
        )
        if policy == "checked" and not probe and not self.checked.accept:
            return to_u8(self.decoder(z))
        h, w = z.size(-2) * 2, z.size(-1) * 2
        y, x = (raw.shape[1] - h) // 2, (raw.shape[2] - w) // 2
        low = raw[:, y : y + h, x : x + w].copy()
        trunk, bias = self.decoder.trunk(z)
        student = SeedRenderer(self.head, low, z, trunk, bias)
        if not probe:
            return student.render()
        n = 1 if policy == "balanced" else 5
        local = to_u8(
            self.decoder.upper(trunk[:, :, : n // 2 + 1], pre=bias, ncdhw=True)
        )
        pred = student.render(0, n, group=n)
        if n == 1:
            action = first_frame(pred, local, self.u)
            if action == "restart":
                return None
            accept = action == "accept"
        else:
            accept = self.checked.compare(pred, local)
        if accept:
            return torch.cat((local, student.render(n, 21)))
        del student, pred, local
        return to_u8(self.decoder.upper(trunk, pre=bias, ncdhw=True))

    @torch.inference_mode()
    def __call__(self, raw, block=0, policy="balanced", overlap=False):
        if policy not in ("fast_exact", "fast", "balanced", "checked"):
            raise ValueError(policy)
        if block == 0:
            self.checked.previous = self.checked.anchor = None
        if policy == "balanced" and lr_screen(raw):
            policy = "fast_exact"
        while True:
            self.seed(666 + 21 * block)
            with torch.autocast("cuda", torch.bfloat16):
                moments = self.encode(raw, policy)
                lat = self.gaussian(moments).sample()
                cond = ((lat.movedim(1, -1) - self.shift) * self.scale)[0]
            z = self.diffuse(cond)
            with torch.autocast("cuda", torch.bfloat16):
                out = self.decode(z, raw, policy, overlap)
            if out is not None:
                return out
            del z, moments, lat, cond
            policy = "fast_exact"
