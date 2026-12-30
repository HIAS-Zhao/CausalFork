"""DOVE inference with causal tile caches."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from ..models import load_students
from ..models.direct import prepare_dove
from ..routing.lr_screen import lr_screen
from ..routing.policies import Checked, first_frame
from . import codec as c
from .fused_head import render


class DovePipeline:
    def __init__(self, weights, checkpoints, u=1.04):
        from diffusers import (
            AutoencoderKLCogVideoX,
            CogVideoXDPMScheduler,
            CogVideoXPipeline,
            CogVideoXTransformer3DModel,
        )

        root = Path(weights)
        prompts = list((root / "prompt_embeddings").glob("*.safetensors"))
        if len(prompts) != 1:
            raise ValueError("Expected one DOVE empty-prompt file")
        self.embedding = load_file(prompts[0])["prompt_embedding"]
        options = {
            "torch_dtype": torch.bfloat16,
            "use_safetensors": True,
            "local_files_only": True,
        }
        self.v = v = AutoencoderKLCogVideoX.from_pretrained(
            root / "vae", **options
        ).eval()
        v.enable_tiling()
        v.enable_slicing()
        c.check_codec(v)
        dit = CogVideoXTransformer3DModel.from_pretrained(
            root / "transformer", **options
        ).eval()
        scheduler = CogVideoXDPMScheduler.from_pretrained(
            root / "scheduler", timestep_spacing="trailing", local_files_only=True
        )
        self.pipe = CogVideoXPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=v,
            transformer=dit,
            scheduler=scheduler,
        ).to("cuda")
        self.direct, self.head = load_students(checkpoints, "dove")
        self.u = u
        self.checked = Checked(0.12, 35.6, inherit_shots=False, dove=True)

    def latent(self, dist, seed):
        return c.dit(self, c.noise(self, dist, seed))

    def exact(self, lr, seed):
        z = self.latent(self.v.encode(c.preprocess(lr)).latent_dist, seed)
        return c.rgb(c.decode(self.v, z, 4), lr)

    def balanced(self, lr, z):
        records, states = c.trunk_start(self.v, z)
        prefix = c.shared_range(records, 0, 2)
        local = c.rgb(c.upper(self.v, records, 1), lr)
        action = first_frame(render(self.head, lr, z, prefix, 0, 1), local, self.u)
        if action == "restart":
            return None
        c.trunk_resume(self.v, records, states)
        if action == "switch_head":
            return c.rgb(c.upper(self.v, records), lr)
        trunk = c.complete_shared(records, prefix)
        del records, prefix
        return torch.cat((local, render(self.head, lr, z, trunk, 1, 21)))

    def check_decoder(self, lr, z):
        records, lower = c.trunk_start(self.v, z)
        front = c.shared_range(records, 0, 4)
        first, states = c.upper_first_group(self.v, records)
        local = c.rgb(first, lr)[:5]
        accept = self.checked.compare(render(self.head, lr, z, front, 0, 5), local)
        if accept:
            del states, first
        c.trunk_resume(self.v, records, lower)
        if not accept:
            return c.rgb(c.upper_resume(self.v, records, first, states), lr)
        trunk = c.complete_shared(records, front)
        del records, front
        return torch.cat((local, render(self.head, lr, z, trunk, 5, 21)))

    @torch.inference_mode()
    def __call__(self, raw, block=0, policy="balanced", overlap=False):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        seed = 666 + 21 * block
        bypass = policy == "exact" or (policy == "balanced" and lr_screen(raw))
        lr = torch.as_tensor(raw, device="cuda")
        if bypass:
            return self.exact(lr, seed)
        with torch.autocast("cuda", torch.bfloat16):
            dist = DiagonalGaussianDistribution(
                self.direct(prepare_dove(lr)).bfloat16().contiguous()
            )
        if policy == "checked":
            prefix, states = c.encoder_first_group(self.v, lr)
            if self.checked.reencode(dist.mean, prefix):
                dist = c.encoder_resume(self.v, lr, prefix, states)
            del prefix, states
        z = self.latent(dist, seed)
        if policy == "fast":
            return render(self.head, lr, z, c.shared(c.trunk(self.v, z, 4)))
        if policy == "checked":
            return self.check_decoder(lr, z)
        if policy != "balanced":
            raise ValueError(policy)
        out = self.balanced(lr, z)
        return self.exact(lr, seed) if out is None else out
