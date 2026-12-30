from pathlib import Path

import torch
from safetensors.torch import load_file

from .direct import DirectEncoder
from .fork_head import ForkHead


def load_students(folder, backbone, device="cuda"):
    if backbone not in ("seedvr2", "dove"):
        raise ValueError(backbone)
    models = []
    for name, model, fmt in [
        ("direct", DirectEncoder(), torch.channels_last_3d),
        (
            "fork_head",
            ForkHead(),
            torch.channels_last,
        ),
    ]:
        state = load_file(Path(folder) / f"{backbone}_{name}.safetensors")
        model.load_state_dict(state, strict=True)
        models.append(
            model.to(
                device=device,
                memory_format=fmt
                if torch.device(device).type == "cuda"
                else torch.contiguous_format,
            )
            .eval()
            .requires_grad_(False)
        )
    return tuple(models)
