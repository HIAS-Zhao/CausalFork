"""CausalFork for the released tiled DOVE graph. Arrays in RGB order, THWC.
Temporal groups and tile mixing are part of the reference operator.
"""

from collections import defaultdict

import torch
from torch.nn import functional as F


def pixels(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite model output")
    return x.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).contiguous()


def preprocess(lr, n=25):
    x = lr[:n].permute(0, 3, 1, 2).float().div_(255)
    _, _, h, w = x.shape
    if len(x) < n:
        x = torch.cat([x, x[-1:].expand(n - len(x), -1, -1, -1)])
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
    x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False) * 2 - 1
    return x.transpose(0, 1)[None].contiguous().bfloat16()


def rgb(x, lr):
    return pixels(
        (x * 0.5 + 0.5)[0].transpose(0, 1)[:21, :, : 4 * lr.shape[1], : 4 * lr.shape[2]]
    )


def parts(x, first, step):
    if x.shape[2] <= first:
        yield x
    else:
        yield x[:, :, :first]
        yield from x[:, :, first:].split(step, 2)


def groups(x, scale, batch, v=None):
    # CogVideoX tests the full tile size, not the smaller overlap stride.
    hh, ww = x.shape[-2:]
    if not getattr(v, "use_tiling", True) or (
        hh <= getattr(v, "tile_latent_min_height", 30) * scale
        and ww <= getattr(v, "tile_latent_min_width", 45) * scale
    ):
        yield ((0, 0),), x
        return
    # Group only like-shaped tiles. The original tile lattice is unaltered.
    d = defaultdict(list)
    for i, y in enumerate(range(0, hh, 25 * scale)):
        for j, u in enumerate(range(0, ww, 36 * scale)):
            a = x[..., y : y + 30 * scale, u : u + 45 * scale]
            d[a.shape].append(((i, j), a))
    for g in d.values():
        for p in range(0, len(g), batch):
            keys, arr = zip(*g[p : p + batch])
            yield keys, torch.cat(arr, 0) if len(arr) > 1 else arr[0]


def blend(grid, s, copy=False):
    if len(grid) == 1:
        tile = grid[0, 0]
        return tile.clone() if copy else tile
    # Match sequential top-before-left mixing and BF16 scalar multiplication.
    W = {}

    def mix(a, b, dim, n):
        n = min(a.size(dim), b.size(dim), n)
        if n not in W:
            t = torch.arange(n, device=b.device, dtype=torch.float32) / n
            W[n] = (1 - t, t)
        f, g = W[n]
        if dim == -2:
            f, g = f[:, None], g[:, None]
        x = a.narrow(dim, a.size(dim) - n, n)
        y = b.narrow(dim, 0, n)
        y.copy_((x.float() * f).to(b.dtype) + (y.float() * g).to(b.dtype))

    rows = []
    nr, nc = [max(z) + 1 for z in zip(*grid.keys())]
    tiles = {}
    for i in range(nr):
        row = []
        for j in range(nc):
            v = grid[i, j]
            if copy:
                v = v.clone()
            if i:
                mix(tiles[i - 1, j], v, -2, 5 * s)
            if j:
                mix(tiles[i, j - 1], v, -1, 9 * s)
            tiles[i, j] = v
            row.append(v[..., : 25 * s, : 36 * s])
        rows.append(torch.cat(row, -1))
    return torch.cat(rows, -2)


def noise(model, dist, seed):
    return (
        dist.sample(generator=torch.Generator(device="cuda").manual_seed(seed))
        * model.pipe.vae.config.scaling_factor
    )


def dit(model, latent):
    from diffusers.models.embeddings import get_3d_rotary_pos_embed

    p = model.pipe
    if not (p.transformer.config.patch_size_t == 2 and latent.shape[2] == 7):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    a = torch.cat((latent[:, :, :1], latent), 2).permute(0, 2, 1, 3, 4)
    t = torch.full((1,), 399, dtype=torch.long, device=a.device)
    cfg = p.transformer.config
    grid = tuple(n // cfg.patch_size for n in a.shape[-2:])
    rot = get_3d_rotary_pos_embed(
        embed_dim=cfg.attention_head_dim,
        crops_coords=None,
        grid_size=grid,
        temporal_size=4,
        grid_type="slice",
        max_size=grid,
        device=a.device,
    )
    prompt = model.embedding.to(a)
    if prompt.shape[0] != a.shape[0]:
        prompt = prompt.repeat(a.shape[0], 1, 1)
    pred = p.transformer(
        hidden_states=a,
        encoder_hidden_states=prompt,
        timestep=t,
        image_rotary_emb=rot,
        return_dict=False,
    )[0]
    out = p.scheduler.get_velocity(pred, a, t)[:, 1:]
    return (1 / p.vae_scaling_factor_image) * out.permute(0, 2, 1, 3, 4)


def block(d, z, cache, lower, h=None):
    c = {}

    if lower:
        h, c["in"] = d.conv_in(z, conv_cache=cache.get("in"))

        h, c["mid"] = d.mid_block(h, None, z, conv_cache=cache.get("mid"))

    for i in range(1) if lower else range(1, 4):
        h, c[i] = d.up_blocks[i](h, None, z, conv_cache=cache.get(i))

    if not lower:
        h, c["norm"] = d.norm_out(h, z, conv_cache=cache.get("norm"))

        h, c["out"] = d.conv_out(d.conv_act(h), conv_cache=cache.get("out"))

    return h, c


def trunk(v, zq, batch):
    if v.post_quant_conv:
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    records = []
    for keys, tile in groups(zq, 1, batch, v):
        cache = {}
        arr = []
        for z in parts(tile, 3, 2):
            h, cache = block(v.decoder, z, cache, True)
            arr.append((z, h))
        records.append((keys, arr))
        del cache
    return records


def shared(records):
    grid = {}
    for keys, arr in records:
        # torch.cat allocates a separate copy for the blended head input.
        grid.update(zip(keys, torch.cat([a[1] for a in arr], 2).split(1)))
    return blend(grid, 2)


def upper(v, records, limit=25):
    grid = {}
    if not (limit in (1, 5, 9, 25)):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    for keys, arr in records:
        cache = {}
        out = []
        for z, h in arr:
            if limit < 9:
                z = z[:, :, : 1 + (limit - 1) // 4]
                h = h[:, :, : 1 + (limit - 1) // 2]
            x, cache = block(v.decoder, z, cache, False, h)
            out.append(x)
            if limit <= 9:
                break
        grid.update(zip(keys, torch.cat(out, 2).split(1)))
        del cache
    return blend(grid, 8)


def decode(v, z, batch):
    grid = {}
    for keys, tile in groups(z, 1, batch, v):
        cache = None
        out = []
        for q in parts(tile, 3, 2):
            x, cache = v.decoder(q, conv_cache=cache)
            out.append(x)
        grid.update(zip(keys, torch.cat(out, 2).split(1)))
        del cache
    return blend(grid, 8)


def _encoder_tiles(x):
    for i, y in enumerate(range(0, x.size(3), 200)):
        for j, u in enumerate(range(0, x.size(4), 288)):
            yield (i, j), x[..., y : y + 240, u : u + 360]


def _native_blend(v, grid):
    # Native encoder uses sequential BF16 scalar blends. Do not substitute the decoder's vector blend.
    out = []
    nr, nc = [max(z) + 1 for z in zip(*grid)]
    for i in range(nr):
        row = []
        for j in range(nc):
            tile = grid[i, j]
            if i:
                v.blend_v(grid[i - 1, j], tile, 5)
            if j:
                v.blend_h(grid[i, j - 1], tile, 9)
            row.append(tile[:, :, :, :25, :36])
        out.append(torch.cat(row, 4))
    return torch.cat(out, 3)


def encoder_first_group(v, lr):
    if not (v.quant_conv is None and v.num_sample_frames_batch_size == 8):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    if v.use_tiling and not (
        (v.tile_sample_min_height, v.tile_sample_min_width) == (240, 360)
    ):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    tile_in = preprocess(lr, 9)
    if not (v.use_tiling and (tile_in.size(4) > 360 or tile_in.size(3) > 240)):
        prefix, cache = v.encoder(tile_in, conv_cache=None)
        return prefix, {None: cache}
    data, states = {}, {}
    for key, tile in _encoder_tiles(tile_in):
        data[key], states[key] = v.encoder(tile, conv_cache=None)
    # Blending is pointwise in time. Keep all three blended planes including the two not scored.
    prefix = _native_blend(v, data)
    if not (prefix.size(2) == 3):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    return prefix, states


def encoder_resume(v, lr, prefix, states):
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    tile_in = preprocess(lr[9:], 16)
    if not (v.use_tiling and (tile_in.size(4) > 360 or tile_in.size(3) > 240)):
        cache = states.pop(None)
        parts = [prefix]
        for group in tile_in.split(8, 2):
            out, cache = v.encoder(group, conv_cache=cache)
            parts.append(out)
        return DiagonalGaussianDistribution(torch.cat(parts, 2))
    data = {}
    for key, tile in _encoder_tiles(tile_in):
        state = states.pop(key)
        tail = []
        for x in tile.split(8, 2):
            y, state = v.encoder(x, conv_cache=state)
            tail.append(y)
        del state
        data[key] = torch.cat(tail, 2)
    if states:
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    return DiagonalGaussianDistribution(torch.cat([prefix, _native_blend(v, data)], 2))


def _trim(state):
    # The two affine convolutions inside SpatialNorm are temporal 1x1.
    # Diffusers 0.33.1 stores a clone from slice [-0:] even though these never read a cache.
    for k in tuple(state):
        if k in ("conv_y", "conv_b"):
            state.pop(k)
        elif isinstance(state[k], dict):
            _trim(state[k])
    return state


def check_codec(v):
    if not (v.post_quant_conv is None):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    if not (v.num_latent_frames_batch_size == 2):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    affines = [
        m for n, m in v.decoder.named_modules() if n.endswith((".conv_y", ".conv_b"))
    ]
    if not (affines and all(m.time_kernel_size == 1 for m in affines)):
        raise ValueError("Unexpected CogVideoX codec state or dimensions")


def trunk_start(v, zq):
    records, states = [], []
    for keys, tile in groups(zq, 1, 4, v):
        z = tile[:, :, :3]
        h, cache = block(v.decoder, z, {}, True)
        records.append((keys, [(z, h)]))
        states.append((tile, _trim(cache)))
    return records, states


def trunk_resume(v, records, states):
    for (keys, arr), pair in zip(records, states, strict=True):
        tile, state = pair
        for z in tile[:, :, 3:].split(2, 2):
            h, state = block(v.decoder, z, state, True)
            arr.append((z, h))
        if not (len(arr) == 3):
            raise ValueError("Unexpected CogVideoX codec state or dimensions")
    states.clear()
    return records


def shared_range(records, start, stop):
    """Blend just the support required by the head and leave all raw tiles intact."""
    grid = {}
    for keys, arr in records:
        offset = 0
        vs = []
        for _, h in arr:
            end = offset + h.size(2)
            if offset < stop and end > start:
                vs.append(h[:, :, max(0, start - offset) : stop - offset])
            offset = end
            if offset >= stop:
                break
        x = torch.cat(vs, 2)
        if not (x.size(2) == stop - start):
            raise ValueError("Unexpected CogVideoX codec state or dimensions")
        grid.update(zip(keys, x.split(1)))
    return blend(grid, 2)


def complete_shared(records, front):
    return torch.cat((front, shared_range(records, front.size(2), 13)), 2)


def upper_first_group(v, records):
    grid, states = {}, {}
    for keys, arr in records:
        z, h = arr[0]
        x, state = block(v.decoder, z, {}, False, h)
        grid.update(zip(keys, x.split(1)))
        states[keys] = _trim(state)
    # Store group 0 once in blended form. Later groups have independent spatial blending.
    return blend(grid, 8), states


def upper_resume(v, records, prefix, states):
    suffix = {}
    for keys, arr in records:
        if not (len(arr) == 3):
            raise ValueError("Unexpected CogVideoX codec state or dimensions")
        state = states.pop(keys)
        out = []
        for z, h in arr[1:]:
            x, state = block(v.decoder, z, state, False, h)
            out.append(x)
        del state
        suffix.update(zip(keys, torch.cat(out, 2).split(1)))
    if states:
        raise ValueError("Unexpected CogVideoX codec state or dimensions")
    return torch.cat([prefix, blend(suffix, 8)], 2)
