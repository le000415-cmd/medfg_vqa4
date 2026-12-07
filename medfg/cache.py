"""Frozen-encoder feature cache.

SigLIP is frozen and the paper uses no image augmentation, so its output for a given
image never changes. Encoding every unique image once and reusing the features removes
the encoder forward (and JPEG/PNG decoding) from every training step. The model is
unchanged -- FMF, the projector, GACA and the LLM still run on every step.

Memory: 729 x 1152 bf16 = 1.6 MiB per image. VQA-RAD (~315 images) ~ 0.5 GiB;
100k images ~ 160 GiB -> for large datasets use a disk-backed cache instead.
"""
import time

import torch
from torch.utils.data import DataLoader

from .data import UniqueImages


@torch.no_grad()
def cache_gib(model, ds, dtype=torch.bfloat16):
    v = model.vision.config
    n_tok = (v.image_size // v.patch_size) ** 2
    return len(ds.image_paths) * n_tok * v.hidden_size * torch.empty((), dtype=dtype).element_size() / 2**30


def build_vision_cache(model, ds, device, batch_size=64, workers=4, max_gib=40.0, log=print,
                       dtype=torch.bfloat16):
    n = len(ds.image_paths)
    v = model.vision.config
    n_tok = (v.image_size // v.patch_size) ** 2
    gib = cache_gib(model, ds, dtype)
    if gib > max_gib:
        raise RuntimeError(f"vision cache would need {gib:.1f} GiB (> {max_gib}); use a disk cache")
    t = time.time()
    cache = torch.empty(n, n_tok, v.hidden_size, dtype=dtype, device=device)
    # own generator: a DataLoader with workers draws a seed from the global RNG, which
    # would otherwise shift the training shuffle (bench run 3, variant D)
    dl = DataLoader(UniqueImages(ds), batch_size, shuffle=False, num_workers=workers,
                    generator=torch.Generator())
    i = 0
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for px in dl:
        with torch.autocast(**amp):
            f = model.vision_features(px.to(device, non_blocking=True))
        cache[i: i + len(px)] = f.to(dtype)
        i += len(px)
    log(f"[cache] {n} unique images -> {gib:.2f} GiB on {device} in {time.time()-t:.1f}s")
    return cache
