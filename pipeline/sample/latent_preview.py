"""Rough RGB preview of sampler latents, without the VAE (which only runs on Oscar).

    PYTHONPATH=. uv run --with torch --with numpy --with pillow python -m pipeline.sample.latent_preview \
      [fit.png fit_latent.pt] latent.pt [latent.pt ...]

Fits a linear map from the 64 latent channels to RGB on a decoded pair (default: the pilot's out.png and its
final latent), then applies it to each given latent (block core.pt files or step latents) and writes <name>.jpg
next to it, at 1 px per latent cell (1/16 scale). Good enough to spot black areas, noise or seams; not colour-exact.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

FIT = ("data/sample/pilot_harbour/out/out.png", "data/sample/pilot_harbour/out/latent_8.pt")


def fit(png, pt):
    lat = torch.load(pt).float()[0]  # (C, h, w)
    c, h, w = lat.shape
    rgb = np.asarray(Image.open(png).convert("RGB").resize((w, h), Image.BOX), np.float64) / 255
    X = np.c_[lat.reshape(c, -1).T.numpy(), np.ones(h * w)]
    A, *_ = np.linalg.lstsq(X, rgb.reshape(-1, 3), rcond=None)
    err = np.abs(X @ A - rgb.reshape(-1, 3)).mean() * 255
    return A, err


def preview(A, pt):
    lat = torch.load(pt).float()[0]
    c, h, w = lat.shape
    X = np.c_[lat.reshape(c, -1).T.numpy(), np.ones(h * w)]
    img = np.clip(X @ A, 0, 1).reshape(h, w, 3)
    out = Path(pt).with_suffix(".jpg")
    Image.fromarray(np.uint8(img * 255)).save(out, quality=92)
    return out, (w, h)


if __name__ == "__main__":
    args = sys.argv[1:]
    png, pt = (args[0], args[1]) if args and args[0].endswith(".png") else FIT
    if args and args[0].endswith(".png"):
        args = args[2:]
    A, err = fit(png, pt)
    print(f"fit on {pt}: mean abs error {err:.1f}/255 at 1/16 scale")
    for p in args:
        out, size = preview(A, p)
        print(f"{p} -> {out}  {size[0]}x{size[1]}")
