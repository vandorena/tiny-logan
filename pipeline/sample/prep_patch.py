"""Lay out a patch pass over the finished full map: re-sample one masked area from scratch, the rest pinned.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.sample.prep_patch sea

Patch "seams": a strip along every inner block edge (the zigzag seam). Patch "fix": sea + seams in one pass.
Patch "sea": the filler sea replaced by pipeline/render/sea_fill.py (mask data/render/seafill/mask32.npy, new
colour shots in data/render/seafill/color). Writes data/sample/full/patches/<name>/{patch.json, free.npy}.

- free.npy (latent cells, 16 px, over the patch region): 1 = re-sampled from noise, 0 = pinned to the finished
  map. The sampler ramps the pin over `ramp` cells into the pinned side, and keeps the whole region latent, so
  the patch meets the map where the pin is exactly 1 (no seam, unlike block cores).
- Region = bbox of the free cells + MARGIN of pinned context, clipped to the canvas, on the 32 px grid.
- Windows as in prep_blocks (1024 px, stride 768, grid B shifted 384), but only those that touch a free or ramp
  cell; captions use the new colour shots for the water sentence.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from pipeline.sample import prep_blocks as PB
from pipeline.sample.prep_region import SHIFT, WIN, positions
from pipeline.teacher import bakeoff as B
from pipeline.train.prep_lora import caption

BASE = Path("data/sample/full")
VAE, MARGIN, RAMP = 16, 768, 128
SEAM_HALF = 96  # px each side of a block edge re-sampled by the "seams" patch
SEA = "data/render/seafill/mask32.npy"
PATCHES = {"sea": dict(mask32=SEA, color="data/render/seafill/color"),
           "seams": dict(mask32="seams", color="data/render/seafill/color"),
           "fix": dict(mask32=SEA + "+seams", color="data/render/seafill/color"),
           # quick GPU check before a big pass: the seams within 1536 px of one block corner (Logan terminals)
           "test": dict(mask32="seams", color="data/render/seafill/color", box=[23552 - 1536, 13920 - 1536, 3072, 3072]),
           # the 4 new shot rows on top (prep_north.py; run with TL_RENDER=data/render/ext), pinned to the
           # seam-fixed map below them
           "north": dict(base="data/sample/north", mask32="top:8192", color="data/render/ext_overlay/color",
                         base_layers=[dict(region=[0, 8192, 47104, 34816], latent="../full/patches/fix/patch.pt")])}


def seam_mask(c):
    """32 px cells within SEAM_HALF of an inner block edge (the 1-2 px zigzag where cores were butted together)."""
    m = np.zeros((c["h"] // 32, c["w"] // 32), bool)
    k = SEAM_HALF // 32
    for e in PB.edges(PB.NX, c["w"])[1:-1]:
        m[:, e // 32 - k:e // 32 + k] = True
    for e in PB.edges(PB.NY, c["h"])[1:-1]:
        m[e // 32 - k:e // 32 + k, :] = True
    return m


def load_mask(spec, c):
    m = np.zeros((c["h"] // 32, c["w"] // 32), bool)
    for part in spec.split("+"):
        if part.startswith("top:"):  # every cell above canvas px y
            m[:int(part[4:]) // 32] = True
        else:
            m |= seam_mask(c) if part == "seams" else np.load(part).astype(bool)
    return m


def color_crop(x, y, over):
    """1024 px colour crop at canvas px (x, y): the patch's new shots where it has them, else the clean render."""
    out = PB.crop(x, y, "color")
    for sy in range(y // PB.SHOT, (y + WIN - 1) // PB.SHOT + 1):
        for sx in range(x // PB.SHOT, (x + WIN - 1) // PB.SHOT + 1):
            p = Path(over) / f"{sx:+04d}_{sy:+04d}.png"
            if not p.exists():
                continue
            a = np.asarray(Image.open(p).convert("RGB"))
            ox, oy = sx * PB.SHOT - x, sy * PB.SHOT - y
            x1, y1, x2, y2 = max(ox, 0), max(oy, 0), min(ox + PB.SHOT, WIN), min(oy + PB.SHOT, WIN)
            out[y1:y2, x1:x2] = a[y1 - oy:y2 - oy, x1 - ox:x2 - ox]
    return out


def water(args):
    wx, wy, over = args
    m = dict(name=f"p_{wx}_{wy}", x=wx, y=wy, w=WIN, h=WIN)
    return B.water_sentence(m, color_crop(wx, wy, over), PB.crop(wx, wy, "height"))


def main(name):
    cfg = PATCHES[name]
    base = Path(cfg.get("base", BASE))
    meta = json.loads((base / "blocks.json").read_text())
    c = meta["canvas"]
    Wl, Hl = c["w"] // VAE, c["h"] // VAE
    m32 = load_mask(cfg["mask32"], c)
    if "box" in cfg:  # keep only the free cells inside box (canvas px from the top-left)
        bx, by, bw, bh = (v // 32 for v in cfg["box"])
        m32[:by], m32[by + bh:], m32[:, :bx], m32[:, bx + bw:] = False, False, False, False
    free = np.kron(m32, np.ones((2, 2), bool))[:Hl, :Wl]  # 32 px cells -> 16 px cells
    ys, xs = np.where(free)
    xs, ys = np.array(xs.tolist()), np.array(ys.tolist())
    x1 = max((xs.min() * VAE - MARGIN) // 32 * 32, 0)
    y1 = max((ys.min() * VAE - MARGIN) // 32 * 32, 0)
    x2 = min(-(-((xs.max() + 1) * VAE + MARGIN) // 32) * 32, c["w"])
    y2 = min(-(-((ys.max() + 1) * VAE + MARGIN) // 32) * 32, c["h"])
    x1, y1, x2, y2 = (int(v) for v in (x1, y1, x2, y2))
    rw, rh = x2 - x1, y2 - y1
    f = free[y1 // VAE:y2 // VAE, x1 // VAE:x2 // VAE]
    near = ndi.binary_dilation(f, iterations=RAMP // VAE)  # free + ramp cells
    out = base / "patches" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "free.npy", f.astype(np.uint8))
    n = WIN // VAE
    grids, jobs = [], []
    for start in (0, SHIFT):
        wins = [(x, y) for y in positions(rh, start) for x in positions(rw, start)
                if near[y // VAE:y // VAE + n, x // VAE:x // VAE + n].any()]
        grids.append(wins)
        jobs += [(c["x0"] + x1 + x, c["y0"] + y1 + y, cfg["color"]) for x, y in wins]
    with ProcessPoolExecutor(8) as pool:
        sentences = list(pool.map(water, jobs, chunksize=8))
    caps, gi, k = [], [], 0
    for wins in grids:
        gl = []
        for x, y in wins:
            cap = caption(dict(water=sentences[k])); k += 1
            if cap not in caps:
                caps.append(cap)
            gl.append(dict(x=x, y=y, c=caps.index(cap)))
        gi.append(gl)
    info = dict(name=name, region=[x1, y1, rw, rh], ramp=RAMP, color=cfg["color"], captions=caps, grids=gi,
                changed=sorted(p.stem for p in Path(cfg["color"]).glob("*.png")), base_layers=cfg.get("base_layers", []))
    (out / "patch.json").write_text(json.dumps(info))
    evals = 4 * (len(gi[0]) + len(gi[1]))
    T = 4096
    tiles = [(ty, tx) for ty in range(y1 // T, (y2 - 1) // T + 1) for tx in range(x1 // T, (x2 - 1) // T + 1)]
    print(f"{name}: region {x1},{y1} {rw}x{rh} px, free {f.mean():.0%} of it, windows {len(gi[0])}+{len(gi[1])}, "
          f"{len(caps)} captions, {evals} evals (~{evals * 1.69 / 3600:.1f} GPU h), {len(tiles)} tiles to re-decode")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sea")
