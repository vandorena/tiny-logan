"""Lay out the full-map MultiDiffusion run: blocks, phases, margins, and every window with its caption.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.sample.prep_blocks

Writes data/sample/full/blocks.json. The sampler (multidiffusion.py, TL_BLOCKS mode) reads it on Oscar together
with the cleaned render shots (data/render/clean/color, synced to scratch).

- The canvas (23 x 17 shots of 2048 px) is cut into NX x NY blocks ("cores"), edges on the 32 px grid.
- Phase = (bx % 2) + 2 (by % 2). Blocks of one phase never touch, so they can run at the same time (2 GPUs).
  A block may start once its lower-phase neighbours are done.
- Each block is sampled over its core plus a MARGIN towards every lower-phase (finished) neighbour. In the margin
  the finished latent is pinned (re-noised to the current step), so the new core continues it without a seam.
- Windows and captions as in prep_region.py: 1024 px, stride 768, grid B shifted 384, the training caption with
  the window's own water sentence.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.sample.prep_region import SHIFT, WIN, positions
from pipeline.teacher import bakeoff as B
from pipeline.teacher.bakeoff_frames import SHOT, load_shot
from pipeline.train.prep_lora import caption

OUT = Path("data/sample/full")
X0, Y0, W, H = -12 * SHOT, -8 * SHOT, 23 * SHOT, 17 * SHOT  # canvas px: 47104 x 34816
NX, NY, MARGIN, RAMP, SEED = 6, 5, 768, 128, 42


def phase(bx, by):
    return (bx % 2) + 2 * (by % 2)


def edges(n, total):
    return [round(i * total / n / 32) * 32 for i in range(n)] + [total]


@lru_cache(maxsize=24)
def shot(sx, sy, d):
    im = load_shot(f"{sx:+04d}_{sy:+04d}", d)
    return None if im is None else np.asarray(im.convert("RGB" if d == "color" else "RGBA"))


def crop(x, y, d):
    """1024 x 1024 crop at canvas px (x, y) from the shots, as an array (missing shots stay 0)."""
    out = np.zeros((WIN, WIN, 3 if d == "color" else 4), np.uint8)
    for sy in range(y // SHOT, (y + WIN - 1) // SHOT + 1):
        for sx in range(x // SHOT, (x + WIN - 1) // SHOT + 1):
            a = shot(sx, sy, d)
            if a is None:
                continue
            ox, oy = sx * SHOT - x, sy * SHOT - y
            x1, y1, x2, y2 = max(ox, 0), max(oy, 0), min(ox + SHOT, WIN), min(oy + SHOT, WIN)
            out[y1:y2, x1:x2] = a[y1 - oy:y2 - oy, x1 - ox:x2 - ox]
    return out


def block_windows(args):
    """Both window grids of one block region, each window with its water sentence."""
    bid, rx, ry, rw, rh = args
    grids = []
    for start in (0, SHIFT):
        wins = []
        for y in positions(rh, start):
            for x in positions(rw, start):
                cx, cy = X0 + rx + x, Y0 + ry + y
                m = dict(name=f"{bid}_{x}_{y}", x=cx, y=cy, w=WIN, h=WIN)
                wins.append(dict(x=x, y=y, water=B.water_sentence(m, crop(cx, cy, "color"), crop(cx, cy, "height"))))
        grids.append(wins)
    return bid, grids


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ex, ey = edges(NX, W), edges(NY, H)
    blocks = []
    for by in range(NY):
        for bx in range(NX):
            p = phase(bx, by)
            cx, cy, cw, ch = ex[bx], ey[by], ex[bx + 1] - ex[bx], ey[by + 1] - ey[by]
            lower = lambda i, j: 0 <= i < NX and 0 <= j < NY and phase(i, j) < p
            l, r = MARGIN * lower(bx - 1, by), MARGIN * lower(bx + 1, by)
            t, b = MARGIN * lower(bx, by - 1), MARGIN * lower(bx, by + 1)
            nb = [f"b{j}{i}" for j in range(by - 1, by + 2) for i in range(bx - 1, bx + 2) if (i, j) != (bx, by) and lower(i, j)]
            blocks.append(dict(id=f"b{by}{bx}", bx=bx, by=by, phase=p, core=[cx, cy, cw, ch],
                               region=[cx - l, cy - t, cw + l + r, ch + t + b], after=nb))
    jobs = [(b["id"], *b["region"]) for b in blocks]
    with ProcessPoolExecutor(8) as pool:
        done = dict(pool.map(block_windows, jobs))
    caps = []
    for b in blocks:
        b["grids"] = []
        for wins in done[b["id"]]:
            g = []
            for w_ in wins:
                c = caption(dict(water=w_["water"]))
                if c not in caps:
                    caps.append(c)
                g.append(dict(x=w_["x"], y=w_["y"], c=caps.index(c)))
            b["grids"].append(g)
    meta = dict(canvas=dict(x0=X0, y0=Y0, w=W, h=H), shot=SHOT, win=WIN, margin=MARGIN, ramp=RAMP, seed=SEED,
                captions=caps, blocks=blocks)
    (OUT / "blocks.json").write_text(json.dumps(meta))
    n = sum(len(g) for b in blocks for g in b["grids"])
    evals = sum(4 * (len(b["grids"][0]) + len(b["grids"][1])) for b in blocks)
    for b in blocks:
        print(f"{b['id']} phase {b['phase']}  core {b['core'][2]}x{b['core'][3]}  region {b['region'][2]}x{b['region'][3]}"
              f"  windows {len(b['grids'][0])}+{len(b['grids'][1])}  after {','.join(b['after']) or '-'}")
    print(f"{len(blocks)} blocks, {n} windows, {len(caps)} distinct captions, {evals} window evals "
          f"(~{evals * 1.69 / 3600:.1f} GPU h at the pilot's 1.69 s)")


if __name__ == "__main__":
    main()
