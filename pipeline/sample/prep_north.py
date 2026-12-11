"""Set up the north extension: the finished map plus ROWS shot rows on top (Cambridge, Harvard).

    node pipeline/render/render.mjs data/render/north/manifest.json            # the new rows (seaLevel clamp)
    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.clean_render --src=data/render/north --dst=data/render/north_clean
    PYTHONPATH=. uv run --with pillow --with numpy python -m pipeline.sample.prep_north
    TL_RENDER=data/render/ext PYTHONPATH=. uv run ... python -m pipeline.sample.prep_patch north

Writes (all derived, nothing existing is changed):
- data/render/ext/{color,height}/: links to every cleaned shot, old (data/render/clean, with the sea_fill colour
  where it has one) and new (data/render/north_clean); data/render/ext/hell32.npy: hell32 with the new rows on top.
- data/render/ext_overlay/color/: links to the shots the patch pass reads instead of the Oscar render
  (sea_fill + north); upload with rsync -L.
- data/sample/north/blocks.json: the full run's blocks on the taller canvas (cores moved down by ROWS shots),
  so the sampler reads the same core latents (blocks/ and state/ link to data/sample/full).
- data/sample/north/tiles/: links to the seam-fixed decode tiles (patches/fix), renamed for the taller canvas.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.geo import Camera

ROWS, SHOT, B, T = 4, 2048, 32, 4096
DY = ROWS * SHOT  # 8192 px: a whole number of 4096 px decode tiles, so old tiles keep their pixels
FULL, NORTH = Path("data/sample/full"), Path("data/sample/north")
CLEAN, SEAFILL, NEW = Path("data/render/clean"), Path("data/render/seafill/color"), Path("data/render/north_clean")
EXT, OVER = Path("data/render/ext"), Path("data/render/ext_overlay/color")
R_EARTH = 6371000.0


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent))


def dec_height(a):
    a = a.astype(np.int64)
    h = ((a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]) / 100 - 200
    return np.where(a[..., 3] > 0, h, np.nan)


def hell_shot(sid, cam):
    """1/32 min height of one shot, curvature-corrected to ~ellipsoidal (as data/render/main/hell32.npy)."""
    sx, sy = (int(v) for v in sid.split("_"))
    h = dec_height(np.asarray(Image.open(NEW / "height" / f"{sid}.png").convert("RGBA")))
    blk = np.nanmin(h.reshape(SHOT // B, B, SHOT // B, B), axis=(1, 3))
    yy, xx = (np.mgrid[0:SHOT // B, 0:SHOT // B] * B + B // 2)
    enu = cam.px_to_enu(sx * SHOT + xx, sy * SHOT + yy, np.nan_to_num(blk))
    return blk + (enu[..., 0] ** 2 + enu[..., 1] ** 2) / (2 * R_EARTH)


def main():
    meta = json.loads((FULL / "blocks.json").read_text())
    c = meta["canvas"]
    new = sorted(p.stem for p in (NEW / "color").glob("*.png"))
    assert len(new) == (c["w"] // SHOT) * ROWS, f"expected {(c['w'] // SHOT) * ROWS} new shots, found {len(new)}"
    # render folders
    for d in ("color", "height"):
        for p in (CLEAN / d).glob("*.png"):
            link(SEAFILL / p.name if d == "color" and (SEAFILL / p.name).exists() else p, EXT / d / p.name)
        for p in (NEW / d).glob("*.png"):
            link(p, EXT / d / p.name)
    for p in [*SEAFILL.glob("*.png"), *(NEW / "color").glob("*.png")]:
        link(p, OVER / p.name)
    # hell32 for the taller canvas
    cam, old = Camera(), np.load("data/render/main/hell32.npy")
    top = np.full((DY // B, old.shape[1]), np.nan)
    for sid in new:
        sx, sy = (int(v) for v in sid.split("_"))
        x, y = sx * SHOT - c["x0"], sy * SHOT - (c["y0"] - DY)
        top[y // B:(y + SHOT) // B, x // B:(x + SHOT) // B] = hell_shot(sid, cam)
    np.save(EXT / "hell32.npy", np.concatenate([top, old]))
    # blocks on the taller canvas
    m = json.loads(json.dumps(meta))
    m["canvas"] = dict(x0=c["x0"], y0=c["y0"] - DY, w=c["w"], h=c["h"] + DY)
    for b in m["blocks"]:
        b["core"][1] += DY
        b["region"][1] += DY
        b.pop("grids", None)
    NORTH.mkdir(parents=True, exist_ok=True)
    (NORTH / "blocks.json").write_text(json.dumps(m))
    for d in ("blocks", "state"):
        link(FULL / d, NORTH / d)
    for p in (FULL / "patches" / "fix" / "tiles").glob("t_*.png"):
        ty, tx = (int(v) for v in p.stem[2:].split("_"))
        link(p, NORTH / "tiles" / f"t_{ty + DY // T:02d}_{tx:02d}.png")
    print(f"{len(new)} new shots, canvas {c['w']} x {c['h'] + DY}, hell32 {np.load(EXT / 'hell32.npy').shape}, "
          f"{len(list((NORTH / 'tiles').glob('*.png')))} base tiles, {len(list(OVER.glob('*.png')))} overlay shots")


if __name__ == "__main__":
    main()
