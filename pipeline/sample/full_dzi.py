"""Deep Zoom pyramid of the decoded full-map sample, for the full-run page (full_preview.py).

    PYTHONPATH=. uv run --with pillow python -m pipeline.sample.full_dzi   ->  http://127.0.0.1:8765/dev/full/
    ... full_dzi data/sample/full/tiles_tone data/preview/map     the finished map: / and dev/full_tone show it
    ... full_dzi <tiles dir> data/preview/dev/<name>              another tile set, with a copy of the full-run page
    TL_BASE=data/sample/north TL_RENDER_DZI=../render-north/tiles.dzi ... full_dzi data/sample/north/tiles_tone \
      data/preview/dev/full-render-new                             another canvas: its size, its render, no outlines

Reads data/sample/full/tiles/t_<ty>_<tx>.png (4096 px decode tiles from multidiffusion.py, edge tiles smaller)
and writes data/preview/dev/full/sample.dzi + sample_files/, on the same canvas as the render's ../render/tiles.dzi.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
import shutil
import sys
from pathlib import Path

from PIL import Image

SRC = Path(os.environ.get("TL_BASE", "data/sample/full"))
RENDER_DZI = os.environ.get("TL_RENDER_DZI")
TILES = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC / "tiles"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/preview/dev/full")
TILE, BIG, EXT = 512, 4096, "jpg"
meta = json.loads((SRC / "blocks.json").read_text())
W, H = meta["canvas"]["w"], meta["canvas"]["h"]
MAXL = math.ceil(math.log2(max(W, H)))
files = OUT / "sample_files"


def level_size(l):
    f = 2 ** (MAXL - l)
    return math.ceil(W / f), math.ceil(H / f)


def cut(p):
    """One decode tile -> its full-res 512 px DZI tiles."""
    ty, tx = (int(v) for v in p.stem.split("_")[1:])
    im = Image.open(p).convert("RGB")
    k = BIG // TILE
    for j in range(math.ceil(im.height / TILE)):
        for i in range(math.ceil(im.width / TILE)):
            im.crop((i * TILE, j * TILE, min((i + 1) * TILE, im.width), min((j + 1) * TILE, im.height))).save(
                files / str(MAXL) / f"{tx * k + i}_{ty * k + j}.{EXT}", quality=90)


def down(args):
    l, c, r = args
    w, h = level_size(l)
    tw, th = min(TILE, w - c * TILE), min(TILE, h - r * TILE)
    canvas = Image.new("RGB", (tw * 2, th * 2), (40, 40, 40))
    for dj in range(2):
        for di in range(2):
            p = files / str(l + 1) / f"{2 * c + di}_{2 * r + dj}.{EXT}"
            if p.exists():
                canvas.paste(Image.open(p), (di * TILE, dj * TILE))
    canvas.resize((tw, th), Image.LANCZOS).save(files / str(l) / f"{c}_{r}.{EXT}", quality=90)


def main():
    tiles = sorted(TILES.glob("t_*.png"))
    if OUT.parent == Path("data/preview/dev") and OUT.name != "full":  # reuse the full-run page (../render/tiles.dzi + sample.dzi)
        OUT.mkdir(parents=True, exist_ok=True)
        page = Path("data/preview/dev/full/index.html").read_text()
        if RENDER_DZI:  # another canvas: its render under the swipe bar; the full run's block outlines don't fit it
            page = page.replace("'../render/tiles.dzi'", f"'{RENDER_DZI}'")
            page = re.sub(r"BLOCKS = \[.*?\];", "BLOCKS = [];", page, count=1, flags=re.S)
        (OUT / "index.html").write_text(page)
    want = math.ceil(H / BIG) * math.ceil(W / BIG)
    print(f"{len(tiles)}/{want} decode tiles, canvas {W} x {H}, levels 0..{MAXL}")
    for l in range(MAXL + 1):
        (files / str(l)).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        list(ex.map(cut, tiles))
        for l in range(MAXL - 1, -1, -1):
            w, h = level_size(l)
            list(ex.map(down, [(l, c, r) for r in range(math.ceil(h / TILE)) for c in range(math.ceil(w / TILE))], chunksize=16))
    (OUT / "sample.dzi").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?><Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="{EXT}" Overlap="0" TileSize="{TILE}"><Size Width="{W}" Height="{H}"/></Image>')
    print(f"-> {OUT / 'sample.dzi'}  (for map/: rerun pipeline.post.site; for dev/full: full_preview.py)")


if __name__ == "__main__":
    main()
