"""Zoomable full-resolution grid of the bake-off: columns = scenes, rows = input + 6 model/style outputs.

    PYTHONPATH=. uv run --with pillow python -m pipeline.teacher.bakeoff_viewer [out_dir] [round_dir]
    defaults: data/preview/dev/bakeoff, data/teacher/bakeoff  ->  http://127.0.0.1:8765/dev/bakeoff/
    Rows are every <round_dir>/out/<model>/<style>/ that exists.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/preview/dev/bakeoff")
ROOT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/teacher/bakeoff")
F, GAP, LEFT, TOP, TILE = 1024, 24, 420, 150, 512
NAMES = {"gemini-3-pro-image": "Nano Banana Pro", "gemini-nano-banana-2.1": "Nano Banana 2.1"}
ORDER = ["pixel", "gouache", "vector", "gouache_A", "gouache_B"]
ROWS = [("Input (cleaned render)", ROOT / "frames/color")] + [
    (f"{NAMES.get(md.name, md.name)} / {sd.name}", sd)
    for md in sorted((ROOT / "out").iterdir(), key=lambda p: list(NAMES).index(p.name) if p.name in NAMES else 9)
    if md.is_dir()
    for sd in sorted(md.iterdir(), key=lambda p: ORDER.index(p.name) if p.name in ORDER else 9) if sd.is_dir()]


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose():
    frames = json.loads((ROOT / "frames.json").read_text())
    checks = json.loads((ROOT / "checks.json").read_text())
    W = LEFT + len(frames) * (F + GAP)
    H = TOP + len(ROWS) * (F + GAP)
    im = Image.new("RGB", (W, H), (18, 22, 28))
    d = ImageDraw.Draw(im)
    big, small = font(44), font(28)
    for c, meta in enumerate(frames):
        x = LEFT + c * (F + GAP)
        d.text((x + 8, 18), meta["name"].split("_", 1)[1].replace("_", " "), font=big, fill=(240, 240, 240))
        d.text((x + 8, 82), meta["tests"], font=small, fill=(150, 165, 180))
    for r, (label, src) in enumerate(ROWS):
        y = TOP + r * (F + GAP)
        model, _, style = label.partition(" / ")
        d.text((24, y + 24), model, font=big, fill=(240, 240, 240))
        if style:
            d.text((24, y + 84), style, font=big, fill=(255, 200, 90))
        for c, meta in enumerate(frames):
            x = LEFT + c * (F + GAP)
            p = src / f"{meta['name']}.png"
            if p.exists():
                im.paste(Image.open(p).convert("RGB"), (x, y))
            key = f"{src.parent.name}/{src.name}/{meta['name']}"
            if r and key in checks:
                k = checks[key]
                tag = f"shift {k['shift_px']:.2f}px  edge keep {k['edge_keep']:.2f}"
                d.rectangle((x, y + F - 40, x + 430, y + F), fill=(0, 0, 0))
                d.text((x + 8, y + F - 36), tag, font=small, fill=(255, 255, 255))
    return im


def dzi(im):
    if OUT.exists():
        shutil.rmtree(OUT)
    files = OUT / "tiles_files"
    W, H = im.size
    maxl = math.ceil(math.log2(max(W, H)))
    level = im
    for lv in range(maxl, -1, -1):
        (files / str(lv)).mkdir(parents=True, exist_ok=True)
        w, h = level.size
        for r in range(math.ceil(h / TILE)):
            for c in range(math.ceil(w / TILE)):
                level.crop((c * TILE, r * TILE, min(w, (c + 1) * TILE), min(h, (r + 1) * TILE))).save(
                    files / str(lv) / f"{c}_{r}.jpg", quality=90)
        level = level.resize((max(1, math.ceil(w / 2)), max(1, math.ceil(h / 2))), Image.LANCZOS)
    (OUT / "tiles.dzi").write_text(
        '<?xml version="1.0" encoding="UTF-8"?><Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="jpg" Overlap="0" TileSize="{TILE}"><Size Width="{W}" Height="{H}"/></Image>')
    (OUT / "index.html").write_text(INDEX.replace("__W__", str(W)).replace("__H__", str(H))
                                    .replace("__TITLE__", "Teacher " + ROOT.name.replace("bakeoff", "bake-off").replace("round2", "round 2")))


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Logan bake-off</title>
<style>
  html,body { margin:0; height:100%; background:#12161c; color:#e6edf3; font:13px/1.4 system-ui,sans-serif; }
  #v { position:absolute; inset:0; }
  #hud { position:absolute; left:12px; top:12px; background:rgba(15,23,32,.85); padding:8px 12px; border-radius:8px; pointer-events:none; }
  #hud span { color:#8b98a5 }
</style></head><body>
<div id="v"></div>
<div id="hud"><b>__TITLE__</b> <span>· columns = scenes · rows = input + 6 model/style versions · __W__ × __H__ px</span><br>
<span id="z">scroll or pinch to zoom; full resolution at 100%</span></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  const v = OpenSeadragon({ id: 'v', tileSources: 'tiles.dzi', prefixUrl: 'https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/images/',
    maxZoomPixelRatio: 4, showNavigator: true, navigatorPosition: 'BOTTOM_RIGHT', visibilityRatio: 0.5, animationTime: 0.6 });
  const z = document.getElementById('z');
  v.addHandler('zoom', () => {
    const r = v.viewport.viewportToImageZoom(v.viewport.getZoom(true));
    z.textContent = `zoom ${(r * 100).toFixed(0)}% of native` + (r >= 1 ? ' (full resolution)' : '');
  });
</script></body></html>
"""

if __name__ == "__main__":
    img = compose()
    print("grid", img.size)
    dzi(img)
    print("wrote", OUT / "index.html")
