"""Cut a canvas region for the MultiDiffusion sampler and write its windows with captions.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.sample.prep_region [region]

data/sample/<region>/
  render.png      the cleaned render of the region (the edit input)
  windows.json    region size, seed, and two window grids; each window: x, y (region px) and its caption
  frames/         per-window colour/height crops, only used to write the water sentence

Windows are 1024 px (the LoRA's training size) at stride 768. Grid A starts at 0, grid B is shifted
384 px, plus windows flush with both edges, so every pixel gets a prediction on every step. Steps
alternate A, B, A, ... (as in Tiny London / Isometric Toronto). The caption is the training caption:
FIDELITY + gouache + the window's own water sentence.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

from pipeline.teacher import bakeoff as B
from pipeline.teacher.bakeoff_frames import SHOT, load_shot
from pipeline.train.prep_lora import caption

WIN, STRIDE, SHIFT, SEED = 1024, 768, 384, 42
# canvas px (x0, y0, w, h); multiples of 32 (the DiT's 2x2 latent groups)
REGIONS = {
    # inner-harbour hold-out block: Seaport piers, dense city, shoreline, open water (never trained on)
    "pilot_harbour": (-7936, -6144, 2560, 2560),
    # style test off Boston (TL_RENDER=data/render/providence_n_clean TL_SEA=-30.8, looking north): Brown's Main Green,
    # Thayer St, College Hill down to the Providence River and the edge of downtown
    "pilot_brown_n": (-1792, -896, 2560, 2560),
    # the whole north-facing Brown / College Hill render (same env as pilot_brown_n); out.png decodes in 4096 tiles
    "brown_n": (-4096, -4096, 8192, 8192),
}


def crop_rect(x, y, w, h, d, mode):
    """A w x h crop with top-left (x, y) in canvas px, assembled from the 2048 px shots it spans."""
    out = Image.new(mode, (w, h))
    for sy in range((y // SHOT) * SHOT, y + h, SHOT):
        for sx in range((x // SHOT) * SHOT, x + w, SHOT):
            im = load_shot(f"{sx // SHOT:+04d}_{sy // SHOT:+04d}", d)
            if im is not None:
                out.paste(im.convert(mode), (sx - x, sy - y))
    return out


def positions(n, start):
    """Window starts along one axis: start, start + STRIDE, ..., plus windows flush with 0 and n - WIN."""
    p = set(range(start, n - WIN + 1, STRIDE)) | {0, n - WIN}
    return sorted(p)


def main(name):
    x0, y0, w, h = REGIONS[name]
    assert w >= WIN and h >= WIN and x0 % 32 == y0 % 32 == w % 32 == h % 32 == 0
    out = Path("data/sample") / name
    if out.exists():
        shutil.rmtree(out)
    for d in ("color", "height"):
        (out / "frames" / d).mkdir(parents=True)
    render = crop_rect(x0, y0, w, h, "color", "RGB")
    height = crop_rect(x0, y0, w, h, "height", "RGBA")
    render.save(out / "render.png")
    B.FR = out / "frames"  # water_mask() reads its crops from here
    from pipeline.geo import Camera
    from pipeline.teacher.bakeoff_frames import SRC
    cs = json.loads((SRC / "manifest.json").read_text())["manifests"][0]["camera"]
    B.SEA_H = float(os.environ.get("TL_SEA", B.SEA_H))  # TL_SEA=-30.8 for the Providence River
    B.CAM = Camera(origin=tuple(cs["origin"]), heading_deg=cs["heading_deg"], tilt_deg=cs["tilt_deg"], m_per_px=cs["m_per_px"])
    grids = []
    for g, start in enumerate((0, SHIFT)):
        wins = []
        for y in positions(h, start):
            for x in positions(w, start):
                wid = f"{'AB'[g]}_{x:05d}_{y:05d}"
                render.crop((x, y, x + WIN, y + WIN)).save(out / "frames/color" / f"{wid}.png")
                height.crop((x, y, x + WIN, y + WIN)).save(out / "frames/height" / f"{wid}.png")
                m = dict(name=wid, x=x0 + x, y=y0 + y, w=WIN, h=WIN)
                m["water"] = B.water_sentence(m)
                wins.append(dict(id=wid, x=x, y=y, caption=caption(m), water=m["water"]))
        grids.append(wins)
        print(f"grid {'AB'[g]}: {len(wins)} windows")
    meta = dict(name=name, x0=x0, y0=y0, w=w, h=h, win=WIN, seed=SEED, grids=grids)
    (out / "windows.json").write_text(json.dumps(meta, indent=1))
    for g in grids:
        for wi in g:
            print(f"  {wi['id']}  {wi['water']}")
    print(f"-> {out}/render.png, windows.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pilot_harbour")
