"""Pick the 11 teacher bake-off frames: one per hard case, cut from the CLEANED render.

    PYTHONPATH=. uv run --with pillow --with numpy python -m pipeline.teacher.bakeoff_frames

Writes data/teacher/bakeoff/frames/{color,height,mask}/<name>.png, frames.json and sheet.jpg.
Each frame is 1024 x 1024 at native 0.23 m/px (the LoRA window size), centred on a hand-picked
lat/lon. `up_m` raises the centre for tall subjects so their tops stay in frame.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pipeline.geo import Camera

SRC = Path(os.environ.get("TL_RENDER", "data/render/clean"))  # TL_RENDER=data/render/ext for the north rows
OUT = Path("data/teacher/bakeoff/frames")
F, SHOT = 1024, 2048
SEA = -28.4  # ellipsoidal MSL

FRAMES = [
    # name, lat, lon, height above MSL for the centre, what it tests
    ("01_terminal_gates", 42.3685, -71.0157, 4, "cleaned apron, jet bridges, terminal roofs: no invented planes"),
    ("02_runway_crossing", 42.3600, -71.0080, 4, "big empty tarmac + grass, markings: no invented texture"),
    ("03_castle_island", 42.3375, -71.0115, 4, "fort, causeway, beach and seawall: shoreline accuracy"),
    ("04_fidi_towers", 42.3555, -71.0560, 90, "tall leaning towers, occlusion, dense detail"),
    ("05_zakim_bridge", 42.3680, -71.0625, 25, "thin cables and deck over water"),
    ("06_conley_cranes", 42.3415, -71.0265, 30, "container cranes, containers, repetition"),
    ("07_belle_isle_marsh", 42.3865, -70.9950, 1, "tidal flats and marsh channels: land vs water"),
    ("08_eagle_hill_houses", 42.3790, -71.0360, 15, "dense small triple-decker roofs: no melting"),
    ("09_seaport_piers", 42.3500, -71.0390, 4, "piers, boats, docks at the water's edge"),
    ("10_spectacle_island", 42.3225, -70.9900, 3, "open water, beach and pier at an island shore"),
    ("11_runway_27_markings", 42.3599, -70.9895, 4, "threshold piano keys, '27' designator, blast-pad chevrons: no garbled text"),
]


def load_shot(sid, d):
    p = SRC / d / f"{sid}.png"
    return Image.open(p) if p.exists() else None


def crop(x, y, d, mode):
    """Assemble an F x F crop with top-left (x, y) in canvas pixels from whichever shots it spans."""
    out = Image.new(mode, (F, F))
    for sy in range((y // SHOT) * SHOT, y + F, SHOT):
        for sx in range((x // SHOT) * SHOT, x + F, SHOT):
            im = load_shot(f"{sx // SHOT:+04d}_{sy // SHOT:+04d}", d)
            if im is not None:
                out.paste(im.convert(mode), (sx - x, sy - y))
    return out


def main():
    cam = Camera()
    for d in ("color", "height", "mask"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    meta, thumbs = [], []
    for name, lat, lon, up, why in FRAMES:
        cx, cy, _ = cam.lla_to_px(lat, lon, SEA + up)
        x, y = int(round(cx)) - F // 2, int(round(cy)) - F // 2
        col, hgt, msk = crop(x, y, "color", "RGB"), crop(x, y, "height", "RGBA"), crop(x, y, "mask", "L")
        c = np.asarray(col)
        magenta = float(((c[..., 0] == 255) & (c[..., 1] == 0) & (c[..., 2] == 255)).mean())
        m = np.asarray(msk)
        stats = dict(magenta=round(magenta, 5), removed=round(float((m == 100).mean()), 4),
                     filled=round(float((m == 200).mean()), 5),
                     flat=round(float((np.asarray(col.convert("L").resize((128, 128))).std() < 12)), 0))
        for d, im in (("color", col), ("height", hgt), ("mask", msk)):
            im.save(OUT / d / f"{name}.png")
        meta.append(dict(name=name, lat=lat, lon=lon, up_m=up, x=x, y=y, w=F, h=F, tests=why, **stats))
        t = col.resize((384, 384), Image.LANCZOS)
        ImageDraw.Draw(t).rectangle((0, 0, 384, 18), fill=(0, 0, 0))
        ImageDraw.Draw(t).text((4, 3), name, fill=(255, 255, 255))
        thumbs.append(t)
        print(f"{name:22s} px({x},{y})  magenta {magenta * 100:.3f}%  aircraft-removed {stats['removed'] * 100:.1f}%  {why}")
    sheet = Image.new("RGB", (6 * 384, 2 * 384))
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % 6) * 384, (i // 6) * 384))
    sheet.save(OUT.parent / "sheet.jpg", quality=88)
    (OUT.parent / "frames.json").write_text(json.dumps(meta, indent=1))
    print("wrote", OUT.parent / "sheet.jpg")


if __name__ == "__main__":
    main()
