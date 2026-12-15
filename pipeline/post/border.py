"""An "unfinished painting" border around a finished map: gouache -> loose wash -> pencil underdrawing -> paper.

    PYTHONPATH=. uv run --with numpy python -m pipeline.post.border manifest      # coarse ring render plan
    node pipeline/render/render.mjs data/render/brown_border/manifest.json        # local, ~10 s a shot
    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with opencv-python-headless \
      python -m pipeline.post.border compose                                      # -> data/sample/brown_border/tiles
    TL_BASE=data/sample/brown_border ... python -m pipeline.sample.full_dzi data/sample/brown_border/tiles \
      data/preview/dev/brown-border && python -m pipeline.post.border page        # -> /dev/brown-border/

Everything is local and cheap: the border comes from a COARSE render (SCALE x the map's m/px, same camera origin
and angle, so its pixels line up with the map's exactly: map px = SCALE * coarse px) and plain image filters.
- wash:   the coarse render colour-matched to the painting (Lab mean/std), then cv2.stylization (flat, painterly)
- pencil: difference-of-Gaussians lines from the coarse render, grey graphite on paper
- paper:  warm off-white with a faint grain
One noisy signed distance from the map's edge drives every fade, so the boundary is irregular, not a rectangle;
the gouache fades out INSIDE the map (it doesn't exist outside), the rest fades out beyond it.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

NAME = "brown_border"
MAP_TILES = Path("data/sample/brown_n/tiles")        # the gouache map, 4096 px tiles t_<ty>_<tx>.png
MAP_RENDER = Path("data/render/providence_n/manifest.json")
MAP_X0, MAP_Y0, MAP_W, MAP_H = -4096, -4096, 8192, 8192  # map canvas px
SCALE = 4            # coarse render: 0.92 m/px
BORDER = 4096        # map px of border on every side
SHOT = 2048
REN = Path("data/render") / NAME
OUT = Path("data/sample") / NAME
PAGE = Path("data/preview/dev/brown-border")
PAPER = np.array([243, 237, 225], np.float32)  # warm off-white
# fades, in map px of signed distance from the map's edge (negative = inside), before the noise
G_IN, G_OUT = -1500, -150      # gouache 1 -> 0 (inside the map)
W_IN, W_OUT = 500, 1900        # wash 1 -> pencil
P_IN, P_OUT = 2300, 3700       # pencil 1 -> paper
NOISE_PX = 450


def manifest():
    from pipeline.geo import Camera
    from pipeline.render.shots import camera_spec, probes

    m = json.loads(MAP_RENDER.read_text())["manifests"][0]["camera"]
    cam = Camera(origin=tuple(m["origin"]), heading_deg=m["heading_deg"], tilt_deg=m["tilt_deg"],
                 m_per_px=m["m_per_px"] * SCALE)
    x0, y0 = (MAP_X0 - BORDER) // SCALE, (MAP_Y0 - BORDER) // SCALE
    w, h = (MAP_W + 2 * BORDER) // SCALE, (MAP_H + 2 * BORDER) // SCALE
    shots = [dict(id=f"b_{i}_{j}", x=x0 + i * SHOT, y=y0 + j * SHOT, w=SHOT, h=SHOT)
             for j in range(-(-h // SHOT)) for i in range(-(-w // SHOT))]
    REN.mkdir(parents=True, exist_ok=True)
    (REN / "manifest.json").write_text(json.dumps(dict(kind="single", manifests=[dict(
        camera=camera_spec(cam), probes=probes(cam), shots=shots)]), indent=1))
    print(f"{len(shots)} shots at {cam.m_per_px:.2f} m/px covering {w} x {h} coarse px -> {REN / 'manifest.json'}")


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fbm(shape, seed, scales):
    """Smooth value noise in [-1, 1]: sum of upsampled random grids."""
    import cv2

    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for s in scales:
        g = rng.standard_normal((max(2, shape[0] // s + 2), max(2, shape[1] // s + 2))).astype(np.float32)
        out += amp * cv2.resize(g, (shape[1] + 2 * s, shape[0] + 2 * s), interpolation=cv2.INTER_CUBIC)[s:s + shape[0], s:s + shape[1]]
        tot += amp
        amp *= 0.5
    return np.clip(out / tot / 0.8, -1, 1)


def compose():
    import cv2
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    man = json.loads((REN / "manifest.json").read_text())["manifests"][0]
    res = json.loads((REN / "results.json").read_text())
    cx0, cy0 = min(s["x"] for s in man["shots"]), min(s["y"] for s in man["shots"])
    cw, ch = (MAP_W + 2 * BORDER) // SCALE, (MAP_H + 2 * BORDER) // SCALE
    # coarse mosaic (magenta = no geometry -> inpainted)
    ren = np.zeros((ch, cw, 3), np.uint8)
    for s in man["shots"]:
        if not res.get(s["id"], {}).get("ok"):
            continue
        im = np.asarray(Image.open(REN / "color" / f"{s['id']}.png").convert("RGB"))
        x, y = s["x"] - cx0, s["y"] - cy0
        ren[y:y + SHOT, x:x + SHOT] = im[:max(0, min(SHOT, ch - y)), :max(0, min(SHOT, cw - x))]
    hole = ((ren[..., 0] > 250) & (ren[..., 1] < 5) & (ren[..., 2] > 250)) | (ren.max(2) == 0)
    if hole.any():
        ren = cv2.inpaint(ren, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    print(f"coarse render {cw} x {ch}, {hole.mean() * 100:.2f}% holes filled")

    # the painting at coarse scale (for colour matching), placed on the coarse canvas
    gou = np.zeros((MAP_H // SCALE, MAP_W // SCALE, 3), np.uint8)
    for p in sorted(MAP_TILES.glob("t_*.png")):
        ty, tx = (int(v) for v in p.stem[2:].split("_"))
        t = Image.open(p).convert("RGB")
        t = t.resize((t.width // SCALE, t.height // SCALE), Image.LANCZOS)
        gou[ty * 4096 // SCALE:ty * 4096 // SCALE + t.height, tx * 4096 // SCALE:tx * 4096 // SCALE + t.width] = np.asarray(t)
    bx, by = BORDER // SCALE, BORDER // SCALE

    # wash: render colour-matched to the painting in Lab, then flattened
    lab = cv2.cvtColor(ren, cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = lab[by:by + gou.shape[0], bx:bx + gou.shape[1]].reshape(-1, 3)
    glab = cv2.cvtColor(gou, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    # lightness: full mean/std match; colour: shift the mean, never stretch it (stretching made the sea purple)
    k = np.array([glab.std(0)[0] / (inside.std(0)[0] + 1e-3), *np.minimum(glab.std(0)[1:] / (inside.std(0)[1:] + 1e-3), 1)])
    lab = (lab - inside.mean(0)) * k + glab.mean(0)
    matched = np.clip(lab, 0, 255).astype(np.uint8)
    flat = cv2.cvtColor(cv2.stylization(cv2.cvtColor(matched, cv2.COLOR_LAB2RGB), sigma_s=40, sigma_r=0.35),
                        cv2.COLOR_RGB2LAB).astype(np.float32)
    # stylization crushes dense trees to near black: keep its flat shapes, take lightness and colour back from a
    # softened copy of the matched render
    soft = cv2.GaussianBlur(matched, (0, 0), 1.5).astype(np.float32)
    wash = np.dstack([0.35 * flat[..., 0] + 0.65 * soft[..., 0], 0.5 * flat[..., 1:] + 0.5 * soft[..., 1:]])
    wash[..., 0] = wash[..., 0] * 0.85 + 255 * 0.15          # lift the darks, as if thinned on paper
    wash = cv2.cvtColor(np.clip(wash, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    grey = wash.mean(2, keepdims=True)
    wash = grey + (wash - grey) * 0.85
    print("wash done")

    # pencil: DoG lines on paper
    g = cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = cv2.bilateralFilter(g, 7, 0.1, 5)
    dog = cv2.GaussianBlur(g, (0, 0), 0.9) - cv2.GaussianBlur(g, (0, 0), 1.8)
    line = np.clip(-dog * 14, 0, 1) ** 0.8                  # dark side of edges = graphite
    shade = np.clip(1 - g, 0, 1) * 0.18                      # faint hatching-like tone
    graphite = np.clip(line + shade, 0, 0.85)[..., None]
    pencil = PAPER * (1 - graphite) + np.array([78, 76, 74], np.float32) * graphite
    print("pencil done")

    # one noisy signed distance (map px) from the map's edge, at coarse resolution
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    px, py = (xx + 0.5) * SCALE - BORDER, (yy + 0.5) * SCALE - BORDER   # map px, map at [0, MAP_W)
    hx, hy = MAP_W / 2, MAP_H / 2
    qx, qy = np.abs(px - hx) - hx, np.abs(py - hy) - hy
    sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    sd = sd + NOISE_PX * fbm((ch, cw), 7, [256, 96, 32])
    grain = (fbm((ch, cw), 11, [6, 2]) * 4)[..., None]
    a = (1 - smooth(W_IN, W_OUT, sd))[..., None]           # wash vs pencil
    b = (1 - smooth(P_IN, P_OUT, sd))[..., None]           # drawing vs bare paper
    border = a * wash + (1 - a) * (b * pencil + (1 - b) * PAPER) + grain
    gw = 1 - smooth(G_IN, G_OUT, sd)                       # gouache weight (inside the map only)
    gw[(px < 0) | (py < 0) | (px >= MAP_W) | (py >= MAP_H)] = 0
    print("masks done")

    # full-res tiles: upsample the border and the gouache weight, blend the painting in
    tiles = OUT / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    W, H = MAP_W + 2 * BORDER, MAP_H + 2 * BORDER
    T, CT = 4096, 4096 // SCALE
    big_border = np.clip(border, 0, 255).astype(np.float32)
    for ty in range(H // T):
        for tx in range(W // T):
            sl = (slice(ty * CT, (ty + 1) * CT), slice(tx * CT, (tx + 1) * CT))
            bd = cv2.resize(big_border[sl], (T, T), interpolation=cv2.INTER_CUBIC)
            out = bd
            gx0, gy0 = tx * T - BORDER, ty * T - BORDER         # tile origin in map px
            if gx0 + T > 0 and gy0 + T > 0 and gx0 < MAP_W and gy0 < MAP_H and gw[sl].max() > 0:
                gt = np.zeros((T, T, 3), np.float32)
                for p in MAP_TILES.glob("t_*.png"):
                    mty, mtx = (int(v) for v in p.stem[2:].split("_"))
                    if (mtx * 4096, mty * 4096) == (gx0, gy0):
                        gt = np.asarray(Image.open(p).convert("RGB"), np.float32)
                wt = cv2.resize(gw[sl], (T, T), interpolation=cv2.INTER_LINEAR)[..., None]
                out = gt * wt + bd * (1 - wt)
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(tiles / f"t_{ty:02d}_{tx:02d}.png")
            print(f"tile {ty},{tx}")
    (OUT / "blocks.json").write_text(json.dumps(dict(canvas=dict(x0=MAP_X0 - BORDER, y0=MAP_Y0 - BORDER, w=W, h=H), blocks=[])))
    Image.fromarray(np.clip(border, 0, 255).astype(np.uint8)).resize((1024, 1024)).save(OUT / "preview.jpg", quality=85)
    print(f"-> {tiles} ({W} x {H}); then: TL_BASE={OUT} python -m pipeline.sample.full_dzi {tiles} {PAGE}; "
          f"python -m pipeline.post.border page")


def page():
    """A bare viewer on paper: no buttons, the page background is the paper colour so panning past the edge blends."""
    bg = "#%02x%02x%02x" % tuple(int(v) for v in PAPER)
    (PAGE / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Brown Border</title>
<style>
  html,body {{ margin:0; height:100%; background:{bg}; overflow:hidden; }}
  #v {{ position:absolute; inset:0; }}
</style></head><body>
<div id="v"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  OpenSeadragon({{ id: 'v', tileSources: 'sample.dzi?v={int((PAGE / "sample.dzi").stat().st_mtime)}',
    showNavigationControl: false, showNavigator: false, maxZoomPixelRatio: 4, visibilityRatio: 0.5, animationTime: 0.6 }});
</script></body></html>
""")
    print(f"-> {PAGE / 'index.html'}")


if __name__ == "__main__":
    {"manifest": manifest, "compose": compose, "page": page}[sys.argv[1]]()
