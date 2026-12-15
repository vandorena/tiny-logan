"""An "unfinished painting" border around a finished map: gouache -> loose wash -> pencil underdrawing -> paper.

    PYTHONPATH=. uv run --with numpy python -m pipeline.post.border manifest <place>   # coarse render plan
    node pipeline/render/render.mjs data/render/<place>_border/manifest.json           # local, ~10 s a shot
    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with opencv-python-headless \
      python -m pipeline.post.border compose <place>                     # -> data/sample/<place>_border/tiles
    TL_BASE=data/sample/<place>_border ... python -m pipeline.sample.full_dzi data/sample/<place>_border/tiles \
      data/preview/dev/<page> && python -m pipeline.post.border page <place>   # -> /dev/<page>/
<place>: brown or boston (PLACES).

Everything is local and cheap: the border comes from a COARSE render (SCALE x the map's m/px, same camera origin
and angle, so its pixels line up with the map's exactly: map px = SCALE * coarse px) and plain image filters.
- wash:   (PLACES wash=True; off = the painting fades straight into the pencil) the coarse render colour-matched to the painting (Lab mean/std), then cv2.stylization (flat, painterly)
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

SHOT = 2048
PAPER = np.array([243, 237, 225], np.float32)  # warm off-white
# per place: the gouache map (4096 px tiles t_<ty>_<tx>.png, edge tiles smaller), the render it was made from (for
# the camera), the map canvas (x0, y0, w, h) in map px, SCALE (coarse render = SCALE x the map's m/px), BORDER (map
# px of border on every side), F (every fade distance x F), the dev page, and render options for the coarse render
PLACES = {
    "brown": dict(tiles="data/sample/brown_n/tiles", render="data/render/providence_n/manifest.json",
                  canvas=(-4096, -4096, 8192, 8192), scale=4, border=4096, f=1, page="brown-border", opts=None,
                  wash=False),
    "boston": dict(tiles="data/sample/north/tiles_tone", render="data/render/main/manifest.json",
                   canvas=(-24576, -24576, 47104, 43008), scale=8, border=8192, f=2, page="boston-border",
                   opts={"seaLevel": -28.4}, wash=True),
}
# fades at F = 1, in map px of signed distance from the map's edge (negative = inside), before the noise
G_IN, G_OUT = -1500, -150      # gouache 1 -> 0 (inside the map)
W_IN, W_OUT = 500, 1900        # wash 1 -> pencil
P_IN, P_OUT = 2300, 3700       # pencil 1 -> paper
NOISE_PX = 450


def use(place):
    global NAME, P, MAP_TILES, MAP_RENDER, MAP_X0, MAP_Y0, MAP_W, MAP_H, SCALE, BORDER, F, REN, OUT, PAGE
    P = PLACES[place]
    NAME = f"{place}_border"
    MAP_TILES, MAP_RENDER = Path(P["tiles"]), Path(P["render"])
    MAP_X0, MAP_Y0, MAP_W, MAP_H = P["canvas"]
    SCALE, BORDER, F = P["scale"], P["border"], P["f"]
    REN, OUT, PAGE = Path("data/render") / NAME, Path("data/sample") / NAME, Path("data/preview/dev") / P["page"]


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
    m = dict(camera=camera_spec(cam), probes=probes(cam), shots=shots)
    if P["opts"]:
        m["render_opts"] = P["opts"]
    (REN / "manifest.json").write_text(json.dumps(dict(kind="single", manifests=[m]), indent=1))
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
    cw, ch = -(-(MAP_W + 2 * BORDER) // SCALE), -(-(MAP_H + 2 * BORDER) // SCALE)
    # coarse mosaic (magenta = no geometry -> inpainted)
    ren = np.zeros((ch, cw, 3), np.uint8)
    for s in man["shots"]:
        if not res.get(s["id"], {}).get("ok"):
            continue
        im = np.asarray(Image.open(REN / "color" / f"{s['id']}.png").convert("RGB"))
        x, y = s["x"] - cx0, s["y"] - cy0
        hh, ww = max(0, min(SHOT, ch - y)), max(0, min(SHOT, cw - x))
        ren[y:y + hh, x:x + ww] = im[:hh, :ww]
    hole = ((ren[..., 0] > 250) & (ren[..., 1] < 5) & (ren[..., 2] > 250)) | (ren.max(2) == 0)
    if hole.any():
        ren = cv2.inpaint(ren, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    print(f"coarse render {cw} x {ch}, {hole.mean() * 100:.2f}% holes filled")

    # the painting at coarse scale (for colour matching), placed on the coarse canvas
    gou = np.zeros((-(-MAP_H // SCALE), -(-MAP_W // SCALE), 3), np.uint8)
    for p in sorted(MAP_TILES.glob("t_*.png")):
        ty, tx = (int(v) for v in p.stem[2:].split("_"))
        t = Image.open(p).convert("RGB")
        t = t.resize((-(-t.width // SCALE), -(-t.height // SCALE)), Image.LANCZOS)
        gou[ty * 4096 // SCALE:ty * 4096 // SCALE + t.height, tx * 4096 // SCALE:tx * 4096 // SCALE + t.width] = np.asarray(t)
    bx, by = BORDER // SCALE, BORDER // SCALE

    wash = None
    if P["wash"]:  # wash=False: the painting goes straight to the pencil drawing
        # wash: render colour-matched to the painting in Lab, LOCALLY: the correction is (painting - render) blurred
        # over a neighbourhood inside the map, spread outward from the map's edge. One global shift made Boston's land
        # teal (its painting is mostly sea); this way the wash next to the painting takes the colour of the painting
        # right there. Computed at 1/8 of the coarse canvas, then upsampled (it is smooth anyway).
        lab = cv2.cvtColor(ren, cv2.COLOR_RGB2LAB).astype(np.float32)
        gh, gw_ = gou.shape[:2]
        gl = np.zeros_like(lab)
        gl[by:by + gh, bx:bx + gw_] = cv2.cvtColor(gou, cv2.COLOR_RGB2LAB)
        inmap = np.zeros(lab.shape[:2], np.float32)
        inmap[by:by + gh, bx:bx + gw_] = 1
        small = (lab.shape[1] // 8, lab.shape[0] // 8)
        m8 = cv2.resize(inmap, small, interpolation=cv2.INTER_AREA)
        m8 = (m8 > 0.99).astype(np.float32)                       # whole cells inside the map only
        d8 = (cv2.resize(gl, small, interpolation=cv2.INTER_AREA) - cv2.resize(lab, small, interpolation=cv2.INTER_AREA)) * m8[..., None]
        loc = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
        near = loc(d8, 6) / np.maximum(loc(m8, 6), 1e-3)[..., None]          # ~50 coarse px neighbourhood (inside)
        far = loc(d8, 40) / np.maximum(loc(m8, 40), 1e-3)[..., None]          # spread far beyond the edge
        wn = np.clip(loc(m8, 6) * 2, 0, 1)[..., None]
        corr = wn * near + (1 - wn) * far
        corr = cv2.resize(corr, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_CUBIC)
        lab = lab + corr
        del gl, corr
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
    sd = sd + NOISE_PX * F * fbm((ch, cw), 7, [256, 96, 32])
    grain = (fbm((ch, cw), 11, [6, 2]) * 4)[..., None]
    a = (1 - smooth(W_IN * F, W_OUT * F, sd))[..., None] if P["wash"] else 0  # wash vs pencil
    b = (1 - smooth(P_IN * F, P_OUT * F, sd))[..., None]           # drawing vs bare paper
    border = (a * wash if P["wash"] else 0) + (1 - a) * (b * pencil + (1 - b) * PAPER) + grain
    gw = 1 - smooth(G_IN * F, G_OUT * F, sd)                       # gouache weight (inside the map only)
    gw[(px < 0) | (py < 0) | (px >= MAP_W) | (py >= MAP_H)] = 0
    print("masks done")

    # full-res tiles: upsample the border and the gouache weight, blend the painting in
    tiles = OUT / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    W, H = MAP_W + 2 * BORDER, MAP_H + 2 * BORDER
    T, CT = 4096, 4096 // SCALE
    assert BORDER % T == 0, "map tiles must line up with output tiles"
    big_border = np.clip(border, 0, 255).astype(np.float32)
    del border, wash, pencil, ren
    for ty in range(-(-H // T)):
        for tx in range(-(-W // T)):
            tw, th = min(T, W - tx * T), min(T, H - ty * T)
            sl = (slice(ty * CT, ty * CT + -(-th // SCALE)), slice(tx * CT, tx * CT + -(-tw // SCALE)))
            bd = cv2.resize(big_border[sl], (big_border[sl].shape[1] * SCALE, big_border[sl].shape[0] * SCALE),
                            interpolation=cv2.INTER_CUBIC)[:th, :tw]
            out = bd
            mp = MAP_TILES / f"t_{(ty * T - BORDER) // T:02d}_{(tx * T - BORDER) // T:02d}.png"
            if ty * T >= BORDER and tx * T >= BORDER and mp.exists() and gw[sl].max() > 0:
                gt = np.zeros((th, tw, 3), np.float32)
                m = np.asarray(Image.open(mp).convert("RGB"), np.float32)[:th, :tw]
                gt[:m.shape[0], :m.shape[1]] = m
                wt = cv2.resize(gw[sl], (gw[sl].shape[1] * SCALE, gw[sl].shape[0] * SCALE),
                                interpolation=cv2.INTER_LINEAR)[:th, :tw, None]
                out = gt * wt + bd * (1 - wt)
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(tiles / f"t_{ty:02d}_{tx:02d}.png")
        print(f"tile row {ty + 1}/{-(-H // T)}")
    (OUT / "blocks.json").write_text(json.dumps(dict(canvas=dict(x0=MAP_X0 - BORDER, y0=MAP_Y0 - BORDER, w=W, h=H), blocks=[])))
    print(f"-> {tiles} ({W} x {H}); then: TL_BASE={OUT} python -m pipeline.sample.full_dzi {tiles} {PAGE}; "
          f"python -m pipeline.post.border page")


def page():
    """A bare viewer on paper: no buttons, the page background is the paper colour so panning past the edge blends."""
    bg = "#%02x%02x%02x" % tuple(int(v) for v in PAPER)
    (PAGE / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{P["page"].replace("-", " ").title()}</title>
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
    use(sys.argv[2] if len(sys.argv) > 2 else "brown")
    {"manifest": manifest, "compose": compose, "page": page}[sys.argv[1]]()
