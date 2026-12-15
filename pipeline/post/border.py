"""An "unfinished drawing" border around a finished map: the painting, untouched, then a pencil drawing, then paper.

    PYTHONPATH=. uv run --with numpy python -m pipeline.post.border manifest <place>   # coarse render plan
    node pipeline/render/render.mjs data/render/<place>_border/manifest.json           # local, ~10 s a shot
    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with opencv-python-headless \
      python -m pipeline.post.border compose <place>                     # -> data/sample/<place>_border/tiles
    TL_BASE=data/sample/<place>_border ... python -m pipeline.sample.full_dzi data/sample/<place>_border/tiles \
      data/preview/dev/<page> && python -m pipeline.post.border page <place>   # -> /dev/<page>/
<place>: brown or boston (PLACES).

Everything is local and cheap: the border comes from a COARSE render (SCALE x the map's m/px, same camera origin
and angle, so its pixels line up with the map's exactly: map px = SCALE * coarse px) and plain image filters.
- the painting is pasted untouched: nothing is drawn over, faded or blended into a generated pixel
- outside it: pencil only. Difference-of-Gaussians lines from the coarse render, upscaled and re-sharpened into
  crisp strokes on warm paper with a faint grain; no colour and no tone fill (both came out as blur at this scale)
- the drawing fades to bare paper; the fade's edge is irregular (noise ramped in from 0 at the map's edge)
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
                  canvas=(-4096, -4096, 8192, 8192), scale=4, border=4096, f=1, page="brown-border", opts=None),
    "boston": dict(tiles="data/sample/north/tiles_tone", render="data/render/main/manifest.json",
                   canvas=(-24576, -24576, 47104, 43008), scale=8, border=8192, f=2, page="boston-border",
                   opts={"seaLevel": -28.4}),
}
# fades at F = 1, in map px of signed distance OUTSIDE the map's edge. The painting itself is never faded, drawn
# over or blended: every generated pixel is pasted as generated.
LINE_LO, LINE_HI = 0.10, 0.35  # upscaled line strength -> stroke: below LO is paper, above HI is full graphite
RAMP_PX = 700                  # the edge noise grows from 0 at the map's edge to full over this distance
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

    # one signed distance (map px) from the map's edge, at coarse resolution. The noise that makes the outer edge
    # irregular is ramped in from 0 at the map's edge, so the drawing meets the painting along the whole edge.
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    px, py = (xx + 0.5) * SCALE - BORDER, (yy + 0.5) * SCALE - BORDER   # map px, map at [0, MAP_W)
    hx, hy = MAP_W / 2, MAP_H / 2
    qx, qy = np.abs(px - hx) - hx, np.abs(py - hy) - hy
    sd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    sd = sd + NOISE_PX * F * fbm((ch, cw), 7, [256, 96, 32]) * np.clip(sd / (RAMP_PX * F), 0, 1)
    del yy, xx, qx, qy, px, py

    # pencil: DoG lines only (no tone fill, no colour: anything smooth from the coarse render reads as blur)
    g = cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = cv2.bilateralFilter(g, 7, 0.1, 5)
    dog = cv2.GaussianBlur(g, (0, 0), 0.9) - cv2.GaussianBlur(g, (0, 0), 1.8)
    line = np.clip(-dog * 14, 0, 1).astype(np.float32)
    b = (1 - smooth(P_IN * F, P_OUT * F, sd)).astype(np.float32)   # drawing -> bare paper
    grain = (fbm((ch, cw), 11, [6, 2]) * 4).astype(np.float32)
    del g, dog, sd, ren
    print("pencil done")

    # full-res tiles: the lines are upsampled and then re-sharpened (a steep curve turns the soft upscaled ramp
    # into a crisp stroke), drawn on paper; the painting is pasted over its own area untouched
    tiles = OUT / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    W, H = MAP_W + 2 * BORDER, MAP_H + 2 * BORDER
    T, CT = 4096, 4096 // SCALE
    assert BORDER % T == 0, "map tiles must line up with output tiles"
    lead = np.array([70, 68, 66], np.float32)

    def up(a, sl, th, tw, interp):
        a = a[sl]
        return cv2.resize(a, (a.shape[1] * SCALE, a.shape[0] * SCALE), interpolation=interp)[:th, :tw]

    for ty in range(-(-H // T)):
        for tx in range(-(-W // T)):
            tw, th = min(T, W - tx * T), min(T, H - ty * T)
            sl = (slice(ty * CT, ty * CT + -(-th // SCALE)), slice(tx * CT, tx * CT + -(-tw // SCALE)))
            gr = smooth(LINE_LO, LINE_HI, up(line, sl, th, tw, cv2.INTER_CUBIC)) * 0.85 * up(b, sl, th, tw, cv2.INTER_LINEAR)
            gr = gr[..., None]
            out = np.clip(PAPER * (1 - gr) + lead * gr + up(grain, sl, th, tw, cv2.INTER_LINEAR)[..., None], 0, 255)
            out = out.astype(np.uint8)
            mp = MAP_TILES / f"t_{(ty * T - BORDER) // T:02d}_{(tx * T - BORDER) // T:02d}.png"
            if ty * T >= BORDER and tx * T >= BORDER and mp.exists():
                # every generated pixel exactly as generated: pasted, never blended or drawn over
                m = np.asarray(Image.open(mp).convert("RGB"))
                out[:m.shape[0], :m.shape[1]] = m[:th, :tw]
            Image.fromarray(out).save(tiles / f"t_{ty:02d}_{tx:02d}.png")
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
