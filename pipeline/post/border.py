"""An "unfinished drawing" border around a finished map: the painting, untouched, then the render in colour, then a
pencil drawing, then paper.

    PYTHONPATH=. uv run --with numpy python -m pipeline.post.border manifest <place>   # border render plan
    node pipeline/render/render.mjs data/render/<place>_border/manifest.json           # local, a few s a shot
    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with opencv-python-headless \
      --with shapely python -m pipeline.post.border compose <place>                  # -> data/sample/<place>_border/tiles
    TL_BASE=data/sample/<place>_border ... python -m pipeline.sample.full_dzi data/sample/<place>_border/tiles \
      data/preview/dev/<page> && python -m pipeline.post.border page <place>   # -> /dev/<page>/
<place>: brown or boston (PLACES).

Everything is local and free: one render of the border (same camera origin and angle as the map; SCALE x its m/px,
1 = the map's own resolution, so its pixels line up with the map's exactly) and plain image filters, tile by tile.
- the painting is pasted untouched: nothing is drawn over, faded or blended into a generated pixel
- right outside it: the render in colour, colour-matched to the painting (a smooth Lab offset: per neighbourhood
  inside the map, spread outward, plus the painting's own edge colour carried a short way out), so the colours run
  on from the painting. The render itself is never blurred.
- land colour lightens with distance (a plain gradient) and stops at a crisp ragged edge, never a soft cloudy
  fade; water (height-based mask) keeps the painted water's blue much further, so it is the one colour in the
  drawing. Under and beyond the colour, pencil lines (difference of Gaussians on the render, sharpened into
  strokes) take over, then the drawing fades to bare paper at an irregular edge (noise ramped in from 0 at the map's edge)
The smooth fields (colour offset, edge noise) live on a grid of LR map px and are interpolated per tile.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

SHOT = 2048
PAPER = np.array([243, 237, 225], np.float32)  # warm off-white
LEAD = np.array([70, 68, 66], np.float32)      # graphite
# per place: the gouache map (4096 px tiles t_<ty>_<tx>.png, edge tiles smaller), the render it was made from (its
# camera; with scale 1 its shots are reused for the map's own area), the map canvas (x0, y0, w, h) in map px, SCALE
# (border render = SCALE x the map's m/px), BORDER (map px on every side), F (every distance x F), the dev page,
# render options for the border render
PLACES = {
    "brown": dict(tiles="data/sample/brown_n/tiles", render="data/render/providence_n/manifest.json",
                  canvas=(-4096, -4096, 8192, 8192), scale=1, border=4096, f=1, page="brown-border", opts=None,
                  sea=-30.8, reuse=["data/render/providence_n"]),
    "boston": dict(tiles="data/sample/north/tiles_tone", render="data/render/main/manifest.json",
                   canvas=(-24576, -24576, 47104, 43008), scale=1, border=8192, f=2, page="boston-border",
                   opts={"seaLevel": -28.4}, sea=-28.4, reuse=["data/render/main", "data/render/north"],
                   flat_water=True),
}
# distances at F = 1, in map px OUTSIDE the map's edge
C_IN, C_OUT = 250, 1500        # colour lightens 1 -> C_LIGHT with distance (no noise: a plain gradient)
C_LIGHT = 0.6
C_CUT = 1300                   # ...then stops at a crisp, ragged edge (like paint running dry) this far out
C_SOFT = 6                     # half-width of that edge, map px
C_RAG = 300                    # how far the ragged edge wanders
W_CUT = 3000                   # water keeps its colour out to here (then the same crisp ragged edge): land goes to
                               # pencil, water stays the one colour
L_IN, L_OUT = 0, 1100          # pencil lines 0 -> 1
P_IN, P_OUT = 2300, 3700       # drawing 1 -> bare paper
EDGE_PX = 300                  # the painting's own edge colour carries this far before the matched offset takes over
RAMP_PX = 700                  # the edge noise grows from 0 at the map's edge to full over this distance
NOISE_PX = 450
LR = 32                        # map px per cell of the smooth fields
LINE_LO, LINE_HI = 0.10, 0.35  # DoG line strength -> stroke: below LO is paper, above HI is full graphite
T, PAD = 4096, 32              # output tile, filter margin
WQ0 = 4                        # map px per cell of the water map (x F)


def use(place):
    global NAME, P, MAP_TILES, MAP_RENDER, MAP_X0, MAP_Y0, MAP_W, MAP_H, SCALE, BORDER, F, REN, OUT, PAGE
    P = PLACES[place]
    NAME = f"{place}_border"
    MAP_TILES, MAP_RENDER = Path(P["tiles"]), Path(P["render"])
    MAP_X0, MAP_Y0, MAP_W, MAP_H = P["canvas"]
    SCALE, BORDER, F = P["scale"], P["border"], P["f"]
    REN, OUT, PAGE = Path("data/render") / NAME, Path("data/sample") / NAME, Path("data/preview/dev") / P["page"]


def manifest():
    """Shots on the render's own 2048 grid (ids <col>_<row> as shots.py). At scale 1 the map render's shots are the
    same shots: they are linked in and marked done, so only the border ring is rendered."""
    from pipeline.geo import Camera
    from pipeline.render.shots import camera_spec, probes

    src = json.loads(MAP_RENDER.read_text())["manifests"][0]
    m = src["camera"]
    cam = Camera(origin=tuple(m["origin"]), heading_deg=m["heading_deg"], tilt_deg=m["tilt_deg"],
                 m_per_px=m["m_per_px"] * SCALE)
    x0, y0 = (MAP_X0 - BORDER) // SCALE, (MAP_Y0 - BORDER) // SCALE
    x1, y1 = -(-(MAP_X0 + MAP_W + BORDER) // SCALE), -(-(MAP_Y0 + MAP_H + BORDER) // SCALE)
    shots = [dict(id=f"{c:+04d}_{r:+04d}", x=c * SHOT, y=r * SHOT, w=SHOT, h=SHOT)
             for r in range(y0 // SHOT, -(-y1 // SHOT)) for c in range(x0 // SHOT, -(-x1 // SHOT))]
    REN.mkdir(parents=True, exist_ok=True)
    man = dict(camera=camera_spec(cam), probes=probes(cam), shots=shots)
    if P["opts"]:
        man["render_opts"] = P["opts"]
    (REN / "manifest.json").write_text(json.dumps(dict(kind="single", manifests=[man]), indent=1))
    reused = 0
    rp = REN / "results.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    ids = {s["id"] for s in shots}
    for sdir in map(Path, P["reuse"] if SCALE == 1 else []):
        if json.loads((sdir / "manifest.json").read_text())["manifests"][0]["camera"] != camera_spec(cam):
            print(f"skip {sdir}: different camera")
            continue
        sres = json.loads((sdir / "results.json").read_text())
        for sid, r in sres.items():
            if sid in ids and r.get("ok"):
                for d in ("color", "height"):
                    (REN / d).mkdir(exist_ok=True)
                    dst = REN / d / f"{sid}.png"
                    if not dst.exists():
                        dst.symlink_to(os.path.relpath(sdir / d / f"{sid}.png", dst.parent))
                res[sid] = r
                reused += 1
    rp.write_text(json.dumps(res, indent=1))
    print(f"{len(shots)} shots at {cam.m_per_px:.2f} m/px ({reused} reused from {P['reuse']}) -> "
          f"{REN / 'manifest.json'}")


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
    shot_at = {(s["x"], s["y"]): s["id"] for s in man["shots"] if res.get(s["id"], {}).get("ok")}
    W, H = MAP_W + 2 * BORDER, MAP_H + 2 * BORDER
    OX, OY = MAP_X0 - BORDER, MAP_Y0 - BORDER   # output (0, 0) in map canvas px
    water = water_map(man, shot_at, W, H, OX, OY)
    WQ = WQ0 * F

    def render_rect(x, y, w, h):
        """RGB render and water mask (0/1 float) for output px [x, x+w) x [y, y+h) (may run off the canvas:
        missing = magenta, filled later)."""
        cx0, cy0 = (OX + x) // SCALE, (OY + y) // SCALE
        cx1, cy1 = -(-(OX + x + w) // SCALE), -(-(OY + y + h) // SCALE)
        out = np.full((cy1 - cy0, cx1 - cx0, 3), (255, 0, 255), np.uint8)
        for sy in range(cy0 // SHOT * SHOT, cy1, SHOT):
            for sx in range(cx0 // SHOT * SHOT, cx1, SHOT):
                sid = shot_at.get((sx, sy))
                if sid is None:
                    continue
                im = np.asarray(Image.open(REN / "color" / f"{sid}.png").convert("RGB"))
                ax0, ay0 = max(sx, cx0), max(sy, cy0)
                ax1, ay1 = min(sx + SHOT, cx1), min(sy + SHOT, cy1)
                out[ay0 - cy0:ay1 - cy0, ax0 - cx0:ax1 - cx0] = im[ay0 - sy:ay1 - sy, ax0 - sx:ax1 - sx]
        if SCALE > 1:
            out = cv2.resize(out, (out.shape[1] * SCALE, out.shape[0] * SCALE), interpolation=cv2.INTER_CUBIC)
        ox, oy = (OX + x) - cx0 * SCALE, (OY + y) - cy0 * SCALE
        out = out[oy:oy + h, ox:ox + w]
        hole = (out[..., 0] > 200) & (out[..., 1] < 60) & (out[..., 2] > 200)   # incl. antialiased edges
        if hole.any():
            out = cv2.inpaint(np.ascontiguousarray(out), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        # water: the coarse map sampled smoothly, then a narrow threshold (a crisp but not stair-stepped shoreline)
        mxp = ((np.arange(w, dtype=np.float32) + x + 0.5) / WQ - 0.5)[None, :].repeat(h, 0)
        myp = ((np.arange(h, dtype=np.float32) + y + 0.5) / WQ - 0.5)[:, None].repeat(w, 1)
        wat = cv2.remap(water, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out, smooth(0.35, 0.65, wat).astype(np.float32)

    # ---- smooth fields on the LR grid
    gw, gh = -(-W // LR), -(-H // LR)
    ren_lr = np.zeros((gh, gw, 3), np.float32)
    for (sx, sy), sid in shot_at.items():   # each shot -> its LR cells
        im = np.asarray(Image.open(REN / "color" / f"{sid}.png").convert("RGB"))
        n = SHOT * SCALE // LR
        small = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
        x, y = (sx * SCALE - OX) // LR, (sy * SCALE - OY) // LR
        xa, ya = max(x, 0), max(y, 0)
        xb, yb = min(x + n, gw), min(y + n, gh)
        if xb > xa and yb > ya:
            ren_lr[ya:yb, xa:xb] = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[ya - y:yb - y, xa - x:xb - x]
    mx, my, mw, mh = BORDER // LR, BORDER // LR, MAP_W // LR, MAP_H // LR
    gou_lr = np.zeros((mh, mw, 3), np.uint8)
    for p in sorted(MAP_TILES.glob("t_*.png")):
        ty, tx = (int(v) for v in p.stem[2:].split("_"))
        t = Image.open(p).convert("RGB")
        t = np.asarray(t.resize((t.width // LR, t.height // LR), Image.BOX))
        gou_lr[ty * T // LR:ty * T // LR + t.shape[0], tx * T // LR:tx * T // LR + t.shape[1]] = t
    gou_lr = cv2.cvtColor(gou_lr, cv2.COLOR_RGB2LAB).astype(np.float32)
    inmap = np.zeros((gh, gw), np.float32)
    inmap[my:my + mh, mx:mx + mw] = 1
    d = np.zeros_like(ren_lr)
    d[my:my + mh, mx:mx + mw] = gou_lr - ren_lr[my:my + mh, mx:mx + mw]
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    near = blur(d, 6) / np.maximum(blur(inmap, 6), 1e-3)[..., None]          # ~200 map px neighbourhood
    far = blur(d, 40) / np.maximum(blur(inmap, 40), 1e-3)[..., None]          # spread far beyond the edge
    wn = np.clip(blur(inmap, 6) * 2, 0, 1)[..., None]
    off = wn * near + (1 - wn) * far
    # the painting's own edge colour, carried a short way out: the leftover difference right at the edge, smoothed
    # along it, sampled at the nearest inside cell
    left = blur(gou_lr - (ren_lr + off)[my:my + mh, mx:mx + mw], 1.5)
    iy, ix = np.clip(np.arange(gh) - my, 0, mh - 1), np.clip(np.arange(gw) - mx, 0, mw - 1)
    cyy, cxx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    sd_lr = sdist((cxx + 0.5) * LR - BORDER, (cyy + 0.5) * LR - BORDER)
    e = np.exp(-np.maximum(sd_lr, 0) / (EDGE_PX * F))[..., None]
    off = off + e * left[iy][:, ix]
    # water's own offset: painting - render over WATER cells in the map only, spread out (so the border's water
    # is the painted water's blue, not an average with the land)
    wat_lr = cv2.resize(water, (gw, gh), interpolation=cv2.INTER_AREA)
    wm = (wat_lr > 0.95).astype(np.float32) * inmap
    dw = d * wm[..., None]
    if wm.sum() > 0:
        wnear = blur(dw, 6) / np.maximum(blur(wm, 6), 1e-3)[..., None]
        wfar = blur(dw, 60) / np.maximum(blur(wm, 60), 1e-3)[..., None]
        k = np.clip(blur(wm, 6) * 3, 0, 1)[..., None]
        woff = k * wnear + (1 - k) * wfar
        woff = woff + e * left[iy][:, ix]
    else:
        woff = off
    # flat water (flat_water places): one colour field, no render texture (the render's open sea changes colour shot
    # to shot). The painted water's own colour near the map, easing out to the painting's median water colour.
    wcol = None
    if P.get("flat_water") and wm.sum() > 0:
        gw_ = np.zeros_like(ren_lr)
        gw_[my:my + mh, mx:mx + mw] = gou_lr
        gw_ = gw_ * wm[..., None]
        # far colour: the painted water within ~1500 px of the map's edge (what the border water meets), so the
        # flat water does not drift to the whole map's average blue
        edge = (sd_lr[my:my + mh, mx:mx + mw] > -1500 * F / 2) & (wm[my:my + mh, mx:mx + mw] > 0)
        glob_ = np.median(gou_lr[edge if edge.any() else wm[my:my + mh, mx:mx + mw] > 0], axis=0)
        # normalized blurs that fall back to glob_ where the (truncated) kernel sees no water, instead of to 0
        nb = lambda s, eps: (blur(gw_, s) + eps * glob_) / (blur(wm, s) + eps)[..., None]
        wnear, wfar = nb(6, 1e-3), nb(40, 1e-2)
        k = np.clip(blur(wm, 6) * 3, 0, 1)[..., None]
        loc = k * wnear + (1 - k) * wfar
        t = np.exp(-np.maximum(sd_lr, 0) / (1500 * F))[..., None]
        wcol = (t * loc + (1 - t) * glob_).astype(np.float32)
    noise = fbm((gh, gw), 7, [32, 12, 4])
    rag = fbm((gh, gw), 9, [16, 4, 1])
    grain_seed = 11
    print(f"fields {gw} x {gh} cells of {LR} px")

    def field(a, x, y, w, h):
        """Bilinear sample of an LR field at output px [x, x+w) x [y, y+h)."""
        mxp = ((np.arange(w, dtype=np.float32) + x + 0.5) / LR - 0.5)[None, :].repeat(h, 0)
        myp = ((np.arange(h, dtype=np.float32) + y + 0.5) / LR - 0.5)[:, None].repeat(w, 1)
        return cv2.remap(a, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # ---- tiles
    tiles = OUT / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    assert BORDER % T == 0, "map tiles must line up with output tiles"
    rng = np.random.default_rng(grain_seed)
    nty, ntx = -(-H // T), -(-W // T)
    for ty in range(nty):
        for tx in range(ntx):
            x, y = tx * T, ty * T
            tw, th = min(T, W - x), min(T, H - y)
            mp = MAP_TILES / f"t_{(y - BORDER) // T:02d}_{(x - BORDER) // T:02d}.png"
            inside = x >= BORDER and y >= BORDER and mp.exists()
            m = np.asarray(Image.open(mp).convert("RGB")) if inside else None
            if inside and m.shape[0] >= th and m.shape[1] >= tw:
                out = m[:th, :tw]   # tile wholly inside the map: the painting, as generated
            else:
                ren, wat = render_rect(x - PAD, y - PAD, tw + 2 * PAD, th + 2 * PAD)
                # colour: the sharp render + the smooth colour offset (water's own offset on water)
                rect = (x - PAD, y - PAD, tw + 2 * PAD, th + 2 * PAD)
                o = field(off, *rect) * (1 - wat[..., None]) + field(woff, *rect) * wat[..., None]
                lab = cv2.cvtColor(ren, cv2.COLOR_RGB2LAB).astype(np.float32) + o
                col = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
                if wcol is not None:
                    wc = cv2.cvtColor(np.clip(field(wcol, *rect), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
                    col = col * (1 - wat[..., None]) + wc.astype(np.float32) * wat[..., None]
                wat = wat[PAD:PAD + th, PAD:PAD + tw]
                # pencil: DoG on the render, sharpened into strokes
                g = cv2.cvtColor(ren, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
                dog = cv2.GaussianBlur(g, (0, 0), 1.0 * SCALE ** 0.5) - cv2.GaussianBlur(g, (0, 0), 2.0 * SCALE ** 0.5)
                line = smooth(LINE_LO, LINE_HI, np.clip(-dog * 14, 0, 1))
                col, line = col[PAD:PAD + th, PAD:PAD + tw], line[PAD:PAD + th, PAD:PAD + tw]
                # distances
                xs = np.arange(x, x + tw, dtype=np.float32) - BORDER
                ys = np.arange(y, y + th, dtype=np.float32) - BORDER
                sd = sdist(xs[None, :], ys[:, None])
                sdn = sd + NOISE_PX * F * field(noise, x, y, tw, th) * np.clip(sd / (RAMP_PX * F), 0, 1)
                # colour: a plain lightening with distance, cut off at a crisp ragged edge (no soft cloudy fade)
                cut = sd - C_CUT * F + C_RAG * F * field(rag, x, y, tw, th)
                c_land = (1 - (1 - C_LIGHT) * smooth(C_IN * F, C_OUT * F, sd)) * (1 - smooth(-C_SOFT, C_SOFT, cut))
                # water: full colour, no lightening, out to W_CUT, then the same crisp ragged edge
                c_wat = 1 - smooth(-C_SOFT, C_SOFT, cut + (C_CUT - W_CUT) * F)
                c = (c_land * (1 - wat) + c_wat * wat)[..., None]
                lw = smooth(L_IN * F, L_OUT * F, sdn)
                b = (1 - smooth(P_IN * F, P_OUT * F, sdn))[..., None]
                gr = (line * lw * 0.85)[..., None]
                base = c * col + (1 - c) * PAPER
                drawn = base * (1 - gr) + LEAD * gr
                grain = cv2.resize(rng.standard_normal((th // 4 + 1, tw // 4 + 1)).astype(np.float32),
                                   (tw, th), interpolation=cv2.INTER_LINEAR)[..., None] * 2.5
                # coloured water is not faded to paper with the drawing: it has its own crisp edge
                bw = np.maximum(b, c * wat[..., None])
                out = np.clip(bw * drawn + (1 - bw) * PAPER + (1 - c) * grain, 0, 255).astype(np.uint8)
                if inside:
                    # every generated pixel exactly as generated: pasted, never blended or drawn over
                    out[:m.shape[0], :m.shape[1]] = m[:th, :tw]
            Image.fromarray(np.ascontiguousarray(out)).save(tiles / f"t_{ty:02d}_{tx:02d}.png")
        print(f"tile row {ty + 1}/{nty}")
    (OUT / "blocks.json").write_text(json.dumps(dict(canvas=dict(x0=OX, y0=OY, w=W, h=H), blocks=[])))
    print(f"-> {tiles} ({W} x {H}); then: TL_BASE={OUT} python -m pipeline.sample.full_dzi {tiles} {PAGE}; "
          f"python -m pipeline.post.border page <place>")


def water_map(man, shot_at, W, H, OX, OY):
    """One water mask for the whole output canvas, WQ map px per cell (float 0..1), from height alone: flat and at
    this place's sea level (curvature-corrected, as bakeoff.water_mask), with small bits dropped. Computed once over
    the whole canvas (per-shot masks left seams at the shot edges and missed glare-bright open water). Cached."""
    import cv2
    from PIL import Image
    from scipy import ndimage as ndi

    WQ = WQ0 * F
    cache = REN / f"water_{WQ}.npy"
    if cache.exists():
        return np.load(cache)
    from pipeline.clean_render import dec_height
    from pipeline.geo import Camera

    m = man["camera"]
    cam = Camera(origin=tuple(m["origin"]), heading_deg=m["heading_deg"], tilt_deg=m["tilt_deg"],
                 m_per_px=m["m_per_px"])
    gw, gh = -(-W // WQ), -(-H // WQ)
    he = np.full((gh, gw), np.nan, np.float32)
    rgb = np.zeros((gh, gw, 3), np.uint8)
    n = SHOT * SCALE // WQ
    yy, xx = np.mgrid[0:SHOT, 0:SHOT]
    for (sx, sy), sid in shot_at.items():
        h = dec_height(np.asarray(Image.open(REN / "height" / f"{sid}.png").convert("RGBA")))
        enu = cam.px_to_enu(sx + xx, sy + yy, np.nan_to_num(h, nan=P["sea"] - cam.origin[2]))
        e = (h + cam.origin[2] + (enu[..., 0] ** 2 + enu[..., 1] ** 2) / (2 * 6371000)).astype(np.float32)
        e = np.where(np.isnan(e), 1e4, e)   # no data = not water
        small = cv2.resize(e, (n, n), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(np.asarray(Image.open(REN / "color" / f"{sid}.png").convert("RGB")), (n, n),
                        interpolation=cv2.INTER_AREA)
        x, y = (sx * SCALE - OX) // WQ, (sy * SCALE - OY) // WQ
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + n, gw), min(y + n, gh)
        if xb > xa and yb > ya:
            he[ya:yb, xa:xb] = small[ya - y:yb - y, xa - x:xb - x]
            rgb[ya:yb, xa:xb] = cs[ya - y:yb - y, xa - x:xb - x]
    he = np.nan_to_num(he, nan=1e4)
    mean = ndi.uniform_filter(he, 5)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(he ** 2, 5) - mean ** 2, 0))
    # (Google's water surface sags a few m below sea level away from the shore: anything flat and low is water)
    w = (he > P["sea"] - 10) & (he < P["sea"] + 1.5) & (sd < 0.3)
    # far out the sea surface drifts well off sea level (and differs shot to shot): flat AND clearly blue also counts
    hsv = cv2.cvtColor(cv2.blur(rgb, (5, 5)), cv2.COLOR_RGB2HSV).astype(int)
    blue = (hsv[..., 0] >= 90) & (hsv[..., 0] <= 125) & (hsv[..., 1] > 50) & (hsv[..., 2] > 50)
    w |= blue & (sd < 0.5)
    w = ndi.binary_closing(ndi.binary_opening(w, iterations=2), iterations=3)
    lab, k = ndi.label(w)
    if k:
        sz = ndi.sum(np.ones_like(lab), lab, np.arange(1, k + 1))
        w = np.isin(lab, np.arange(1, k + 1)[sz >= 2000 / F ** 2])
    # fill small holes (boats, buoys, glitches in the mesh); real islands are bigger
    hl, k = ndi.label(~w)
    if k:
        sz = ndi.sum(np.ones_like(hl), hl, np.arange(1, k + 1))
        w |= np.isin(hl, np.arange(1, k + 1)[sz < 12000 / F ** 2])
    out = w.astype(np.float32)
    np.save(cache, out)
    print(f"water map {gw} x {gh}, {out.mean() * 100:.1f}% water")
    return out


def sdist(px, py):
    """Signed distance (map px) from the map's edge; negative inside. px, py in map px, map at [0, MAP_W) x [0, MAP_H)."""
    hx, hy = MAP_W / 2, MAP_H / 2
    qx, qy = np.abs(px - hx) - hx, np.abs(py - hy) - hy
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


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
