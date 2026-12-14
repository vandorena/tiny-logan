"""Clean the raw render before the teacher and sampler see it.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
        python -m pipeline.clean_render [--only ID,ID] [--debug] [--src=DIR --dst=DIR]

Reads data/render/main (never writes there), writes data/render/clean/{color,height,mask}/<id>.png.
  1. Aircraft and apron vehicles: pixels > 1.5 m above local ground whose ground footprint
     (pixel dropped by 3.77 px per metre of height) lands on OSM apron/taxiway/runway and not on an
     OSM building or jet bridge. Inpainted with surrounding tarmac; height set to ground.
  2. Magenta pinholes (no geometry): inpainted; height from nearest valid pixel.
A render with another camera origin (another place) gets step 2 only.
mask/<id>.png: 0 = untouched, 1 = aircraft/vehicle removed, 2 = hole filled (x100 for visibility).
"""

from __future__ import annotations

import hashlib
import shutil
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from pipeline.geo import Camera

SRC, DST = Path("data/render/main"), Path("data/render/clean")
for _a in sys.argv:  # --src=DIR --dst=DIR: clean another render (e.g. data/render/north -> data/render/north_clean)
    if _a.startswith("--src="):
        SRC = Path(_a[6:])
    if _a.startswith("--dst="):
        DST = Path(_a[6:])
SHOT, PAD = 2048, 384
GROUND_H = -24.5          # ENU up of Logan pavement (runway -24.4, Terminal C apron -24.9)
MIN_REL, MAX_REL = 1.8, 26.0
cam = Camera()
PXM = cam.px_per_m_height  # 3.77


# ---------- OSM -> pixel polygons ----------
def _ll(geom):
    return np.array([[p["lat"], p["lon"]] for p in geom])


def _enu(ll):
    from pipeline.geo import lla_to_ecef
    e = cam.ecef_to_enu(lla_to_ecef(ll[:, 0], ll[:, 1], np.full(len(ll), GROUND_H)))
    return e[:, :2]


def _to_px(poly):
    """ENU-plane shapely polygon (metres) -> list of pixel rings at ground height."""
    out = []
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty:
            continue
        rings = [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors]
        px = []
        for r in rings:
            up = np.full(len(r), GROUND_H)  # ENU up ~ ellipsoidal h at Logan (curvature < 0.1 m here)
            x, y, _ = cam.enu_to_px(np.c_[r, up])
            px.append(np.c_[x, y])
        out.append(px)
    return out


def load_osm():
    aero = json.loads(Path("data/osm/aeroway.json").read_text())["elements"]
    bld = json.loads(Path("data/osm/buildings_logan.json").read_text())["elements"]
    paved, keep, aerodrome = [], [], []
    widths = {"runway": 46.0, "taxiway": 23.0, "taxilane": 15.0, "stopway": 46.0}

    def ways(e):
        if e["type"] == "way" and "geometry" in e:
            yield "outer", e["geometry"]
        elif e["type"] == "relation":
            for m in e.get("members", []):
                if m.get("geometry"):
                    yield m.get("role", "outer"), m["geometry"]

    for e in aero:
        t = e.get("tags", {}).get("aeroway")
        if e["type"] == "relation":  # multipolygon: stitch open member ways into rings
            lines = {r: [LineString(np.round(_enu(_ll(g)), 3)) for role, g in ways(e) if role == r and len(g) > 1] for r in ("outer", "inner")}
            outer = unary_union(list(polygonize(lines["outer"])))
            inner = unary_union(list(polygonize(lines["inner"]))) if lines["inner"] else None
            poly = outer.difference(inner) if inner is not None else outer
            if t == "apron":
                paved.append(poly)
            continue
        for role, g in ways(e):
            xy = _enu(_ll(g))
            closed = len(xy) > 3 and np.allclose(xy[0], xy[-1])
            if t == "aerodrome" and closed:
                aerodrome.append(Polygon(xy))
            elif t == "apron" and closed and role == "outer":
                paved.append(Polygon(xy))
            elif t in widths:
                w = float(str(e["tags"].get("width", widths[t])).split()[0]) if t != "runway" else widths[t]
                if closed and t != "runway":
                    paved.append(Polygon(xy))
                else:
                    paved.append(LineString(xy).buffer(w / 2 + 3, cap_style="flat"))
            elif t == "jet_bridge":
                keep.append(LineString(xy).buffer(3.5))
    # roads: major classes, plus anything elevated (bridges, skywalks, elevated terminal roadways)
    major = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified",
             "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
    hw_path = Path("data/osm/highways_logan.json")
    for e in (json.loads(hw_path.read_text())["elements"] if hw_path.exists() else []):
        t = e.get("tags", {})
        elevated = t.get("bridge") not in (None, "no") or str(t.get("layer", "0")).lstrip("-").isdigit() and int(t.get("layer", "0")) > 0
        if (t.get("highway") in major or elevated) and len(e.get("geometry", [])) > 1:
            keep.append(LineString(_enu(_ll(e["geometry"]))).buffer(9.0 if t.get("highway") in major else 5.0))
    for e in bld:
        for role, g in ways(e):
            xy = _enu(_ll(g))
            if len(xy) > 3 and role == "outer":
                keep.append(Polygon(xy).buffer(2.0))
    paved = unary_union([p.buffer(0) for p in paved])
    keep = unary_union([p.buffer(0) for p in keep if p.is_valid or p.buffer(0).is_valid])
    return _to_px(paved), _to_px(keep), _to_px(unary_union(aerodrome))


def raster(polys, x0, y0, w, h):
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for rings in polys:
        for k, r in enumerate(rings):
            pts = [(float(a - x0), float(b - y0)) for a, b in r]
            if len(pts) > 2:
                d.polygon(pts, fill=0 if k else 1)
    return np.asarray(im, bool)


# ---------- frames ----------
def dec_height(a):
    a = a.astype(np.int64)
    h = ((a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]) / 100 - 200
    return np.where(a[..., 3] > 0, h, np.nan)


def enc_height(h):
    v = np.round((h + 200) * 100).astype(np.int64)
    return np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255, np.full_like(v, 255)], -1).astype(np.uint8)


def mosaic(sid, pos, pad):
    sx, sy = pos[sid]
    W = SHOT + 2 * pad
    col = np.zeros((W, W, 3), np.uint8)
    hgt = np.full((W, W), np.nan)
    have = np.zeros((W, W), bool)
    inv = {v: k for k, v in pos.items()}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            n = inv.get((sx + dx * SHOT, sy + dy * SHOT))
            if n is None:
                continue
            ox, oy = pad + dx * SHOT, pad + dy * SHOT
            a0, b0 = max(0, -ox), max(0, -oy)
            a1, b1 = min(SHOT, W - ox), min(SHOT, W - oy)
            if a1 <= a0 or b1 <= b0:
                continue
            c = np.asarray(Image.open(SRC / "color" / f"{n}.png").convert("RGB"))
            h = dec_height(np.asarray(Image.open(SRC / "height" / f"{n}.png").convert("RGBA")))
            sl = (slice(oy + b0, oy + b1), slice(ox + a0, ox + a1))
            col[sl] = c[b0:b1, a0:a1]
            hgt[sl] = h[b0:b1, a0:a1]
            have[sl] = True
    return col, hgt, have


_OSM = None


def _nblur(img, w, sigma):
    """Normalized (masked) Gaussian blur: average of img over pixels with weight w."""
    k = int(sigma * 3) * 2 + 1
    num = cv2.GaussianBlur(img * w[..., None] if img.ndim == 3 else img * w, (k, k), sigma)
    den = cv2.GaussianBlur(w, (k, k), sigma)
    den = np.maximum(den, 1e-4)
    return num / (den[..., None] if img.ndim == 3 else den)


def find_shadows(col, paved, removed, rel, lab, ids, keep):
    """Baked aircraft shadows. A shadow is the aircraft's own shape projected along the sun:
    ground point (x, y + rel*PXM) moved by rel * (sx, sy) px. One sun vector per shot (all shadows in a
    photo patch share it) is found by grid search for the darkest projected footprint; the predicted
    shadow is then removed only where pavement is really darker than its surroundings."""
    lum = cv2.cvtColor(col, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = lum.shape
    ok = (paved & ~removed & ~keep).astype(np.float32)
    small = cv2.resize(lum, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    okm = cv2.resize(ok, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(_nblur(small, okm, 6), (W, H), interpolation=cv2.INTER_LINEAR)
    ratio = lum / np.maximum(bg, 1.0)
    usable = paved & ~removed & ~keep
    pts = []  # (x, ground y, height) of object pixels, subsampled
    for i in ids:
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 300:
            continue
        sel = slice(None, None, max(1, len(ys) // 1500))
        ys, xs = ys[sel], xs[sel]
        h = np.clip(rel[ys, xs], 0, MAX_REL)
        pts.append((xs.astype(np.float32), ys + h * PXM, h))
    if not pts:
        return np.zeros_like(removed), ratio
    X = np.concatenate([p[0] for p in pts]); Y = np.concatenate([p[1] for p in pts]); Hh = np.concatenate([p[2] for p in pts])
    best, bs = (1e9, None), None
    for ang in np.deg2rad(np.arange(0, 360, 10)):
        for mag in (0.75, 1.25, 1.75, 2.5, 3.5, 4.5, 6.0, 8.0):
            px = np.round(X + Hh * mag * np.cos(ang)).astype(int); py = np.round(Y + Hh * mag * np.sin(ang)).astype(int)
            inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            px, py = px[inb], py[inb]
            u = usable[py, px]
            if u.sum() < 200:
                continue
            score = float(np.median(ratio[py[u], px[u]]))
            if score < best[0]:
                best = (score, (mag * np.cos(ang), mag * np.sin(ang)))
    if best[1] is None or best[0] > 0.93:  # no consistent shadow in this shot
        return np.zeros_like(removed), ratio
    sxv, syv = best[1]
    # predicted shadow from ALL object pixels (not subsampled), then closed into solid shapes
    pred = np.zeros_like(removed)
    ys, xs = np.nonzero(np.isin(lab, ids))
    h = np.clip(rel[ys, xs], 0, MAX_REL)
    py = np.round(ys + h * PXM + h * syv).astype(int); px = np.round(xs + h * sxv).astype(int)
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    pred[py[inb], px[inb]] = True
    pred = ndi.binary_closing(pred, iterations=3)
    pred = ndi.binary_dilation(pred, iterations=6)  # sun-vector error and soft penumbra
    dark = cv2.GaussianBlur(ratio, (0, 0), 2) < 0.94
    sh = ndi.binary_dilation(pred & dark & paved & ~keep, iterations=3) | (pred & ndi.binary_dilation(pred & dark, iterations=2) & paved & ~keep)
    # second pass: compact dark leftovers (thin tails / wingtips whose mesh height is too low) near the
    # predicted shadow. Size-capped so whole asphalt areas next to concrete never qualify.
    zone = ndi.binary_dilation(pred | removed, iterations=40)
    d2 = (cv2.GaussianBlur(ratio, (0, 0), 1.5) < 0.86) & paved & ~keep & ~sh & ~removed
    lab2, n2 = ndi.label(d2)
    if n2:
        i2 = np.arange(1, n2 + 1)
        area = ndi.sum(np.ones_like(lab2), lab2, i2)
        inz = ndi.mean(zone, lab2, i2)
        sh |= ndi.binary_dilation(np.isin(lab2, i2[(area >= 30) & (area <= 6000) & (inz > 0.8)]), iterations=3)
    return sh, ratio


def fill_tarmac(col, m, src=None):
    """Smooth local pavement colour + fine texture borrowed from nearby clean pavement.
    `src` limits where colour/texture may come from (pavement only, never terminals or jet bridges)."""
    c = col.astype(np.float32)
    srcm = ~m if src is None else (~m & src)
    w = srcm.astype(np.float32)
    base = _nblur(c, w, 12)
    far = _nblur(c, w, 40)
    base = np.where((cv2.GaussianBlur(w, (73, 73), 12) > 0.05)[..., None], base, far)
    hf = c - _nblur(c, w, 2.5)
    tex = np.zeros_like(c)
    todo = m.copy()
    H, W = m.shape
    for r in (24, 48, 96, 160, 256):
        for dy, dx in ((0, r), (0, -r), (r, 0), (-r, 0), (r, r), (-r, -r), (r, -r), (-r, r)):
            if not todo.any():
                break
            ys, xs = np.nonzero(todo)
            sy, sx = ys + dy, xs + dx
            inb = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
            ys, xs, sy, sx = ys[inb], xs[inb], sy[inb], sx[inb]
            good = srcm[sy, sx]
            tex[ys[good], xs[good]] = hf[sy[good], sx[good]]
            todo[ys[good], xs[good]] = False
    out = np.clip(base + 0.8 * tex, 0, 255)
    a = cv2.GaussianBlur(m.astype(np.float32), (7, 7), 1.5)[..., None]
    a = np.where(m[..., None], 1.0, a)
    return np.round(c * (1 - a) + out * a).astype(np.uint8)


def clean(args):
    sid, pos, airport = args
    global _OSM
    pad = PAD if airport else 0
    col, hgt, have = mosaic(sid, pos, pad)
    sx, sy = pos[sid]
    W = col.shape[0]
    magenta = (col[..., 0] == 255) & (col[..., 1] == 0) & (col[..., 2] == 255) & have
    holes = (magenta | (np.isnan(hgt) & have))
    # fill height holes with nearest valid value
    bad = np.isnan(hgt)
    if bad.any() and (~bad).any():
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
        hgt = hgt[tuple(idx)]
    remove = np.zeros_like(holes)
    fill_src = None
    stats = {"holes_px": int(holes[pad:pad + SHOT, pad:pad + SHOT].sum())}
    if airport:
        if _OSM is None:
            _OSM = load_osm()
        paved_poly, keep_poly, aero_poly = _OSM
        x0, y0 = sx - pad, sy - pad
        paved = raster(paved_poly, x0, y0, W, W)
        paved_osm = paved.copy()
        keep = ndi.binary_dilation(raster(keep_poly, x0, y0, W, W), iterations=8)
        # local ground: Logan is flat, so take a robust smooth average of the PAVEMENT height itself
        h32 = hgt.astype(np.float32)
        wpav = (paved_osm & have & ~holes).astype(np.float32)
        ground = _nblur(h32, wpav, 120) if wpav.sum() > 1000 else np.full_like(h32, np.nanmedian(h32))
        inl = wpav * (np.abs(h32 - ground) < 1.0)
        if inl.sum() > 1000:
            ground = _nblur(h32, inl, 120)
        rel = hgt - ground
        # unmapped aprons: grey, low-saturation pixels AT GROUND LEVEL inside the airport boundary
        # (ground-level only, so grey roofs/facades never count; closing bridges the gaps planes occlude)
        hsv = cv2.cvtColor(col, cv2.COLOR_RGB2HSV)
        grey = (hsv[..., 1] < 45) & (hsv[..., 2] > 60) & (np.abs(rel) < 0.8)
        grey = ndi.binary_closing(ndi.binary_opening(grey, iterations=3), iterations=30)
        paved |= raster(aero_poly, x0, y0, W, W) & grey & ~ndi.binary_dilation(raster(keep_poly, x0, y0, W, W), iterations=20)
        high = (rel > MIN_REL) & have & ~holes
        yy, xx = np.mgrid[0:W, 0:W]
        fy = np.clip(np.round(yy + np.clip(rel, 0, MAX_REL * 2) * PXM).astype(int), 0, W - 1)
        on_paved, on_keep = paved[fy, xx], keep[fy, xx]
        cand = high & ~on_keep
        # light masts / poles: anything taller than any airliner (>20 m) plus the thin pole below it is kept,
        # so an aircraft parked next to a mast is not rejected as one too-tall object
        thin = cand & ~ndi.binary_opening(cand, structure=np.ones((9, 9)))
        mast = ndi.binary_propagation(cand & (rel > 20.0), mask=thin | (cand & (rel > 20.0)))
        mast = ndi.binary_dilation(mast, iterations=2)
        cand &= ~mast
        lab, n = ndi.label(cand, structure=np.ones((3, 3)))
        if n:
            idx = np.arange(1, n + 1)
            area = ndi.sum(np.ones_like(lab), lab, idx)
            frac_paved = ndi.mean(on_paved, lab, idx)
            top = ndi.maximum(rel, lab, idx)
            ok = (area >= 40) & (area <= 120000) & (frac_paved >= 0.5) & (top <= MAX_REL)
            remove = np.isin(lab, idx[ok])
            remove = ndi.binary_dilation(remove, iterations=7) & have
            shadow, ratio = find_shadows(col, paved, remove, rel, lab, idx[ok], keep)
            stats.update(objects=int(ok.sum()), removed_px=int(remove[pad:pad + SHOT, pad:pad + SHOT].sum()),
                         shadow_px=int(shadow[pad:pad + SHOT, pad:pad + SHOT].sum()))
            hgt = np.where(remove, ground, hgt)
            remove |= shadow
            # ground-level pavement only, and never shadow-dark pixels (they would spread shadow colour into the hole)
            fill_src = paved & ~keep & (np.abs(rel) < 1.0) & ~ndi.binary_dilation(cv2.GaussianBlur(ratio, (0, 0), 3) < 0.88, iterations=4)
    small_holes = ndi.binary_dilation(holes, iterations=1) & have
    if small_holes.any():  # pinholes: classic inpaint is fine at 1-3 px
        bgr = cv2.inpaint(cv2.cvtColor(col, cv2.COLOR_RGB2BGR), small_holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        col = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if remove.any():
        col = fill_tarmac(col, remove & have, fill_src)
    crop = (slice(pad, pad + SHOT), slice(pad, pad + SHOT))
    m = np.zeros((SHOT, SHOT), np.uint8)
    m[holes[crop]] = 2
    m[remove[crop]] = 1
    out = {}
    for d, im in (("color", Image.fromarray(col[crop])), ("height", Image.fromarray(enc_height(hgt[crop]))),
                  ("mask", Image.fromarray(m * 100))):
        p = DST / d / f"{sid}.png"
        tmp = p.with_suffix(".png.tmp")
        im.save(tmp, format="PNG")
        out[f"{d}_sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(p)
    return sid, {"ok": True, **stats, **out, "airport": airport}


def main():
    man = json.loads((SRC / "manifest.json").read_text())["manifests"][0]
    shots = man["shots"]
    res = json.loads((SRC / "results.json").read_text())
    pos = {s["id"]: (s["x"], s["y"]) for s in shots if res.get(s["id"], {}).get("ok")}
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    # airport shots: any overlap with the paved polygons
    paved_poly, _, _ = load_osm()
    pts = np.concatenate([r for rings in paved_poly for r in rings])
    air = {sid for sid, (x, y) in pos.items()
           if ((pts[:, 0] >= x - PAD) & (pts[:, 0] < x + SHOT + PAD) & (pts[:, 1] >= y - PAD) & (pts[:, 1] < y + SHOT + PAD)).any()}
    if tuple(man["camera"]["origin"]) != Camera().origin:  # another place (e.g. Providence): Logan's OSM doesn't apply
        air = set()
    for d in ("color", "height", "mask"):
        (DST / d).mkdir(parents=True, exist_ok=True)
    ids = only or sorted(pos)
    print(f"{len(ids)} shots, {len(air & set(ids))} airport shots")
    out_path = DST / "results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for sid, r in ex.map(clean, [(i, pos, i in air) for i in ids]):
            results[sid] = r
            if r.get("objects") or r["holes_px"]:
                print(f"{sid}  objects={r.get('objects', 0):3d} removed={r.get('removed_px', 0):7d}px holes={r['holes_px']}")
    shutil.copy2(SRC / "manifest.json", DST / "manifest.json")  # same canvas, so preview/teacher tools work on clean/
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=1))
    tmp.replace(out_path)
    print("done:", sum(r.get("objects", 0) for r in results.values()), "objects removed,",
          sum(r["holes_px"] for r in results.values()), "hole px filled")


if __name__ == "__main__":
    main()
