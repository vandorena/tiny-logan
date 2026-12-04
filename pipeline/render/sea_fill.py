"""Replace the flat purple-blue filler sea (no photo coverage) in the cleaned render with plausible photo water.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy python -m pipeline.render.sea_fill

Reads data/render/clean/color (never writes there) and data/render/main/hell32.npy; writes the changed shots to
data/render/seafill/color/<id>.png, the mask to data/render/seafill/mask32.npy and a 1/32 preview.

- Mask (32 px cells): colour close to the filler and almost no texture, big connected areas only, then grown
  GROW cells to take in the dark blue rim where the photo water fades into the filler.
- Colour: low-frequency field (1/32) filled into the mask from the real water around it (push-pull pyramid
  fill), so the tone continues from the coast.
- Texture: high-pass patches of real open photo water (far from land and from the filler), laid on a fixed
  canvas grid with raised-cosine overlaps, so every shot gets the same texture at its borders.
- Composite with a feathered mask; land and the rest of the water stay byte-identical.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SRC, DST = Path("data/render/clean"), Path("data/render/seafill")
SHOT, B = 2048, 32
FLAT = np.array([78, 98, 156], np.float32)  # filler colour (median of the open sea at 1/32)
GROW, FEATHER = 8, 4  # cells (32 px): rim taken in; feather of the composite
P, STEP, NPATCH, HP_SIGMA, SEED = 512, 384, 160, 40, 7
SEA_LEVEL = -28.4

shots = sorted(p.stem for p in (SRC / "color").glob("*.png"))
pos = {s: tuple(int(v) for v in s.split("_")) for s in shots}
SX0, SY0 = min(p[0] for p in pos.values()), min(p[1] for p in pos.values())
NX, NY = max(p[0] for p in pos.values()) - SX0 + 1, max(p[1] for p in pos.values()) - SY0 + 1
W, H = NX * SHOT, NY * SHOT


def shot_xy(s):
    sx, sy = pos[s]
    return (sx - SX0) * SHOT, (sy - SY0) * SHOT


def small(s):
    return np.asarray(Image.open(SRC / "color" / f"{s}.png").convert("RGB").resize((SHOT // B,) * 2, Image.BOX), np.float32)


def overview():
    out = np.zeros((H // B, W // B, 3), np.float32)
    have = np.zeros((H // B, W // B), bool)
    with ProcessPoolExecutor() as ex:
        for s, a in zip(shots, ex.map(small, shots)):
            x, y = shot_xy(s)
            out[y // B:(y + SHOT) // B, x // B:(x + SHOT) // B] = a
            have[y // B:(y + SHOT) // B, x // B:(x + SHOT) // B] = True
    return out, have


def flat_mask(ov):
    g = ov.mean(2)
    var = ndi.uniform_filter(g ** 2, 5) - ndi.uniform_filter(g, 5) ** 2
    m = (np.abs(ov - FLAT).sum(2) < 30) & (var < 12)
    m = ndi.binary_opening(m, iterations=2)
    lab, _ = ndi.label(m)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    m = ndi.binary_fill_holes(np.isin(lab, np.where(sz > 2000)[0]))
    return m


def push_pull(img, known):
    """Smooth fill of img where known is False, from the known values around it."""
    if min(known.shape) <= 2 or known.all():
        return np.where(known[..., None], img, img[known].mean(0) if known.any() else 0)
    h, w = known.shape
    k = known.astype(np.float32)
    ph, pw = h + h % 2, w + w % 2
    kp = np.pad(k, ((0, ph - h), (0, pw - w)))
    ip = np.pad(img * k[..., None], ((0, ph - h), (0, pw - w), (0, 0)))
    ks = kp.reshape(ph // 2, 2, pw // 2, 2).sum((1, 3))
    is_ = ip.reshape(ph // 2, 2, pw // 2, 2, 3).sum((1, 3))
    coarse = push_pull(is_ / np.maximum(ks, 1e-6)[..., None], ks > 0)
    up = ndi.zoom(coarse, (ph / coarse.shape[0], pw / coarse.shape[1], 1), order=1)[:h, :w]
    up = ndi.gaussian_filter(up, (1.5, 1.5, 0))
    return np.where(known[..., None], img, up)


def exemplar_sites(ov, flat, have):
    """Top-left canvas px of P x P patches of open photo water: at sea level, far from land and the filler."""
    he = np.load("data/render/main/hell32.npy")
    water = ((he < SEA_LEVEL + 0.6) | np.isnan(he)) & have & ~ndi.binary_dilation(flat, iterations=GROW + 6)
    water = ndi.binary_erosion(water, iterations=10)  # >= 320 px from land
    g = ov.mean(2)
    tex = ndi.uniform_filter(g ** 2, 9) - ndi.uniform_filter(g, 9) ** 2
    c = P // B
    sites = []
    for y in range(0, water.shape[0] - c, c // 2):
        for x in range(0, water.shape[1] - c, c // 2):
            if water[y:y + c, x:x + c].all() and tex[y:y + c, x:x + c].mean() < 40:
                sites.append((x * B, y * B))
    return sites


def crop(x0, y0, w, h):
    out = np.zeros((h, w, 3), np.float32)
    for s in shots:
        x, y = shot_xy(s)
        ix1, iy1, ix2, iy2 = max(x, x0), max(y, y0), min(x + SHOT, x0 + w), min(y + SHOT, y0 + h)
        if ix1 < ix2 and iy1 < iy2:
            a = np.asarray(Image.open(SRC / "color" / f"{s}.png").convert("RGB"), np.float32)
            out[iy1 - y0:iy2 - y0, ix1 - x0:ix2 - x0] = a[iy1 - y:iy2 - y, ix1 - x:ix2 - x]
    return out


def highpass(a):
    return a - ndi.gaussian_filter(a, (HP_SIGMA, HP_SIGMA, 0), mode="reflect")


def window():
    t = np.sin(np.linspace(0, np.pi, P, endpoint=False) + np.pi / P / 2) ** 2
    return np.outer(t, t)[..., None].astype(np.float32)


@lru_cache(maxsize=1)
def state():
    meta = json.loads((DST / "meta.json").read_text())
    pat = np.load(DST / "patches.npy")
    return meta, pat, np.load(DST / "low32.npy"), np.load(DST / "alpha32.npy")


def texture(x0, y0, w, h):
    """High-frequency water over canvas px (x0, y0, w, h) from the fixed patch grid."""
    meta, pat, _, _ = state()
    acc, wsum, win = np.zeros((h, w, 3), np.float32), np.zeros((h, w, 1), np.float32), window()
    for gy in range((y0 - P) // STEP, (y0 + h) // STEP + 1):
        for gx in range((x0 - P) // STEP, (x0 + w) // STEP + 1):
            px, py = gx * STEP, gy * STEP
            ix1, iy1, ix2, iy2 = max(px, x0), max(py, y0), min(px + P, x0 + w), min(py + P, y0 + h)
            if ix1 >= ix2 or iy1 >= iy2:
                continue
            r = np.random.default_rng([SEED, gx + 1000, gy + 1000])
            k, flip = r.integers(len(pat)), r.integers(2)
            p = pat[k].astype(np.float32)
            p = p[:, ::-1] if flip else p
            sl = (slice(iy1 - py, iy2 - py), slice(ix1 - px, ix2 - px))
            acc[iy1 - y0:iy2 - y0, ix1 - x0:ix2 - x0] += p[sl] * win[sl]
            wsum[iy1 - y0:iy2 - y0, ix1 - x0:ix2 - x0] += win[sl]
    return acc / np.maximum(wsum, 1e-6)


def upsample(a32, x0, y0, w, h):
    """Bilinear sample of a 1/32 canvas field at the pixel centres of (x0, y0, w, h)."""
    ys = (np.arange(y0, y0 + h) + 0.5) / B - 0.5
    xs = (np.arange(x0, x0 + w) + 0.5) / B - 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    if a32.ndim == 2:
        return ndi.map_coordinates(a32, [yy, xx], order=1, mode="nearest")
    return np.stack([ndi.map_coordinates(a32[..., i], [yy, xx], order=1, mode="nearest") for i in range(a32.shape[2])], -1)


def fill_shot(s):
    _, _, low, alpha = state()
    x, y = shot_xy(s)
    a = upsample(alpha, x, y, SHOT, SHOT)[..., None]
    if a.max() < 1e-3:
        return s, 0.0
    orig = np.asarray(Image.open(SRC / "color" / f"{s}.png").convert("RGB"), np.float32)
    synth = upsample(low, x, y, SHOT, SHOT) + texture(x, y, SHOT, SHOT)
    out = np.clip(np.round(orig * (1 - a) + synth * a), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(DST / "color" / f"{s}.png")
    return s, float((a > 0.5).mean())


def main():
    (DST / "color").mkdir(parents=True, exist_ok=True)
    ov, have = overview()
    flat = flat_mask(ov)
    grown = ndi.binary_dilation(flat, iterations=GROW) & have
    print(f"filler sea: {flat.mean():.1%} of the canvas, {grown.mean():.1%} with the rim")
    # low-frequency colour: the real water around the mask, filled inwards (land kept out of the boundary)
    he = np.load("data/render/main/hell32.npy")
    water = ((he < SEA_LEVEL + 0.6) | np.isnan(he)) & have
    lowsrc = ndi.gaussian_filter(ov, (3, 3, 0))
    known = water & ~grown
    low = push_pull(np.where(known[..., None], lowsrc, 0), known)
    low = np.where(grown[..., None], ndi.gaussian_filter(low, (4, 4, 0)), lowsrc)
    alpha = ndi.gaussian_filter(grown.astype(np.float32), FEATHER)
    alpha = np.where(grown, np.maximum(alpha, 0.5), alpha)
    alpha = np.where(ndi.binary_erosion(grown, iterations=FEATHER), 1.0, alpha) * have
    # exemplar patches of real open water, high-passed
    sites = exemplar_sites(ov, flat, have)
    rng = np.random.default_rng(SEED)
    pick = [sites[i] for i in rng.choice(len(sites), min(NPATCH, len(sites)), replace=False)]
    print(f"{len(sites)} exemplar sites, using {len(pick)}")
    pat = np.stack([highpass(crop(x, y, P, P)) for x, y in pick]).astype(np.float16)
    np.save(DST / "patches.npy", pat)
    np.save(DST / "low32.npy", low.astype(np.float32))
    np.save(DST / "alpha32.npy", alpha.astype(np.float32))
    np.save(DST / "mask32.npy", grown)
    (DST / "meta.json").write_text(json.dumps(dict(sites=pick, flat=FLAT.tolist(), grow=GROW, feather=FEATHER)))
    state.cache_clear()
    with ProcessPoolExecutor() as ex:
        done = [(s, f) for s, f in ex.map(fill_shot, shots) if f > 0]
    print(f"{len(done)} shots changed -> {DST / 'color'}")
    # preview at 1/32: before | after
    after = ov.copy()
    for s, _ in done:
        x, y = shot_xy(s)
        after[y // B:(y + SHOT) // B, x // B:(x + SHOT) // B] = np.asarray(
            Image.open(DST / "color" / f"{s}.png").resize((SHOT // B,) * 2, Image.BOX), np.float32)
    Image.fromarray(np.uint8(np.clip(after, 0, 255))).save(DST / "preview32.jpg", quality=90)
    (DST / "changed.json").write_text(json.dumps([s for s, _ in done]))


if __name__ == "__main__":
    main()
