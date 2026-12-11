"""Even out the water tone of the finished map: remove the colour steps at block edges and imagery seams.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy python -m pipeline.post.water_tone

Reads the decoded tiles (data/sample/full/tiles, with patch tiles from data/sample/full/patches/*/tiles laid
over them), writes the corrected tiles to data/sample/full/tiles_tone/ plus off32.npy / seams32.npy / before and
after previews at 1/32. Land is left alone; only the low frequencies of the water change, the texture is kept.

Two kinds of steps in the water:
- block edges: each MultiDiffusion block settled on a slightly different water tone (exact, known lines);
- imagery seams: the photo mosaic behind the render switches source along straight polygon edges, and the sampler
  copied those. Found in the render at 1/32 as sharp, long, straight steps away from land.

At 1/32, a Poisson solve keeps the water's own colour gradients everywhere except across those steps (target 0),
anchored to the original colour at the shore and weakly everywhere. The difference (offset) is spread over
hundreds of px instead of one line. It is upsampled per block, so its jump lands exactly on the block edge.
Once a patch has redrawn the block edges (prep_patch "seams"/"fix"), there are no block steps left: the map is
one piece, and inside the redrawn strips (SEAM_BAND cells of each edge) the target gradient is 0 too, so the
strip's own small tone change is evened out into the water around it.
Along imagery seams it is redone at 1/8: each pixel of the seam band takes the offset of the side whose colour it
matches, so the correction switches where the image steps, not over the 1/32 band.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve

# TL_BASE / TL_RENDER / TL_HELL: another canvas (the north extension: data/sample/north, data/render/ext,
# data/render/ext/hell32.npy); TL_EDGES_REDRAWN=1 when its base tiles already have the block edges redrawn
BASE = Path(os.environ.get("TL_BASE", "data/sample/full"))
RENDER = os.environ.get("TL_RENDER")
HELL = os.environ.get("TL_HELL", "data/render/main/hell32.npy")
OUT = BASE / "tiles_tone"
B, T, F = 32, 4096, 8
SEA_LEVEL = -28.4
SHORE_W, ALL_W = 1e-3, 2e-5      # anchor weights: water next to land, everywhere
SEAM_T, SEAM_LEN, SEAM_RATIO = 20, 40, 16
SEAM_BAND = 7                    # 1/32 cells each side of a block edge: redrawn strip (96 px) + ramp (128 px)

meta = json.loads((BASE / "blocks.json").read_text())
CW, CH = meta["canvas"]["w"], meta["canvas"]["h"]
H32, W32 = CH // B, CW // B


def tile_paths():
    """{(ty, tx): path}, patch tiles taking precedence over the base decode."""
    out = {}
    for d in [BASE / "tiles", *sorted((BASE / "patches").glob("*/tiles"))]:
        for p in d.glob("t_*.png"):
            out[tuple(int(v) for v in re.findall(r"\d+", p.stem))] = p
    return out


def edges_redrawn():
    """True if a patch with decoded tiles re-sampled (nearly) every block edge."""
    v = sorted({b["core"][0] for b in meta["blocks"]} - {0})
    h = sorted({b["core"][1] for b in meta["blocks"]} - {0})
    for d in (BASE / "patches").glob("*/tiles"):
        if not (d.parent / "free.npy").exists() or not any(d.glob("t_*.png")):
            continue
        f = np.load(d.parent / "free.npy").astype(bool)
        rx, ry, rw, rh = json.loads((d.parent / "patch.json").read_text())["region"]
        if (rx, ry, rw, rh) != (0, 0, CW, CH):
            continue
        cells = [f[:, e // 16 - 1:e // 16 + 1] for e in v] + [f[e // 16 - 1:e // 16 + 1, :] for e in h]
        if np.mean([c.mean() for c in cells]) > 0.95:
            return True
    return False


REDRAWN = os.environ.get("TL_EDGES_REDRAWN") == "1" or edges_redrawn()


def small(args):
    key, p = args
    a = Image.open(p).convert("RGB")
    return key, np.asarray(a.resize((a.width // B, a.height // B), Image.BOX), np.float32)


def sample_overview(paths):
    ov = np.zeros((H32, W32, 3), np.float32)
    with ProcessPoolExecutor(8) as ex:
        for (ty, tx), a in ex.map(small, paths.items()):
            ov[ty * T // B:ty * T // B + a.shape[0], tx * T // B:tx * T // B + a.shape[1]] = a
    return ov


def render_shot(p):
    return p.stem, np.asarray(Image.open(p).convert("RGB").resize((2048 // B,) * 2, Image.BOX), np.float32)


def render_overview():
    if RENDER:  # one folder of 2048 px colour shots named <sx>_<sy> on this canvas
        ov = np.zeros((H32, W32, 3), np.float32)
        with ProcessPoolExecutor(8) as ex:
            for sid, a in ex.map(render_shot, sorted((Path(RENDER) / "color").glob("*.png"))):
                sx, sy = (int(v) for v in sid.split("_"))
                x, y = sx * 2048 - meta["canvas"]["x0"], sy * 2048 - meta["canvas"]["y0"]
                if 0 <= x < CW and 0 <= y < CH:
                    ov[y // B:(y + 2048) // B, x // B:(x + 2048) // B] = a
        return ov
    from pipeline.render import sea_fill as S
    assert (S.SX0 * S.SHOT, S.SY0 * S.SHOT) == (meta["canvas"]["x0"], meta["canvas"]["y0"])
    ov, _ = S.overview()
    for p in (S.DST / "color").glob("*.png"):
        x, y = S.shot_xy(p.stem)
        ov[y // B:(y + S.SHOT) // B, x // B:(x + S.SHOT) // B] = np.asarray(
            Image.open(p).convert("RGB").resize((S.SHOT // B,) * 2, Image.BOX), np.float32)
    return ov[:H32, :W32]


def block_map():
    if REDRAWN:
        return np.zeros((H32, W32), int)
    blk = np.full((H32, W32), -1)
    for k, b in enumerate(meta["blocks"]):
        x, y, w, h = b["core"]
        blk[y // B:(y + h) // B, x // B:(x + w) // B] = k
    return blk


def seams(rov, water):
    """Imagery seams: sharp steps in the render, far from land, in long straight pieces (wakes are not steps,
    marsh edges are not straight)."""
    k = np.zeros(7); k[:3] = 1 / 3; k[4:] = -1 / 3
    st = np.maximum(*[np.abs(ndi.convolve1d(rov, k, axis=a)).sum(2) for a in (0, 1)])
    s = ((st - ndi.uniform_filter(st, 15)) > SEAM_T) & ndi.binary_erosion(water, iterations=4)
    lab, _ = ndi.label(s, np.ones((3, 3)))
    keep = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        yy, xx = np.where(lab[sl] == i)
        if len(yy) < SEAM_LEN:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.c_[yy, xx].T))
        if ev[1] > SEAM_RATIO * max(ev[0], 0.25):
            keep.append(i)
    return ndi.binary_dilation(np.isin(lab, keep), iterations=2)


def edge_band():
    m = np.zeros((H32, W32), bool)
    for x in {b["core"][0] for b in meta["blocks"]} - {0}:
        m[:, x // B - SEAM_BAND:x // B + SEAM_BAND] = True
    for y in {b["core"][1] for b in meta["blocks"]} - {0}:
        m[y // B - SEAM_BAND:y // B + SEAM_BAND, :] = True
    return m


def solve(sov, water, blk, seam, flat=None):
    # low frequencies of the sample, blurred within each block only, so block steps stay on the block edge
    L = np.zeros_like(sov)
    for k in np.unique(blk[water]):
        m = (water & (blk == k)).astype(np.float32)
        num, den = ndi.gaussian_filter(sov * m[..., None], (1.5, 1.5, 0)), ndi.gaussian_filter(m, 1.5)
        L = np.where((m > 0)[..., None], num / np.maximum(den, 1e-6)[..., None], L)
    ids = np.where(water)
    idx = -np.ones(water.shape, int); idx[ids] = np.arange(len(ids[0])); N = len(ids[0])
    r, c, g = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = idx[:H32 - dy, :W32 - dx], idx[dy:, dx:]
        ok = (a >= 0) & (b >= 0)
        cross = (blk[:H32 - dy, :W32 - dx] != blk[dy:, dx:]) | seam[:H32 - dy, :W32 - dx] | seam[dy:, dx:]
        if flat is not None:
            cross |= flat[:H32 - dy, :W32 - dx] | flat[dy:, dx:]
        gg = L[:H32 - dy, :W32 - dx] - L[dy:, dx:]
        gg[cross] = 0
        r.append(a[ok]); c.append(b[ok]); g.append(gg[ok])
    r, c, g = np.concatenate(r), np.concatenate(c), np.concatenate(g)
    E = len(r)
    D = sparse.csr_matrix((np.r_[np.ones(E), -np.ones(E)], (np.r_[np.arange(E), np.arange(E)], np.r_[r, c])), (E, N))
    shore = water & ~ndi.binary_erosion(water, iterations=2)
    lam = np.where(shore[ids], SHORE_W, ALL_W)
    A = (D.T @ D + sparse.diags(lam)).tocsc()
    off = np.zeros_like(sov)
    for ch in range(3):
        off[ids[0], ids[1], ch] = spsolve(A, D.T @ g[:, ch] + lam * L[ids][:, ch]) - L[ids][:, ch]
    return off


def upsample(a, x0, y0, w, h, s=B):
    """Bilinear sample of a 1/s field at the pixel centres of canvas px (x0, y0, w, h), clamped at its edges."""
    ys = np.clip((np.arange(y0, y0 + h) + 0.5) / s - 0.5, 0, a.shape[0] - 1)
    xs = np.clip((np.arange(x0, x0 + w) + 0.5) / s - 0.5, 0, a.shape[1] - 1)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([ndi.map_coordinates(a[..., i], [yy, xx], order=1) for i in range(a.shape[2])], -1)


def small8(args):
    key, p = args
    a = Image.open(p).convert("RGB")
    return key, np.asarray(a.resize((a.width // F, a.height // F), Image.BOX), np.float32)


def refine(paths, off, water, blk, seam):
    """1/8 offset over the imagery seam bands (NaN elsewhere): side picked per pixel by colour."""
    r = B // F
    s8 = np.zeros((CH // F, CW // F, 3), np.float32)
    with ProcessPoolExecutor(8) as ex:
        for (ty, tx), a in ex.map(small8, paths.items()):
            s8[ty * T // F:ty * T // F + a.shape[0], tx * T // F:tx * T // F + a.shape[1]] = a
    s8 = ndi.gaussian_filter(s8, (1.5, 1.5, 0))
    band = ndi.binary_dilation(seam, iterations=1) & water
    side = water & ~band
    lab, _ = ndi.label(side)
    lab = np.where(side, lab * 64 + blk + 1, 0)  # regions split by block too
    o8 = np.full(s8.shape, np.nan, np.float32)
    bl, _ = ndi.label(ndi.binary_dilation(band, iterations=2))
    for sl in ndi.find_objects(bl):
        y1, y2, x1, x2 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        L = lab[y1:y2, x1:x2]
        regs = [v for v in np.unique(L) if v and (L == v).sum() >= 4]
        if not regs:
            continue
        S = s8[y1 * r:y2 * r, x1 * r:x2 * r]
        Lup = np.kron(L, np.ones((r, r), int))
        best = np.full(S.shape[:2], np.inf); out = np.zeros(S.shape, np.float32)
        for v in regs:
            m = Lup == v
            # nearest pixel of this region (cell centres only, away from its own edge): its colour and offset
            core = m & np.kron(ndi.binary_erosion(L == v, border_value=1), np.ones((r, r), bool))
            core = core if core.any() else m
            _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
            ref = S[iy, ix]
            ov = off[y1:y2, x1:x2][iy // r, ix // r]
            d = np.abs(S - ref).sum(2) + 0.02 * np.hypot(iy - np.arange(S.shape[0])[:, None], ix - np.arange(S.shape[1]))
            take = d < best
            best[take] = d[take]; out[take] = ov[take]
        bandup = np.kron(band[y1:y2, x1:x2], np.ones((r, r), bool))
        out = ndi.gaussian_filter(out, (1, 1, 0))
        o8[y1 * r:y2 * r, x1 * r:x2 * r][bandup] = out[bandup]
    return o8


def fix_tile(args):
    (ty, tx), p = args
    off = np.load(OUT / "off32.npy")
    img = np.asarray(Image.open(p).convert("RGB"), np.float32)
    h, w = img.shape[:2]
    x0, y0 = tx * T, ty * T
    add = np.zeros_like(img)
    if REDRAWN:  # no block steps left: one smooth offset
        add = upsample(off, x0, y0, w, h)
    for b in ([] if REDRAWN else meta["blocks"]):  # per block: the offset's step lands exactly on the block edge
        bx, by, bw, bh = b["core"]
        ix1, iy1, ix2, iy2 = max(bx, x0), max(by, y0), min(bx + bw, x0 + w), min(by + bh, y0 + h)
        if ix1 >= ix2 or iy1 >= iy2:
            continue
        sub = off[by // B:(by + bh) // B, bx // B:(bx + bw) // B]
        add[iy1 - y0:iy2 - y0, ix1 - x0:ix2 - x0] = upsample(sub, ix1 - bx, iy1 - by, ix2 - ix1, iy2 - iy1)
    o8 = np.load(OUT / "off8.npy", mmap_mode="r")[y0 // F:(y0 + h) // F + 1, x0 // F:(x0 + w) // F + 1].astype(np.float32)
    if np.isfinite(o8).any():
        known = np.isfinite(o8[..., 0])
        fine = upsample(np.nan_to_num(o8), x0 % F, y0 % F, w, h, F)
        wgt = upsample(known[..., None].astype(np.float32), x0 % F, y0 % F, w, h, F)
        add = np.where(wgt > 0.5, fine / np.maximum(wgt, 1e-6), add)
    out = np.clip(np.round(img + add), 0, 255).astype(np.uint8)
    Image.fromarray(out).save(OUT / f"t_{ty:02d}_{tx:02d}.png")
    return float(np.abs(add).mean())


def main():
    OUT.mkdir(exist_ok=True)
    paths = tile_paths()
    print(f"{len(paths)} tiles ({sum('patches' in str(p) for p in paths.values())} from patches)")
    sov, rov = sample_overview(paths), render_overview()
    he = np.load(HELL)[:H32, :W32]
    water = ndi.binary_opening((he < SEA_LEVEL + 0.6) | np.isnan(he), iterations=1)
    blk = block_map()
    seam = seams(rov, water)
    print(f"water {water.mean():.0%}, imagery seam cells {seam.sum()}, block edges redrawn: {REDRAWN}")
    off = solve(sov, water, blk, seam, edge_band() & water if REDRAWN else None)
    # fade to 0 over land: the offset is ~0 at the shore already (anchored), this only guards the 1/32 edge
    off *= (ndi.gaussian_filter(water.astype(np.float32), 1) * water)[..., None]
    np.save(OUT / "off32.npy", off.astype(np.float32)); np.save(OUT / "seams32.npy", seam)
    np.save(OUT / "off8.npy", refine(paths, off, water, blk, seam).astype(np.float16))
    print(f"offset in water: mean |{np.abs(off[water]).mean():.1f}|, max {np.abs(off[water]).max():.0f}")
    Image.fromarray(np.uint8(np.clip(sov, 0, 255))).save(OUT / "before32.jpg", quality=90)
    Image.fromarray(np.uint8(np.clip(sov + off, 0, 255))).save(OUT / "after32.jpg", quality=90)
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(fix_tile, sorted(paths.items())))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
