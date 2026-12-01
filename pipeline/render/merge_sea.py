"""Merge sea-clamped re-renders (data/render/sea) into the main render, safely.

    uv run --with pillow python -m pipeline.render.merge_sea [--apply]

Only WATER is taken from the re-render: a mask of the big connected below-sea / flat-sea regions
(so sub-sea road cuts and docks keep their original pixels), dilated 96 px to cover texture shifts,
colour feathered 32 px. Everything else stays byte-identical to the original frame.
Without --apply it only reports. With --apply it backs up originals to backups/sea-<ts>/ first.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

MAIN, SEA = Path("data/render/main"), Path("data/render/sea")
SEA_LEVEL, R_EARTH = -28.4, 6371000.0
B, SHOT = 32, 2048


def water_mask():
    """Block mask (32 px) of water, from the curvature-corrected min-height map of the ORIGINAL render."""
    he = np.load(MAIN / "hell32.npy")
    below = (he < SEA_LEVEL - 1) | np.isnan(he)
    lab, _ = ndi.label(below | (np.abs(he - SEA_LEVEL) < 0.6))
    sz = np.bincount(lab.ravel()); sz[0] = 0
    keep = lab == sz.argmax()
    lab2, _ = ndi.label(below & ~keep)
    s2 = np.bincount(lab2.ravel()); s2[0] = 0
    keep |= np.isin(lab2, np.where(s2 >= 300)[0])
    return ndi.binary_dilation(keep, iterations=3)


def composite(sid, shot, mask, X0, Y0):
    bx, by = (shot["x"] - X0) // B, (shot["y"] - Y0) // B
    m = mask[by:by + SHOT // B, bx:bx + SHOT // B]
    hard = np.kron(m, np.ones((B, B), bool))
    soft = np.asarray(Image.fromarray((hard * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10)), np.float32)[..., None] / 255
    soft = np.where(hard[..., None], np.maximum(soft, 0.5), soft)  # never weaker than half inside the mask
    ca = np.asarray(Image.open(MAIN / "color" / f"{sid}.png").convert("RGB"), np.float32)
    cb = np.asarray(Image.open(SEA / "color" / f"{sid}.png").convert("RGB"), np.float32)
    col = np.round(ca * (1 - soft) + cb * soft).astype(np.uint8)
    ha = np.asarray(Image.open(MAIN / "height" / f"{sid}.png").convert("RGBA"))
    hb = np.asarray(Image.open(SEA / "height" / f"{sid}.png").convert("RGBA"))
    hgt = np.where(hard[..., None], hb, ha)
    return Image.fromarray(col), Image.fromarray(hgt), float(hard.mean())


def height(p):
    a = np.asarray(Image.open(p).convert("RGBA")).astype(np.int64)
    return ((a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]) / 100 - 200, a[..., 3] > 0


def main():
    apply = "--apply" in sys.argv
    sea_res = json.loads((SEA / "results.json").read_text())
    main_res = json.loads((MAIN / "results.json").read_text())
    ok = {k: v for k, v in sea_res.items() if v.get("ok")}
    bad = sorted(k for k, v in sea_res.items() if not v.get("ok"))
    print(f"{len(ok)} re-rendered ok, {len(bad)} dropped {bad[:10]}")
    mask = water_mask()
    shots = json.loads((MAIN / "manifest.json").read_text())["manifests"][0]["shots"]
    X0, Y0 = min(s["x"] for s in shots), min(s["y"] for s in shots)
    Image.fromarray((mask * 255).astype(np.uint8)).save(MAIN / "sea_mask32.png")
    cover = [mask[(v["shot"]["y"] - Y0) // B:(v["shot"]["y"] - Y0) // B + 64, (v["shot"]["x"] - X0) // B:(v["shot"]["x"] - X0) // B + 64].mean() for v in ok.values()]
    print(f"water mask covers {np.mean(cover) * 100:.1f}% of re-rendered shots on average")
    if not apply:
        print("verify only; pass --apply to merge")
        return
    bak = MAIN / "backups" / f"sea-{time.strftime('%Y%m%d-%H%M%S')}"
    for d in ("color", "height"):
        (bak / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(MAIN / "results.json", bak / "results.json")
    import hashlib

    for sid, v in ok.items():
        for d in ("color", "height"):
            shutil.copy2(MAIN / d / f"{sid}.png", bak / d / f"{sid}.png")
        col, hgt, frac = composite(sid, v["shot"], mask, X0, Y0)
        entry = {**main_res[sid], "sea_clamp": SEA_LEVEL, "sea_mask_frac": round(frac, 4)}
        for d, im in (("color", col), ("height", hgt)):
            tmp = MAIN / d / f"{sid}.png.tmp"
            im.save(tmp, format="PNG")
            entry[f"{d}_sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
            tmp.replace(MAIN / d / f"{sid}.png")
        main_res[sid] = entry
    tmp = MAIN / "results.json.tmp"
    tmp.write_text(json.dumps(main_res, indent=1))
    tmp.replace(MAIN / "results.json")
    print(f"merged {len(ok)} shots; originals backed up in {bak}")


if __name__ == "__main__":
    main()
