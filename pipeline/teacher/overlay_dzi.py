"""Sparse transparent DZI of the PASSED teacher images, aligned to the main preview canvas.

    PYTHONPATH=. uv run --with pillow python -m pipeline.teacher.overlay_dzi
    -> data/preview/dev/render/overlay_teacher/tiles.dzi, shown as a toggleable layer on http://127.0.0.1:8765/dev/render/

Rejected frames (failed checks) go to a second layer, overlay_teacher_rejected/, drawn with red borders.
Only tiles that touch a teacher frame are written; the rest 404 and OpenSeadragon leaves them empty.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

TILE, SHOT = 512, 2048
ROOT = Path("data/teacher/full")
OUT = Path("data/preview/dev/render/overlay_teacher")
shots = json.loads(Path("data/render/main/manifest.json").read_text())["manifests"][0]["shots"]
X0, Y0 = min(s["x"] for s in shots), min(s["y"] for s in shots)
W = max(s["x"] for s in shots) + SHOT - X0
H = max(s["y"] for s in shots) + SHOT - Y0
MAXL = math.ceil(math.log2(max(W, H)))


def main():
    frames = json.loads((ROOT / "set.json").read_text())
    checks = json.loads((ROOT / "checks.json").read_text())
    have = [m for m in frames if (ROOT / "out" / f"{m['name']}.png").exists()]
    fail = lambda m: checks.get(m["name"], {}).get("fail")
    for m in have:
        k = checks.get(m["name"], {})
        m.update(fail=k.get("fail"), shift=k.get("shift_px"), struct=k.get("struct_keep"),
                 txt=[t for t, _ in k.get("text", [])])
    build([m for m in have if not m["fail"]], OUT)
    build([m for m in have if m["fail"]], OUT.with_name(OUT.name + "_rejected"))


def build(ok, OUT):
    ok.sort(key=lambda m: bool(m.get("reused")))  # hand-picked bake-off/round-2 frames paint last (on top)
    if OUT.exists():
        shutil.rmtree(OUT)
    # full-res level: compose each touched tile from all frames overlapping it
    touch = defaultdict(list)
    for m in ok:
        x, y = m["x"] - X0, m["y"] - Y0
        for ty in range(y // TILE, (y + m["h"] - 1) // TILE + 1):
            for tx in range(x // TILE, (x + m["w"] - 1) // TILE + 1):
                touch[(tx, ty)].append(m)
    d = OUT / "tiles_files" / str(MAXL)
    d.mkdir(parents=True)
    cache = {}
    for (tx, ty), ms in touch.items():
        t = Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
        for m in ms:
            if m["name"] not in cache:
                cache = {m["name"]: Image.open(ROOT / "out" / f"{m['name']}.png").convert("RGBA")}
            t.paste(cache[m["name"]], (m["x"] - X0 - tx * TILE, m["y"] - Y0 - ty * TILE))
        t.save(d / f"{tx}_{ty}.png", optimize=False)
    have = set(touch)
    for lv in range(MAXL - 1, -1, -1):
        (OUT / "tiles_files" / str(lv)).mkdir()
        parents = {(c // 2, r // 2) for c, r in have}
        for c, r in parents:
            canvas = Image.new("RGBA", (2 * TILE, 2 * TILE), (0, 0, 0, 0))
            for dj in range(2):
                for di in range(2):
                    if (2 * c + di, 2 * r + dj) in have:
                        canvas.paste(Image.open(OUT / "tiles_files" / str(lv + 1) / f"{2 * c + di}_{2 * r + dj}.png"), (di * TILE, dj * TILE))
            f = 2 ** (MAXL - lv)
            tw, th = min(TILE, math.ceil(W / f) - c * TILE), min(TILE, math.ceil(H / f) - r * TILE)
            canvas.crop((0, 0, 2 * tw, 2 * th)).resize((tw, th), Image.LANCZOS).save(OUT / "tiles_files" / str(lv) / f"{c}_{r}.png")
        have = parents
    (OUT / "tiles.dzi").write_text(
        '<?xml version="1.0" encoding="UTF-8"?><Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="png" Overlap="0" TileSize="{TILE}"><Size Width="{W}" Height="{H}"/></Image>')
    # frame outlines for the viewer, in canvas px relative to the preview origin
    (OUT / "frames.json").write_text(json.dumps([dict(n=m["name"], x=m["x"] - X0, y=m["y"] - Y0, w=m["w"], h=m["h"],
                                                       ho=m.get("holdout"), fail=m.get("fail"), cat=m.get("tests", "")[:40],
                                                       shift=m.get("shift"), struct=m.get("struct"), txt=m.get("txt"),
                                                       cx=m["x"], cy=m["y"]) for m in ok]))
    print(f"{OUT.name}: {len(ok)} frames, {len(touch)} full-res tiles, canvas {W}x{H}")


if __name__ == "__main__":
    main()
