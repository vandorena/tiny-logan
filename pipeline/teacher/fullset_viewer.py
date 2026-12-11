"""Zoomable review grid of the full teacher set: each cell = input | gouache output, grouped by category.

    PYTHONPATH=. uv run --with pillow python -m pipeline.teacher.fullset_viewer   ->  http://127.0.0.1:8765/dev/teacher/
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

import pipeline.teacher.bakeoff_viewer as V

ROOT = Path("data/teacher/full")
S, GAP, PER_ROW, LABEL = 768, 32, 10, 56  # each image shown at 768 px (0.75x native)
ORDER = ["holdout", "airport", "shoreline", "open water", "dense city", "neighbourhood"]


def compose():
    frames = json.loads((ROOT / "set.json").read_text())
    checks = json.loads((ROOT / "checks.json").read_text())
    cat = lambda m: "holdout" if m.get("holdout") else (m["tests"] if m["tests"] in ORDER else "airport" if "runway" in m["name"] or "terminal" in m["name"] else "shoreline")
    frames.sort(key=lambda m: (ORDER.index(cat(m)), m.get("holdout") or "", m["y"], m["x"]))
    cw, ch = 2 * S + GAP, S + LABEL + GAP
    W = PER_ROW * cw + GAP
    rows, r, c, last, heads = [], 0, 0, None, []
    for m in frames:  # start a new row (with a heading) at each category
        k = cat(m)
        if k != last:
            if c:
                r += 1
            heads.append((r, k))
            r, c, last = r + (1 if heads[1:] or r else 0) * 0, 0, k
        rows.append((m, r, c))
        c += 1
        if c == PER_ROW:
            r, c = r + 1, 0
    H = (r + 1) * ch + len(heads) * 110 + GAP
    im = Image.new("RGB", (W, H), (18, 22, 28))
    d = ImageDraw.Draw(im)
    big, small = V.font(64), V.font(30)
    yoff = {}
    extra = 0
    for hr, k in heads:
        yoff[hr] = extra = extra + 110
        n = sum(1 for m in frames if cat(m) == k)
        d.text((GAP, hr * ch + extra - 96), f"{k}  ({n})", font=big, fill=(255, 200, 90))
    for m, rr, cc in rows:
        off = max(v for h, v in yoff.items() if h <= rr)
        x, y = GAP + cc * cw, rr * ch + off
        k = checks.get(m["name"], {})
        bad = k.get("fail")
        d.text((x, y + 8), m["name"] + (f"  [{m['holdout']}]" if m.get("holdout") else ""), font=small, fill=(240, 240, 240))
        d.text((x + S + GAP, y + 8), f"shift {k.get('shift_px', 0):.2f}px  struct {k.get('struct_keep', 0):.2f}" + (f"  FAIL: {bad}" if bad else ""),
               font=small, fill=(255, 90, 90) if bad else (150, 165, 180))
        im.paste(Image.open(ROOT / "frames/color" / f"{m['name']}.png").convert("RGB").resize((S, S), Image.LANCZOS), (x, y + LABEL))
        o = ROOT / "out" / f"{m['name']}.png"
        if o.exists():
            im.paste(Image.open(o).convert("RGB").resize((S, S), Image.LANCZOS), (x + S + GAP, y + LABEL))
        if bad:
            d.rectangle((x + S + GAP - 4, y + LABEL - 4, x + 2 * S + GAP + 4, y + LABEL + S + 4), outline=(255, 70, 70), width=6)
    return im


if __name__ == "__main__":
    V.OUT = Path("data/preview/dev/teacher")
    V.INDEX = V.INDEX.replace("rows = input + 6 model/style versions", "each pair = input | gouache A · red = check failed")
    V.ROOT = Path("full set")
    img = compose()
    print("grid", img.size)
    V.dzi(img)
    print("wrote", V.OUT / "index.html")
