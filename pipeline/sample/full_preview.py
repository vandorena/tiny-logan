"""Preview of the full-map run so far: block cores (latent previews) on the canvas, swipe against the render.

    PYTHONPATH=. uv run --with torch --with numpy --with pillow python -m pipeline.sample.full_preview
    ->  http://127.0.0.1:8765/full/

Needs the finished blocks copied from scratch into data/sample/full/blocks/<id>/{core.pt,log.json}. Previews are
1/16 scale (1 px per latent cell, linear RGB fit, see latent_preview.py). Also prints the block-to-block seam
scores (step across the block edge / mean step on nearby lines; ~1 = invisible).
"""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.sample import latent_preview as LP
from pipeline.sample.pilot_viewer import PAGE

BASE = Path("data/sample/full")
SHOTS = Path("data/render/clean/color")
OUT = Path("data/preview/full")


def seam(o, pos, a0, a1, vertical):
    d = (lambda k: np.abs(o[a0:a1, k] - o[a0:a1, k - 1]).mean()) if vertical else \
        (lambda k: np.abs(o[k, a0:a1] - o[k - 1, a0:a1]).mean())
    near = [d(pos + k) for k in list(range(-18, -2)) + list(range(3, 19))]
    return d(pos) / np.mean(near)


def main():
    meta = json.loads((BASE / "blocks.json").read_text())
    c, shot = meta["canvas"], meta["shot"]
    W, H = c["w"] // 16, c["h"] // 16
    A, _ = LP.fit(*LP.FIT)
    out = np.zeros((H, W, 3), np.uint8)
    done, info = set(), []
    for b in meta["blocks"]:
        pt = BASE / "blocks" / b["id"] / "core.pt"
        if not pt.exists():
            continue
        jpg = pt.with_suffix(".jpg")
        if not jpg.exists() or jpg.stat().st_mtime < pt.stat().st_mtime:
            LP.preview(A, pt)
        x, y, w, h = [v // 16 for v in b["core"]]
        out[y:y + h, x:x + w] = np.asarray(Image.open(jpg).convert("RGB"))
        done.add(b["id"])
        lg = json.loads((pt.parent / "log.json").read_text())
        info.append(f"{b['id']} {(lg['encode_s'] + sum(lg['step_s'])) / 60:.0f} min")
    ren = Image.new("RGB", (W, H))
    for f in SHOTS.glob("*.png"):
        sx, sy = (int(v) for v in f.stem.split("_"))
        ren.paste(Image.open(f).convert("RGB").resize((shot // 16, shot // 16), Image.BOX),
                  ((sx * shot - c["x0"]) // 16, (sy * shot - c["y0"]) // 16))
    o = out.astype(float).mean(2)
    for b in meta["blocks"]:
        if b["id"] not in done:
            continue
        x, y, w, h = [v // 16 for v in b["core"]]
        r, d = f"b{b['by']}{b['bx'] + 1}", f"b{b['by'] + 1}{b['bx']}"
        if r in done:
            print(f"{b['id']}|{r} seam {seam(o, x + w, y, y + h, True):.2f}")
        if d in done:
            print(f"{b['id']}/{d} seam {seam(o, y + h, x, x + w, False):.2f}")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    Image.fromarray(out).save(OUT / "sample.jpg", quality=90)
    ren.save(OUT / "render.jpg", quality=90)
    data = {"full": dict(w=W, h=H, images={"render": "render.jpg", "MultiDiffusion": "sample.jpg"},
                         info=f"{len(done)}/{len(meta['blocks'])} blocks at 1/16 scale (latent preview): " + ", ".join(info))}
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data)).replace("Sampler pilot", "Full map"))
    print(f"{len(done)}/{len(meta['blocks'])} blocks -> {OUT / 'index.html'}  (http://127.0.0.1:8765/full/)")


if __name__ == "__main__":
    main()
