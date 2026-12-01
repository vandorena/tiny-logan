"""Teacher round 2: Nano Banana 2.1 gouache, current prompt (A) vs a more painterly one (B),
on 20 frames picked at random across the map (stratified, away from the bake-off frames).   PAID (cap $2.00)

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
        python -m pipeline.teacher.round2 [--pick-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import pipeline.teacher.bakeoff as B
from pipeline.teacher.bakeoff_frames import crop

ROOT = Path("data/teacher/round2")
F, SEED = 1024, 2
BINS = {  # category: how many
    "open water": 2, "shoreline": 6, "airport": 3, "dense city": 5, "neighbourhood": 4,
}
GOUACHE_B = (B.STYLES["gouache"] + " Paint it more loosely than a photo: flatten photographic texture and noise into "
             "broad painted areas, simplify water into calm even colour with a few light brush ripples, and let "
             "brush strokes show. No photographic detail.")


def classify(m):
    """Category from the frame's own crop: real water fraction, aircraft removed, tall buildings."""
    wf = B.water_mask(m).mean()
    removed = (np.asarray(Image.open(ROOT / "frames" / "mask" / f"{m['name']}.png")) == 100).mean()
    h = np.asarray(Image.open(ROOT / "frames" / "height" / f"{m['name']}.png").convert("RGBA")).astype(np.int64)
    up = ((h[..., 0] << 16) | (h[..., 1] << 8) | h[..., 2]) / 100 - 200
    tall = (up > np.percentile(up, 10) + 25).mean()  # > 25 m above local low ground: buildings, not trees
    if wf > 0.9:
        return "open water"
    if wf > 0.2:
        return "shoreline"
    if removed > 0.002:
        return "airport"
    if tall > 0.12:
        return "dense city"
    return "neighbourhood"


def pick():
    shots = json.loads(Path("data/render/main/manifest.json").read_text())["manifests"][0]["shots"]
    have = {(s["x"], s["y"]) for s in shots}
    taken = [(m["x"], m["y"]) for m in json.loads((B.ROOT / "frames.json").read_text())]
    cands = [(x + dx, y + dy) for x, y in have for dx in (0, F) for dy in (0, F)
             if not any(abs(x + dx - tx) < 2048 and abs(y + dy - ty) < 2048 for tx, ty in taken)]
    rng = np.random.default_rng(SEED)
    rng.shuffle(cands)
    for d in ("color", "height", "mask"):
        (ROOT / "frames" / d).mkdir(parents=True, exist_ok=True)
    need, frames, tried = dict(BINS), [], 0
    B.FR = ROOT / "frames"  # water_mask reads the frame's own height/colour
    for x, y in cands:
        if not any(need.values()):
            break
        tried += 1
        m = dict(name="_cand", x=int(x), y=int(y), w=F, h=F)
        for d, mode in (("color", "RGB"), ("height", "RGBA"), ("mask", "L")):
            crop(m["x"], m["y"], d, mode).save(ROOT / "frames" / d / "_cand.png")
        cat = classify(m)
        if need.get(cat, 0) <= 0:
            continue
        need[cat] -= 1
        m.update(name=f"r{len(frames) + 1:02d}_{cat.replace(' ', '_')}", tests=cat)
        for d in ("color", "height", "mask"):
            (ROOT / "frames" / d / "_cand.png").replace(ROOT / "frames" / d / f"{m['name']}.png")
        frames.append(m)
    for d in ("color", "height", "mask"):
        (ROOT / "frames" / d / "_cand.png").unlink(missing_ok=True)
    print(f"tried {tried} candidates; unfilled: {[k for k, v in need.items() if v]}")
    frames.sort(key=lambda m: list(BINS).index(m["tests"]))
    (ROOT / "frames.json").write_text(json.dumps(frames, indent=1))
    return frames


def main():
    frames = pick() if not (ROOT / "frames.json").exists() else json.loads((ROOT / "frames.json").read_text())
    for m in frames:
        print(f"{m['name']:22s} px({m['x']},{m['y']})")
    if "--pick-only" in sys.argv:
        return
    B.ROOT, B.FR, B.OUT, B.CAP_USD = ROOT, ROOT / "frames", ROOT / "out", 2.00
    B.MODELS = {"gemini-nano-banana-2.1": 0.0336}
    B.STYLES = {"gouache_A": B.STYLES["gouache"], "gouache_B": GOUACHE_B}
    B.main()


if __name__ == "__main__":
    main()
