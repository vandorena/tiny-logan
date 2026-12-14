"""Teacher bake-off: 11 frames x 3 styles x 2 Google image models.   PAID (approved 2026-12-01, cap $6.50)

    PYTHONPATH=. uv run --with pillow --with numpy --with opencv-python-headless python -m pipeline.teacher.bakeoff

Reads data/teacher/bakeoff/frames/, writes data/teacher/bakeoff/out/<model>/<style>/<frame>.png,
calls.jsonl (one line per call, with cost) and checks.json. Resumable: existing outputs are skipped.
Stops before any call that would take the running total past CAP_USD.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path("data/teacher/bakeoff")
FR, OUT = ROOT / "frames", ROOT / "out"
CAP_USD = 6.50
MODELS = {  # USD per 1K output image (ai.google.dev pricing, checked 2026-12-01)
    "gemini-3-pro-image": 0.134,
    "gemini-nano-banana-2.1": 0.0336,
}

FIDELITY = (
    "Redraw this exact image in the style described. It is a 30-degree overhead view of Boston, and your drawing "
    "must be a pixel-aligned trace of it: keep every building, roof, road, rail line, bridge, pier, shoreline, tree "
    "and painted ground marking in exactly the same position, size, shape and outline. Same camera, same framing, "
    "edge to edge, nothing cropped, no border. Do not add, remove, move or invent anything: no extra aircraft, "
    "vehicles, boats, people, signs, labels, text or logos. Painted markings stay as simple flat shapes. "
    "Water stays water and land stays land. Simplify texture, not geometry."
)
STYLES = {
    "pixel": "Style: crisp isometric pixel art, like a hand-made city-builder game map. Limited warm palette, "
             "clean 1-pixel dark outlines on buildings, flat colour areas with simple dithered shading, "
             "small readable windows. No blur, no photographic texture.",
    "gouache": "Style: hand-painted gouache illustration for a printed city map. Soft matte colours, visible but "
               "gentle brushwork, warm sunlight from the left with soft shadows, calm uniform water with light "
               "ripples. Friendly and tidy, not photographic.",
    "vector": "Style: clean flat vector illustration, like a modern architectural axonometric poster. Smooth flat "
              "fills with one light and one shadow tone per surface, thin consistent outlines, muted pastel palette, "
              "simple flat water with a few calm highlight lines.",
}

_lock = threading.Lock()


def key():
    for line in Path(".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("GEMINI_API_KEY missing from .env")


CAM = None  # geo.Camera of the render being read, when it isn't Boston's (prep_region sets it)
SEA_H = -28.4  # ~ellipsoidal water surface (Boston Harbor); the Providence River is ~ -30.8 (TL_SEA in prep_region)


def water_mask(meta, color=None, height=None):
    """Water in this frame from its own (cleaned, sea-clamped) height: flat surface within ~2 m of MSL.
    color (RGB) / height (RGBA) arrays can be passed instead of reading the frame files."""
    from scipy import ndimage as ndi

    from pipeline.clean_render import dec_height
    from pipeline.geo import Camera

    if height is None:
        height = np.asarray(Image.open(FR / "height" / f"{meta['name']}.png").convert("RGBA"))
    h = dec_height(height)
    yy, xx = np.mgrid[0:meta["h"], 0:meta["w"]]
    cam = CAM or Camera()  # heights are ENU up from the camera origin; + origin height = ~ellipsoidal
    enu = cam.px_to_enu(meta["x"] + xx, meta["y"] + yy, np.nan_to_num(h, nan=SEA_H - cam.origin[2]))
    he = h + cam.origin[2] + (enu[..., 0] ** 2 + enu[..., 1] ** 2) / (2 * 6371000)
    mean = ndi.uniform_filter(np.nan_to_num(he), 15)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(np.nan_to_num(he) ** 2, 15) - mean ** 2, 0))
    w = (he > SEA_H - 0.8) & (he < SEA_H + 2.0) & (sd < 0.12)
    # ...and it must look like water: blue/teal, or dark and dull (marsh grass and dirt lots are flat too)
    import cv2 as _cv2
    if color is None:
        color = np.asarray(Image.open(FR / "color" / f"{meta['name']}.png").convert("RGB"))
    hsv = _cv2.cvtColor(np.ascontiguousarray(color), _cv2.COLOR_RGB2HSV)
    hsv = _cv2.blur(hsv, (9, 9))
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    looks = ((hue >= 85) & (hue <= 135) & (sat > 25)) | ((val < 85) & (sat < 90) & ~((hue >= 25) & (hue < 85) & (sat > 40)))
    w &= looks
    w = ndi.binary_closing(ndi.binary_opening(w, iterations=3), iterations=4)
    lab, n = ndi.label(w)
    if n:
        sz = ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        w = np.isin(lab, np.arange(1, n + 1)[sz >= 4000])
    return w


def water_sentence(meta, color=None, height=None):
    m = water_mask(meta, color, height).astype(float)
    frac = m.mean()
    if frac < 0.03:
        return "There is no open water in this image."
    if frac > 0.9:
        return "Almost all of the image is water; draw it as calm open water and keep every shoreline and pier exactly where it is."
    H = m.shape[0] // 3
    sides = {"top": m[:H].mean(), "bottom": m[-H:].mean(), "left": m[:, :H].mean(), "right": m[:, -H:].mean()}
    parts = [k for k, v in sides.items() if v > 0.5] or [max(sides, key=sides.get)]
    return (f"About {max(5, round(frac * 20) * 5):.0f}% of the image is water, mainly along the "
            f"{' and '.join(parts)}; draw all of it as water and keep every shoreline exactly where it is.")


def call(model, prompt, img_png):
    body = {
        "contents": [{"parts": [{"text": prompt},
                                {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(img_png).decode()}}]}],
        "generationConfig": {"responseModalities": ["IMAGE"], "candidateCount": 1,
                             "imageConfig": {"aspectRatio": "1:1", "imageSize": "1K"}},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(), headers={"x-goog-api-key": key(), "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    imgs = [p["inlineData"]["data"] for c in d.get("candidates", []) for p in c.get("content", {}).get("parts", [])
            if "inlineData" in p]
    return imgs, d.get("usageMetadata", {}), d.get("candidates", [{}])[0].get("finishReason")


def spent():
    p = ROOT / "calls.jsonl"
    return sum(json.loads(l)["cost_usd"] for l in p.read_text().splitlines()) if p.exists() else 0.0


def job(model, style, meta):
    out = OUT / model / style / f"{meta['name']}.png"
    if out.exists():
        return
    with _lock:
        total = spent()
        if total + MODELS[model] > CAP_USD:
            print(f"CAP: skipping {model}/{style}/{meta['name']} (spent ${total:.2f})")
            return
        # reserve the spend before calling, so parallel calls can't overshoot the cap
        with open(ROOT / "calls.jsonl", "a") as f:
            f.write(json.dumps(dict(t=time.time(), model=model, style=style, frame=meta["name"],
                                    cost_usd=MODELS[model], status="reserved")) + "\n")
    prompt = f"{FIDELITY}\n{STYLES[style]}\n{meta['water']}"
    t0 = time.time()
    try:
        imgs, usage, finish = call(model, prompt, (FR / "color" / f"{meta['name']}.png").read_bytes())
        status = "ok" if imgs else f"no-image:{finish}"
    except urllib.error.HTTPError as e:
        imgs, usage, status = [], {}, f"error:{e.code}:{e.read()[:400].decode(errors='replace')}"
    except Exception as e:  # noqa: BLE001
        imgs, usage, status = [], {}, f"error:{e}"
    with _lock:
        with open(ROOT / "calls.jsonl", "a") as f:
            # billed only when an image came back; refund the reservation otherwise
            f.write(json.dumps(dict(t=time.time(), model=model, style=style, frame=meta["name"],
                                    cost_usd=0.0 if imgs else -MODELS[model], status=status,
                                    secs=round(time.time() - t0, 1), usage=usage)) + "\n")
    if imgs:
        im = Image.open(io.BytesIO(base64.b64decode(imgs[0]))).convert("RGB")
        if im.size != (1024, 1024):
            im = im.resize((1024, 1024), Image.LANCZOS)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".png.tmp")
        im.save(tmp, format="PNG")
        tmp.replace(out)
    print(f"{status:10s} {model:24s} {style:8s} {meta['name']}  {time.time() - t0:.0f}s  total ${spent():.2f}")


# ---------- checks (free, local) ----------
def edges(g):
    return cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 160) > 0


def checks():
    frames = json.loads((ROOT / "frames.json").read_text())
    res = {}
    for model in MODELS:
        for style in STYLES:
            for meta in frames:
                p = OUT / model / style / f"{meta['name']}.png"
                if not p.exists():
                    continue
                a = cv2.cvtColor(cv2.imread(str(FR / "color" / f"{meta['name']}.png")), cv2.COLOR_BGR2GRAY)
                b = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
                (dx, dy), _ = cv2.phaseCorrelate(np.float32(cv2.Sobel(a, cv2.CV_32F, 1, 1)), np.float32(cv2.Sobel(b, cv2.CV_32F, 1, 1)))
                ea, eb = edges(a), edges(b)
                near_b = cv2.dilate(eb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                keep = float((ea & near_b).sum() / max(ea.sum(), 1))
                hsv = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2HSV)
                neon = float(((hsv[..., 1] > 200) & (hsv[..., 2] > 200)).mean())
                res[f"{model}/{style}/{meta['name']}"] = dict(shift_px=round(float(np.hypot(dx, dy)), 2),
                                                             edge_keep=round(keep, 3), neon=round(neon, 4))
    (ROOT / "checks.json").write_text(json.dumps(res, indent=1))
    print(f"\n{'model/style':40s} {'n':>3} {'shift med':>9} {'shift>1.5':>9} {'edge keep':>9}")
    for model in MODELS:
        for style in STYLES:
            r = [v for k, v in res.items() if k.startswith(f"{model}/{style}/")]
            if r:
                sh = np.array([v["shift_px"] for v in r]); ek = np.array([v["edge_keep"] for v in r])
                print(f"{model + '/' + style:40s} {len(r):3d} {np.median(sh):9.2f} {int((sh > 1.5).sum()):9d} {np.median(ek):9.3f}")


def sheets():
    frames = json.loads((ROOT / "frames.json").read_text())
    T = 256
    cols = 1 + len(MODELS) * len(STYLES)
    for meta in frames:
        pass
    sheet = Image.new("RGB", (cols * T, len(frames) * T), (30, 30, 30))
    for r, meta in enumerate(frames):
        sheet.paste(Image.open(FR / "color" / f"{meta['name']}.png").resize((T, T), Image.LANCZOS), (0, r * T))
        c = 1
        for model in MODELS:
            for style in STYLES:
                p = OUT / model / style / f"{meta['name']}.png"
                if p.exists():
                    sheet.paste(Image.open(p).resize((T, T), Image.LANCZOS), (c * T, r * T))
                c += 1
    sheet.save(ROOT / "bakeoff_sheet.jpg", quality=88)


def main():
    frames = json.loads((ROOT / "frames.json").read_text())
    for m in frames:
        m["water"] = water_sentence(m)
        print(f"{m['name']:22s} {m['water']}")
    jobs = [(mo, st, m) for m in frames for mo in MODELS for st in STYLES]
    print(f"\n{len(jobs)} calls, max ${sum(MODELS[j[0]] for j in jobs):.2f}, cap ${CAP_USD:.2f}, already spent ${spent():.2f}\n")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda a: job(*a), jobs))
    checks()
    sheets()
    print(f"\nTOTAL SPENT ${spent():.2f}")


if __name__ == "__main__":
    main()
