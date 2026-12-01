"""Full teacher set: ~300 frames, gouache A, gemini-nano-banana-2.1 via the Gemini Batch API.   PAID (approved, cap $7)

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
        --with rapidocr-onnxruntime python -m pipeline.teacher.fullset <step>

steps (each is resumable and safe to re-run):
    select   pick frames (free): stratified by category, plus 3 held-out blocks; reuse earlier A outputs if the input is unchanged
    submit   build JSONL for frames still needing a teacher image, upload, create batch (PAID)
    poll     check batch state; when done, download, save images, log cost
    check    score every output (shift, edge keep, neon, OCR text); failures queue for the next submit (max 3 tries)
Writes data/teacher/full/{frames,out}/..., set.json, batches.jsonl, checks.json.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import pipeline.teacher.bakeoff as B
from pipeline.teacher.bakeoff_frames import crop

ROOT = Path("data/teacher/full")
FR, OUT = ROOT / "frames", ROOT / "out"
MODEL = "gemini-nano-banana-2.1"
PRICE = 0.0168  # batch, per 1K image
CAP_USD, MAX_TRIES, F, SEED = 7.00, 3, 1024, 7
API = "https://generativelanguage.googleapis.com"
TARGET = {"open water": 12, "shoreline": 75, "airport": 35, "dense city": 80, "neighbourhood": 98}
# held-out 2x3 blocks of 1024 frames (top-left canvas px): airfield, inner harbour, downtown
HOLDOUT = {"airfield": (-4096, -2048), "harbour": (-7168, -6144), "downtown": (-6144, -10240)}


def _crop_frame(m):
    for d, mode in (("color", "RGB"), ("height", "RGBA"), ("mask", "L")):
        crop(m["x"], m["y"], d, mode).save(FR / d / f"{m['name']}.png")


def _classify(xy):
    x, y = xy
    m = dict(name=f"c_{x}_{y}", x=x, y=y, w=F, h=F)
    _crop_frame(m)
    from pipeline.teacher import round2
    round2.ROOT = ROOT  # classify() reads frames/mask and frames/height under ROOT
    B.FR = FR
    return m, round2.classify(m)


def select():
    for d in ("color", "height", "mask"):
        (FR / d).mkdir(parents=True, exist_ok=True)
    shots = json.loads(Path("data/render/main/manifest.json").read_text())["manifests"][0]["shots"]
    have = {(s["x"], s["y"]) for s in shots}
    hold = {(bx + i * F, by + j * F): name for name, (bx, by) in HOLDOUT.items() for i in range(2) for j in range(3)}
    grid = sorted({(x + dx, y + dy) for x, y in have for dx in (0, F) for dy in (0, F)})
    cache = ROOT / "classes.json"
    classes = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [xy for xy in grid if f"{xy[0]},{xy[1]}" not in classes]
    if todo:
        print(f"classifying {len(todo)} candidate frames ...")
        with ProcessPoolExecutor(max_workers=8) as ex:
            for m, cat in ex.map(_classify, todo, chunksize=8):
                classes[f"{m['x']},{m['y']}"] = cat
        cache.write_text(json.dumps(classes))
    rng = np.random.default_rng(SEED)
    chosen = {xy: ("holdout:" + hold[xy]) for xy in hold}
    for cat, n in TARGET.items():
        pool = [tuple(map(int, k.split(","))) for k, c in classes.items() if c == cat]
        pool = [xy for xy in pool if xy not in chosen]
        rng.shuffle(pool)
        n_have = sum(1 for xy in hold if classes.get(f"{xy[0]},{xy[1]}") == cat)
        for xy in pool[:max(0, n - n_have)]:
            chosen[xy] = cat
    frames = []
    for (x, y), tag in sorted(chosen.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cat = classes.get(f"{x},{y}", "?")
        frames.append(dict(name=f"f{x:+06d}_{y:+06d}", x=x, y=y, w=F, h=F, tests=cat,
                           holdout=tag.split(":", 1)[1] if tag.startswith("holdout") else None))
    for m in frames:  # rename crops to their final names
        for d in ("color", "height", "mask"):
            src = FR / d / f"c_{m['x']}_{m['y']}.png"
            if src.exists():
                src.replace(FR / d / f"{m['name']}.png")
            elif not (FR / d / f"{m['name']}.png").exists():
                _crop_frame(m)
    for p in FR.glob("*/c_*.png"):
        p.unlink()
    B.FR = FR
    for m in frames:
        m["water"] = B.water_sentence(m)
    # reuse earlier gouache-A outputs (bake-off "gouache", round 2 "gouache_A") when the input crop is unchanged
    reused = 0
    for src_root, style in ((Path("data/teacher/bakeoff"), "gouache"), (Path("data/teacher/round2"), "gouache_A")):
        for m in json.loads((src_root / "frames.json").read_text()):
            out = src_root / "out" / MODEL / style / f"{m['name']}.png"
            if not out.exists():
                continue
            old = np.asarray(Image.open(src_root / "frames" / "color" / f"{m['name']}.png").convert("RGB"), np.int16)
            new = np.asarray(crop(m["x"], m["y"], "color", "RGB"), np.int16)
            if np.abs(old - new).max(-1).mean() > 0.5:  # cleaning changed this input: re-teach it
                continue
            name = f"{src_root.name}_{m['name']}"
            (OUT / name).parent.mkdir(parents=True, exist_ok=True)
            Image.open(out).save(OUT / f"{name}.png")
            for d in ("color", "height", "mask"):
                Image.open(src_root / "frames" / d / f"{m['name']}.png").save(FR / d / f"{name}.png")
            B.FR = src_root / "frames"
            ho = next((hn for hn, (bx, by) in HOLDOUT.items()
                       if m["x"] < bx + 2 * F and m["x"] + F > bx and m["y"] < by + 3 * F and m["y"] + F > by), None)
            frames.append(dict(name=name, x=m["x"], y=m["y"], w=F, h=F, tests=m.get("tests", ""), holdout=ho,
                               water=B.water_sentence(m), reused=True))
            B.FR = FR
            reused += 1
    (ROOT / "set.json").write_text(json.dumps(frames, indent=1))
    cats = {}
    for m in frames:
        cats[m["tests"] if not m.get("holdout") else "holdout"] = cats.get(m["tests"] if not m.get("holdout") else "holdout", 0) + 1
    print(f"{len(frames)} frames ({reused} reused): {cats}")


def refresh():
    """After re-cleaning: re-crop every frame from the clean render; frames whose input changed get their
    old output moved to out_stale/ (so `submit` re-teaches them) and any manual verdict archived."""
    frames = json.loads((ROOT / "set.json").read_text())
    man_p = Path("pipeline/teacher/manual_review.json")
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    stale = ROOT / "out_stale"
    stale.mkdir(exist_ok=True)
    changed = []
    for m in frames:
        new = {d: crop(m["x"], m["y"], d, mode) for d, mode in (("color", "RGB"), ("height", "RGBA"), ("mask", "L"))}
        old = np.asarray(Image.open(FR / "color" / f"{m['name']}.png").convert("RGB"), np.int16)
        diff = np.abs(np.asarray(new["color"], np.int16) - old).max(-1)
        if (diff > 12).mean() < 0.0005:  # < ~500 px visibly changed
            continue
        for d, im in new.items():
            im.save(FR / d / f"{m['name']}.png")
        o = OUT / f"{m['name']}.png"
        if o.exists():
            o.replace(stale / f"{m['name']}.png")
        if m["name"] in man:
            man.setdefault("_archived", {})[m["name"]] = man.pop(m["name"])
        changed.append((m["name"], round(float((diff > 12).mean()), 4)))
    man_p.write_text(json.dumps(man, indent=1))
    print(f"{len(changed)} frames changed input:", changed)


# ---------- batch API ----------
def _req(method, url, body=None, headers=None, raw=False):
    h = {"x-goog-api-key": B.key(), **(headers or {})}
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    if data is not None and "content-type" not in {k.lower() for k in h}:
        h["content-type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    with urllib.request.urlopen(req, timeout=600) as r:
        return r if raw else json.load(r)


def spent():
    p = ROOT / "batches.jsonl"
    return sum(json.loads(l).get("cost_usd", 0) for l in p.read_text().splitlines()) if p.exists() else 0.0


def tries(name):
    p = ROOT / "batches.jsonl"
    return sum(name in json.loads(l).get("keys", []) for l in p.read_text().splitlines()) if p.exists() else 0


def submit():
    frames = json.loads((ROOT / "set.json").read_text())
    checks = json.loads((ROOT / "checks.json").read_text()) if (ROOT / "checks.json").exists() else {}
    man_p = Path("pipeline/teacher/manual_review.json")
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    redo = {k for k, v in man.items() if isinstance(v, dict) and v.get("verdict") == "redo" and not v.get("submitted")}
    pending = [m for m in frames if m["name"] in redo or ((not (OUT / f"{m['name']}.png").exists() or checks.get(m["name"], {}).get("fail"))
               and tries(m["name"]) < MAX_TRIES)]
    if not pending:
        print("nothing to submit")
        return
    est = len(pending) * PRICE
    if spent() + est > CAP_USD:
        raise SystemExit(f"would exceed cap: spent ${spent():.2f} + ${est:.2f} > ${CAP_USD:.2f}")
    path = ROOT / f"batch_{int(time.time())}.jsonl"
    with open(path, "w") as f:
        for m in pending:
            extra = ""
            if checks.get(m["name"], {}).get("fail") == "text":
                # all lettering blank, incl. hold-short / runway text: post-processing paints real designators
                # real signs copied pixel-true are fine; only invented/garbled text fails (user, 2026-12-01)
                extra = (" Copy any existing sign or painted lettering exactly as it appears, same letters, place and "
                         "orientation, or leave it as a plain blank shape. Never add, invent or alter letters or numbers.")
                if tries(m["name"]) >= 2:  # copying failed twice: ask for blank shapes (designators are painted in post)
                    extra = (" Paint every sign, logo and piece of painted ground lettering (runway, taxiway and hold "
                             "markings included) as a plain blank shape of the same colour, size and position, with no "
                             "letters or numbers at all.")
            if m["name"] in redo:
                extra = man[m["name"]].get("prompt", extra)
            why = checks.get(m["name"], {}).get("fail") or ""
            if why == "invented" or "water" in why or "sand" in why or "land" in why:
                extra += (" Do not add any land, buildings, docks, roads or vegetation that are not in the image. Every "
                          "shoreline, beach, wet sand and water edge stays exactly where it is; open water stays open water.")
            prompt = f"{B.FIDELITY}{extra}\n{B.STYLES['gouache']}\n{m['water']}"
            img = base64.b64encode((FR / "color" / f"{m['name']}.png").read_bytes()).decode()
            f.write(json.dumps({"key": m["name"], "request": {
                "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/png", "data": img}}]}],
                "generationConfig": {"responseModalities": ["IMAGE"], "candidateCount": 1,
                                     "imageConfig": {"aspectRatio": "1:1", "imageSize": "1K"}}}}) + "\n")
    data = path.read_bytes()
    print(f"uploading {len(pending)} requests, {len(data) / 1e6:.0f} MB, est ${est:.2f}")
    start = _req("POST", f"{API}/upload/v1beta/files", {"file": {"display_name": path.name}}, raw=True, headers={
        "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(data)), "X-Goog-Upload-Header-Content-Type": "application/jsonl"})
    url = start.headers["x-goog-upload-url"]
    up = json.load(urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Length": str(len(data)), "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"}),
        timeout=1800))
    fname = up["file"]["name"]
    job = _req("POST", f"{API}/v1beta/models/{MODEL}:batchGenerateContent",
               {"batch": {"display_name": path.stem, "input_config": {"file_name": fname}}})
    rec = dict(t=time.time(), batch=job["name"], file=fname, keys=[m["name"] for m in pending],
               est_usd=round(est, 2), cost_usd=0.0, state="submitted")
    with open(ROOT / "batches.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    path.unlink()
    for k in redo:
        man[k]["submitted"] = job["name"]
    if redo:
        man_p.write_text(json.dumps(man, indent=1))
    print("submitted", job["name"])


def poll():
    p = ROOT / "batches.jsonl"
    recs = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    changed = False
    for r in recs:
        if r["state"] == "failed" or (r["state"] == "done" and r.get("images", 0) > 0):
            continue
        j = _req("GET", f"{API}/v1beta/{r['batch']}")
        state = (j.get("state") or j.get("metadata", {}).get("state") or "").replace("BATCH_STATE_", "JOB_STATE_")
        stats = j.get("batchStats") or j.get("metadata", {}).get("batchStats")
        print(r["batch"], state, stats or "")
        if state == "JOB_STATE_SUCCEEDED":
            dest = j.get("dest") or j.get("response") or j.get("metadata", {}).get("output", {})
            rf = dest.get("fileName") or dest.get("responsesFile") or dest.get("responses_file")
            dl = ROOT / f"results_{r['batch'].split('/')[-1]}.jsonl"
            if not dl.exists():
                # urllib returns an empty body for this endpoint (seen 2026-12-01); curl streams it fine
                import subprocess
                tmp = dl.with_suffix(".part")
                subprocess.run(["curl", "-sS", "-L", "--fail", "-o", str(tmp), "-H", "@-",
                                f"{API}/download/v1beta/{rf}:download?alt=media"],
                               input=f"x-goog-api-key: {B.key()}".encode(), check=True)
                if tmp.stat().st_size == 0:
                    raise SystemExit("empty download; re-run poll")
                tmp.replace(dl)
            ok = 0
            for line in open(dl):
                d = json.loads(line)
                key = d.get("key")
                parts = [pt for c in d.get("response", {}).get("candidates", []) for pt in c.get("content", {}).get("parts", [])
                         if "inlineData" in pt or "inline_data" in pt]
                if not key or not parts:
                    continue
                pt = parts[0].get("inlineData") or parts[0].get("inline_data")
                im = Image.open(io.BytesIO(base64.b64decode(pt["data"]))).convert("RGB")
                if im.size != (F, F):
                    im = im.resize((F, F), Image.LANCZOS)
                OUT.mkdir(parents=True, exist_ok=True)
                tmp = OUT / f"{key}.png.tmp"
                im.save(tmp, format="PNG")
                tmp.replace(OUT / f"{key}.png")
                ok += 1
            r.update(state="done", images=ok, cost_usd=round(ok * PRICE, 4))
            changed = True
            print(f"  downloaded {ok}/{len(r['keys'])} images, ${r['cost_usd']:.2f}")
        elif state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            r.update(state="failed", detail=str(j.get("error", ""))[:300])
            changed = True
    if changed:
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"spent so far ${spent():.2f}")


# ---------- checks ----------
_ocr = None


def text_boxes(path):
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    res, _ = _ocr(str(path))
    return [(t, float(s), tuple(np.mean(np.array(b, float), 0))) for b, t, s in (res or [])
            if float(s) > 0.75 and len(t.strip()) >= 3]


def faithful_text(out_boxes, in_boxes, max_px=12.0, min_sim=0.7):
    """Split output text into (faithful, invented). Faithful = the same words (allowing OCR noise) at the
    same spot in the input: real signs copied pixel-true and upright are fine (user, 2026-12-01)."""
    from difflib import SequenceMatcher

    norm = lambda t: "".join(ch for ch in t.upper() if ch.isalnum())
    ok, bad = [], []
    for t, sc, c in out_boxes:
        hit = any(np.hypot(c[0] - c2[0], c[1] - c2[1]) <= max_px and SequenceMatcher(None, norm(t), norm(t2)).ratio() >= min_sim
                  for t2, _, c2 in in_boxes)
        (ok if hit else bad).append((t, sc))
    return ok, bad


def struct_edges(g):
    """Long, smoothed edges only (roads, roofs, runways, shorelines): grass/bush texture is ignored,
    since repainting it as brush strokes is the intended style, not a geometry change."""
    import cv2
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 2.5), 30, 90)
    n, lab, st, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] >= 60
    return big[lab]


def _man():
    p = Path("pipeline/teacher/manual_review.json")
    return {k: v for k, v in (json.loads(p.read_text()) if p.exists() else {}).items() if not k.startswith("_")}


def check():
    import cv2

    frames = json.loads((ROOT / "set.json").read_text())
    res = {}
    for m in frames:
        p = OUT / f"{m['name']}.png"
        if not p.exists():
            continue
        a = cv2.cvtColor(cv2.imread(str(FR / "color" / f"{m['name']}.png")), cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(cv2.Sobel(a, cv2.CV_32F, 1, 1)), np.float32(cv2.Sobel(b, cv2.CV_32F, 1, 1)))
        ea, eb = B.edges(a), B.edges(b)
        keep = float((ea & (cv2.dilate(eb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).sum() / max(ea.sum(), 1))
        sa, sb = struct_edges(a), struct_edges(b)
        skeep = float((sa & (cv2.dilate(sb.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)).sum() / max(sa.sum(), 1))
        hsv = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2HSV)
        neon = float(((hsv[..., 1] > 200) & (hsv[..., 2] > 200)).mean())
        txt_ok, txt = faithful_text(text_boxes(p), text_boxes(FR / "color" / f"{m['name']}.png"))
        allow = [a.upper() for a in (_man().get(m["name"], {}).get("allow_text") or [])]
        txt_ok += [t for t in txt if any(a in t[0].upper().replace(" ", "") for a in allow)]
        txt = [t for t in txt if not any(a in t[0].upper().replace(" ", "") for a in allow)]
        if m["tests"] == "airport" or "runway" in m["name"]:
            txt = [t for t in txt if not all(ch in "0123456789LRC " for ch in t[0])]  # runway numbers are allowed
        featureless = ea.sum() < 2000  # open water: shift/edge scores are meaningless
        fail = None
        if not featureless and np.hypot(dx, dy) > 1.5:
            fail = "shift"
        elif sa.sum() > 5000 and skeep < 0.30:  # (2026-12-01: fine-edge keep < 0.55 was all false alarms)
            fail = "edges"
        elif sa.sum() < 2000 and sb.sum() > 6000:  # flat input (open water) but output full of structure
            fail = "invented"
        elif neon > 0.01:
            fail = "neon"
        elif txt:
            fail = "text"
        res[m["name"]] = dict(shift_px=round(float(np.hypot(dx, dy)), 2), edge_keep=round(keep, 3), struct_keep=round(skeep, 3), edges_in=int(sa.sum()), edges_out=int(sb.sum()), neon=round(neon, 4),
                              text=txt[:5], text_ok=txt_ok[:5], fail=fail, tries=tries(m["name"]))
    # manual verdicts from the map review (pipeline/teacher/manual_review.json) override the automatic checks
    man = json.loads(Path("pipeline/teacher/manual_review.json").read_text()) if Path("pipeline/teacher/manual_review.json").exists() else {}
    for k, v in man.items():
        if k in res and not k.startswith("_") and v.get("verdict") in ("reject", "keep"):
            res[k]["manual"] = v
            res[k]["fail"] = "manual: " + v["note"] if v["verdict"] == "reject" else None
    (ROOT / "checks.json").write_text(json.dumps(res, indent=1))
    fails = {k: v["fail"] for k, v in res.items() if v["fail"]}
    print(f"{len(res)} checked, {len(fails)} failing: " + json.dumps({f: sum(1 for v in fails.values() if v == f) for f in set(fails.values())}))
    for k, v in list(fails.items())[:15]:
        print("  ", k, v, res[k]["text"] if v == "text" else "")


if __name__ == "__main__":
    {"select": select, "refresh": refresh, "submit": submit, "poll": poll, "check": check}[sys.argv[1]]()
