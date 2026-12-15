"""The preview site's two hand-made pages: / (the finished map) and /dev/ (index of every development page).

    PYTHONPATH=. uv run python -m pipeline.post.site              # / is Boston (home=bos, the default)
    home=pvd PYTHONPATH=. uv run python -m pipeline.post.site     # / is Providence (Brown in gouache)
    cd data/preview && python3 -m http.server 8765   ->  http://127.0.0.1:8765/  and  /dev/

- /            data/preview/index.html: one finished map alone, no buttons, mini-map or text. The env var `home`
               (lowercase: $HOME is the shell's home folder) picks it, see HOMES: bos = map/sample.dzi (full_dzi on
               data/sample/north/tiles_tone, the map with the Cambridge rows), pvd = dev/brown-gouache/sample.dzi.
- /dev/        data/preview/dev/index.html: a card per page under dev/ (PAGES below, newest first; any other dev/*/
               page is listed too, untitled pages by folder name).
Every viewer script writes under data/preview/dev/<name>/; rerun this after adding one.
"""

from __future__ import annotations

import html
import os
import re
from datetime import datetime
from pathlib import Path

ROOT = Path("data/preview")
DEV = ROOT / "dev"

# folder: (title, what it shows, date it was made)
PAGES = {
    "boston-border": ("Boston with a painted border", "The full Boston map (with Cambridge) fading into a loose wash, a "
                      "pencil underdrawing and bare paper, from one coarse (1.84 m/px, 16 shots) render. Local "
                      "filters only. 63488 × 59392 px.", "2026-12-15"),
    "brown-border": ("Brown with a painted border", "Prototype border: the gouache map, untouched, continued in the "
                     "colour-matched render at full resolution, which stops at a ragged paint edge (water stays blue much further) "
                     "under a pencil drawing, then bare paper. Local render and filters only. 16384 × 16384 px.", "2026-12-15"),
    "brown-gouache": ("Brown in gouache", "The north-facing Brown / College Hill render through the gouache LoRA in one "
                      "MultiDiffusion region (242 windows, 39 min on one A6000), with a swipe bar against the render. "
                      "8192 × 8192 px.", "2026-12-13"),
    "providence-north": ("Providence render, looking north", "The same Brown / College Hill render with the camera "
                         "looking north instead of west. 4 × 4 shots, 8192 × 8192 px.", "2026-12-13"),
    "providence": ("Providence render", "Brown's campus and College Hill: the cleaned 3D render alone, same camera angle "
                   "and scale as Boston, centred on the Main Green. 4 × 4 shots, 8192 × 8192 px.", "2026-12-13"),
    "full-render-new": ("Full map with Cambridge", "The finished map extended 4 rows north to Cambridge and Harvard: "
                        "a patch pass drew the new rows and re-drew the old top edge, then the water tone fix. "
                        "Swipe bar against the render. 47104 × 43008 px. Same tiles as /.", "2026-12-11"),
    "render-north": ("Render with the north rows", "The cleaned render alone, no generated images: the old 391 shots "
                     "(with the sea fill) plus 4 new rows on top that reach Cambridge and Harvard. 47104 × 43008 px.",
                     "2026-12-11"),
    "full_tone": ("Full run, seams redrawn", "The finished map: the seam + sea patch pass and the water tone fix, "
                  "with a swipe bar against the render and the block outlines. Was / until the Cambridge rows.", "2026-12-10"),
    "full": ("Full run, first decode", "The 30 MultiDiffusion blocks as first decoded: 1–2 px zigzag on block edges, "
             "per-block water tone, blotchy filler sea. Swipe bar against the render.", "2026-12-04"),
    "seafill": ("Render with sea fill", "The cleaned render after sea_fill.py replaced the flat filler sea with "
                "photo water.", "2026-12-04"),
    "sample": ("Sampler pilot", "First MultiDiffusion pilot on the harbour crop: render, sample and solo baseline.",
               "2026-12-03"),
    "lora": ("LoRA samples", "Sample images from the gouache LoRA checkpoints, side by side.", "2026-12-03"),
    "render": ("Cleaned render", "The cleaned 3D render the map is drawn from, with the teacher frames as layers "
               "(rejected frames in red) and a select mode for frames.", "2026-12-01"),
    "teacher": ("Teacher full set", "Every teacher frame: input next to its gouache A painting; red = check failed.",
                "2026-12-01"),
    "round2": ("Teacher round 2", "Second teacher bake-off: scenes by model/style version.", "2026-12-01"),
    "bakeoff": ("Teacher bake-off", "First teacher bake-off: scenes by 6 model/style versions.", "2026-12-01"),
}


def size(p):
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return f"{n / 1e9:.1f} GB" if n > 1e9 else f"{n / 1e6:.0f} MB"


def where(n):
    """Size of a page folder; pages whose tiles live in /map/ (the finished map) say so."""
    if "../../map/" in (DEV / n / "index.html").read_text():
        return f"tiles in /map/ ({size(ROOT / 'map')})"
    return size(DEV / n)


def cards():
    found = sorted(d.name for d in DEV.iterdir() if (d / "index.html").exists())
    rows = []
    for name in found:
        if name in PAGES:
            t, d, when = PAGES[name]
        else:
            m = re.search(r"<title>([^<]*)", (DEV / name / "index.html").read_text())
            t, d = (m.group(1) if m else name), ""
            when = datetime.fromtimestamp((DEV / name / "index.html").stat().st_mtime).strftime("%Y-%m-%d")
        rows.append((when, name, t, d))
    rows.sort(key=lambda r: (r[0], -list(PAGES).index(r[1]) if r[1] in PAGES else 0), reverse=True)
    return "\n".join(
        f'<a class="card" href="{n}/"><div class="top"><b>{html.escape(t)}</b><time>{w}</time></div>'
        f'<p>{html.escape(d)}</p><span class="path">/dev/{n}/ · {where(n)}</span></a>' for w, n, t, d in rows)


# home=<key>: which map / shows (dzi under data/preview, page title)
HOMES = {"bos": ("map/sample.dzi", "Tiny Logan"), "pvd": ("dev/brown-gouache/sample.dzi", "Tiny Providence")}


def main():
    home = os.environ.get("home", "bos").lower()
    if home not in HOMES:
        raise SystemExit(f"home={home!r}: use one of {', '.join(HOMES)}")
    src, title = HOMES[home]
    dzi = (ROOT / src).read_text()
    w, h = (int(v) for v in re.search(r'Width="(\d+)" Height="(\d+)"', dzi).groups())
    hv = int((ROOT / src).stat().st_mtime)  # cache-buster: OSD carries ?v= onto every tile URL
    (ROOT / "index.html").write_text(MAP.replace("map/sample.dzi", f"{src}?v={hv}").replace("<title>Tiny Logan</title>", f"<title>{title}</title>"))
    v = int((ROOT / "map" / "sample.dzi").stat().st_mtime)
    for d in DEV.iterdir():  # dev pages showing the same tiles
        f = d / "index.html"
        if f.exists() and "../../map/sample.dzi" in f.read_text():
            f.write_text(re.sub(r"\.\./\.\./map/sample\.dzi(\?v=\d+)?", f"../../map/sample.dzi?v={v}", f.read_text()))
    (DEV / "index.html").write_text(INDEX.replace("__CARDS__", cards()))
    print(f"wrote {ROOT / 'index.html'} (home={home}: {src}, {w} x {h}) and {DEV / 'index.html'}")


MAP = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Logan</title>
<style>
  html,body { margin:0; height:100%; background:#0f1720; overflow:hidden; }
  #v { position:absolute; inset:0; }
</style></head><body>
<div id="v"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  OpenSeadragon({ id: 'v', tileSources: 'map/sample.dzi', showNavigationControl: false, showNavigator: false,
    maxZoomPixelRatio: 4, visibilityRatio: 0.5, animationTime: 0.6 });
</script></body></html>
"""

INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Logan Dev</title>
<style>
  :root { --bg:#0f1720; --card:#16212d; --line:#26344a; --fg:#e6edf3; --muted:#8b98a5; --accent:#ffc85a; }
  html,body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,sans-serif; }
  main { max-width:960px; margin:0 auto; padding:32px 16px 48px; }
  h1 { font-size:22px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 24px; } .sub a { color:var(--accent); }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); gap:12px; }
  .card { display:flex; flex-direction:column; gap:6px; background:var(--card); border:1px solid var(--line); border-radius:10px;
    padding:14px 16px; color:inherit; text-decoration:none; }
  .card:hover { border-color:var(--accent); }
  .top { display:flex; justify-content:space-between; gap:12px; align-items:baseline; }
  time, .path { color:var(--muted); font-size:12px; } .path { margin-top:auto; font-family:ui-monospace,Menlo,monospace; }
  p { margin:0; color:#c3ccd5; }
</style></head><body><main>
<h1>Tiny Logan: development pages</h1>
<p class="sub">Every preview made along the way, newest first. The finished map is at <a href="../">/</a>.</p>
<div class="grid">
__CARDS__
</div></main></body></html>
"""

if __name__ == "__main__":
    main()
