"""Deep Zoom pyramid of the raw render, for browsing at full resolution.

    uv run --with pillow python -m pipeline.render.preview_dzi [render_dir] [out_dir]
    cd data/preview && python3 -m http.server 8765   ->  http://localhost:8765

Reads shots only (never writes into the render dir). Missing shots show as dark grey.
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

TILE = 512
SHOT = 2048
EXT = "jpg"

render_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/render/main")
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/preview")
shots = json.loads((render_dir / "manifest.json").read_text())["manifests"][0]["shots"]
results = json.loads((render_dir / "results.json").read_text())
X0, Y0 = min(s["x"] for s in shots), min(s["y"] for s in shots)
W = max(s["x"] for s in shots) + SHOT - X0
H = max(s["y"] for s in shots) + SHOT - Y0
MAXL = math.ceil(math.log2(max(W, H)))
by_pos = {((s["x"] - X0) // SHOT, (s["y"] - Y0) // SHOT): s["id"] for s in shots if results.get(s["id"], {}).get("ok")}
files = out_dir / "tiles_files"


def level_size(l):
    f = 2 ** (MAXL - l)
    return math.ceil(W / f), math.ceil(H / f)


def top_level_shot(pos):
    """Cut one 2048 shot into 16 full-res tiles."""
    sx, sy = pos
    im = Image.open(render_dir / "color" / f"{by_pos[pos]}.png").convert("RGB")
    d = files / str(MAXL)
    k = SHOT // TILE
    for j in range(k):
        for i in range(k):
            im.crop((i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE)).save(d / f"{sx * k + i}_{sy * k + j}.{EXT}", quality=90)


def down_tile(args):
    l, c, r = args
    w, h = level_size(l)
    tw, th = min(TILE, w - c * TILE), min(TILE, h - r * TILE)
    canvas = Image.new("RGB", (tw * 2, th * 2), (40, 40, 40))
    src = files / str(l + 1)
    for dj in range(2):
        for di in range(2):
            p = src / f"{2 * c + di}_{2 * r + dj}.{EXT}"
            if p.exists():
                canvas.paste(Image.open(p), (di * TILE, dj * TILE))
    canvas.resize((tw, th), Image.LANCZOS).save(files / str(l) / f"{c}_{r}.{EXT}", quality=90)


def main():
    for l in range(MAXL + 1):
        (files / str(l)).mkdir(parents=True, exist_ok=True)
    print(f"canvas {W} x {H} px, {len(by_pos)} shots, levels 0..{MAXL}")
    with ProcessPoolExecutor() as ex:
        list(ex.map(top_level_shot, by_pos, chunksize=4))
        for l in range(MAXL - 1, -1, -1):
            w, h = level_size(l)
            jobs = [(l, c, r) for r in range(math.ceil(h / TILE)) for c in range(math.ceil(w / TILE))]
            list(ex.map(down_tile, jobs, chunksize=16))
    (out_dir / "tiles.dzi").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?><Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="{EXT}" Overlap="0" TileSize="{TILE}"><Size Width="{W}" Height="{H}"/></Image>')
    (out_dir / "index.html").write_text(INDEX.replace("__W__", str(W)).replace("__H__", str(H)).replace("__N__", str(len(by_pos))))
    print(f"wrote {out_dir}/index.html")


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Logan render</title>
<style>
  :root { --bg:#0f1720; --fg:#e6edf3; --muted:#8b98a5; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:13px/1.4 system-ui,sans-serif; }
  #v { position:absolute; inset:0; }
  #hud { position:absolute; left:12px; top:12px; background:rgba(15,23,32,.85); padding:8px 12px; border-radius:8px; pointer-events:none; }
  #hud b { font-weight:600 } #hud span { color:var(--muted) }
  #layers { position:absolute; right:12px; top:12px; background:rgba(15,23,32,.85); padding:8px 12px; border-radius:8px; display:none; }
  #layers label { display:flex; gap:8px; align-items:center; margin:4px 0; cursor:pointer; }
  #layers input[type=range] { width:140px; }
  .tframe { outline:2px solid rgba(255,200,90,.9); pointer-events:none; }
  .tframe.ho { outline-color:rgba(120,200,255,.95); outline-style:dashed; }
  .rframe { outline:6px solid #ff3030; pointer-events:none; }
  .rframe span { position:absolute; left:0; top:0; background:#ff3030; color:#fff; font:600 12px system-ui,sans-serif; padding:2px 6px; white-space:nowrap; }
  @media (max-width:600px) { #layers { top:auto; bottom:12px; right:12px; left:12px; } }
</style></head><body>
<div id="v"></div>
<div id="hud"><b>Tiny Logan: raw render</b> <span>· heading 270° · 0.23 m/px · __W__ × __H__ px · __N__ shots</span><br><span id="z">scroll or pinch to zoom</span></div>
<div id="layers">
  <label><input type="checkbox" id="tOn" checked> Teacher images <span id="tN"></span> <span style="opacity:.6">(T)</span></label>
  <label>opacity <input type="range" id="tOp" min="0" max="100" value="100"></label>
  <label><input type="checkbox" id="rOn" checked> <span style="color:#ff6060">Rejected</span> <span id="rN"></span> <span style="opacity:.6">(R)</span></label>
  <label><input type="checkbox" id="tBox"> frame outlines <span style="opacity:.6">(blue dashed = held out)</span></label>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  const v = OpenSeadragon({ id: 'v', tileSources: 'tiles.dzi', prefixUrl: 'https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/images/',
    maxZoomPixelRatio: 4, imageSmoothingEnabled: false, showNavigator: true, navigatorPosition: 'BOTTOM_RIGHT',
    visibilityRatio: 0.5, animationTime: 0.6 });
  const z = document.getElementById('z');
  // optional layer: passed teacher images (pipeline/teacher/overlay_dzi.py), same canvas as the render
  fetch('overlay_teacher/frames.json').then(r => r.ok ? r.json() : null).then(fr => {
    if (!fr) return;
    const $ = id => document.getElementById(id);
    $('layers').style.display = 'block'; $('tN').textContent = `(${fr.length})`;
    let layer = null, boxes = [];
    v.addTiledImage({ tileSource: 'overlay_teacher/tiles.dzi', x: 0, width: 1, success: e => { layer = e.item; } });
    const W = __W__;
    const show = () => { if (layer) layer.setOpacity($('tOn').checked ? $('tOp').value / 100 : 0); };
    $('tOn').onchange = show; $('tOp').oninput = () => { $('tOn').checked = true; show(); };
    $('tBox').onchange = () => {
      if ($('tBox').checked) boxes = fr.map(f => { const el = document.createElement('div');
        el.className = 'tframe' + (f.ho ? ' ho' : ''); el.title = f.n;
        v.addOverlay(el, new OpenSeadragon.Rect(f.x / W, f.y / W, f.w / W, f.h / W)); return el; });
      else { boxes.forEach(el => v.removeOverlay(el)); boxes = []; }
    };
    addEventListener('keydown', e => { if (e.key === 't' || e.key === 'T') { $('tOn').checked = !$('tOn').checked; show(); }
                                       if (e.key === 'r' || e.key === 'R') { $('rOn').checked = !$('rOn').checked; $('rOn').onchange(); } });
    // rejected frames: their own layer, always outlined in red with the failed check
    fetch('overlay_teacher_rejected/frames.json').then(r => r.ok ? r.json() : []).then(rf => {
      $('rN').textContent = `(${rf.length})`;
      if (!rf.length) return;
      let rl = null, rb = [];
      v.addTiledImage({ tileSource: 'overlay_teacher_rejected/tiles.dzi', x: 0, width: 1, success: e => { rl = e.item; } });
      const draw = on => {
        rb.forEach(el => v.removeOverlay(el)); rb = [];
        if (rl) rl.setOpacity(on ? 1 : 0);
        if (on) rb = rf.map(f => { const el = document.createElement('div'); el.className = 'rframe'; el.title = f.n;
          el.innerHTML = `<span>rejected: ${f.fail}</span>`;
          v.addOverlay(el, new OpenSeadragon.Rect(f.x / W, f.y / W, f.w / W, f.h / W)); return el; });
      };
      $('rOn').onchange = () => draw($('rOn').checked);
      draw(true);
    });
  });
  v.addHandler('zoom', () => {
    const r = v.viewport.viewportToImageZoom(v.viewport.getZoom(true));
    z.textContent = `zoom ${(r * 100).toFixed(0)}% of native` + (r >= 1 ? ' (full resolution)' : '');
  });
</script></body></html>
"""

if __name__ == "__main__":
    main()
