"""Preview of the full-map run so far: block cores (latent previews) over the full-res render, deep zoom.

    PYTHONPATH=. uv run --with torch --with numpy --with pillow python -m pipeline.sample.full_preview
    ->  http://127.0.0.1:8765/dev/full/

Same OpenSeadragon viewer as the landing page (pipeline/render/preview_dzi.py, whose ../render/tiles.dzi is the render
layer); the sample sits on top with a swipe bar and opacity. Needs the finished blocks copied from scratch into data/sample/full/blocks/<id>/{core.pt,log.json}. Previews are
1/16 scale (1 px per latent cell, linear RGB fit, see latent_preview.py). Also prints the block-to-block seam
scores (step across the block edge / mean step on nearby lines; ~1 = invisible).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.sample import latent_preview as LP

BASE = Path("data/sample/full")
OUT = Path("data/preview/dev/full")


def seam(o, pos, a0, a1, vertical):
    d = (lambda k: np.abs(o[a0:a1, k] - o[a0:a1, k - 1]).mean()) if vertical else \
        (lambda k: np.abs(o[k, a0:a1] - o[k - 1, a0:a1]).mean())
    near = [d(pos + k) for k in list(range(-18, -2)) + list(range(3, 19))]
    return d(pos) / np.mean(near)


def main():
    meta = json.loads((BASE / "blocks.json").read_text())
    c = meta["canvas"]
    W, H = c["w"] // 16, c["h"] // 16
    A, _ = LP.fit(*LP.FIT)
    out = np.zeros((H, W, 4), np.uint8)  # alpha 0 = pending: the render shows through
    done, info = set(), []
    for b in meta["blocks"]:
        pt = BASE / "blocks" / b["id"] / "core.pt"
        if not pt.exists():
            continue
        jpg = pt.with_suffix(".jpg")
        if not jpg.exists() or jpg.stat().st_mtime < pt.stat().st_mtime:
            LP.preview(A, pt)
        x, y, w, h = [v // 16 for v in b["core"]]
        out[y:y + h, x:x + w] = np.asarray(Image.open(jpg).convert("RGBA"))
        done.add(b["id"])
        lg = json.loads((pt.parent / "log.json").read_text())
        info.append(f"{b['id']} {(lg['encode_s'] + sum(lg['step_s'])) / 60:.0f} min")
    o = out[..., :3].astype(float).mean(2)
    for b in meta["blocks"]:
        if b["id"] not in done:
            continue
        x, y, w, h = [v // 16 for v in b["core"]]
        r, d = f"b{b['by']}{b['bx'] + 1}", f"b{b['by'] + 1}{b['bx']}"
        if r in done:
            print(f"{b['id']}|{r} seam {seam(o, x + w, y, y + h, True):.2f}")
        if d in done:
            print(f"{b['id']}/{d} seam {seam(o, y + h, x, x + w, False):.2f}")
    OUT.mkdir(parents=True, exist_ok=True)  # keeps sample.dzi from full_dzi.py
    full = (OUT / "sample.dzi").exists()
    Image.fromarray(out).save(OUT / "sample.webp", quality=90)
    blocks = [dict(id=b["id"], p=b["phase"], r=b["core"], done=b["id"] in done) for b in meta["blocks"]]
    page = PAGE.replace("__W__", str(c["w"])).replace("__BLOCKS__", json.dumps(blocks)).replace(
        "__INFO__", "full-res decode" if full else f"{len(done)}/{len(meta['blocks'])} blocks, 1/16 latent preview").replace(
        "__SRC__", "'sample.dzi'" if full else "{ type: 'image', url: 'sample.webp', buildPyramid: true }")
    (OUT / "index.html").write_text(page)
    print(f"{len(done)}/{len(meta['blocks'])} blocks -> {OUT / 'index.html'}  (http://127.0.0.1:8765/dev/full/)")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Logan Full Run</title>
<style>
  :root { --bg:#0f1720; --fg:#e6edf3; --muted:#8b98a5; --accent:#ffc85a; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:13px/1.4 system-ui,sans-serif; overflow:hidden; }
  #v { position:absolute; inset:0; }
  .panel { position:absolute; background:rgba(15,23,32,.85); padding:8px 12px; border-radius:8px; }
  #hud { left:12px; top:56px; pointer-events:none; } #hud b { font-weight:600 } #hud span { color:var(--muted) }
  #ctl { right:12px; top:12px; }
  #ctl label { display:flex; gap:8px; align-items:center; margin:4px 0; cursor:pointer; }
  #ctl input[type=range] { width:140px; }
  #bar { position:absolute; top:0; bottom:0; width:24px; margin-left:-12px; cursor:ew-resize; z-index:5; touch-action:none; }
  #bar::after { content:""; position:absolute; left:11px; top:0; bottom:0; width:2px; background:var(--accent); box-shadow:0 0 4px #000a; }
  #bar i { position:absolute; top:50%; left:2px; width:20px; height:20px; margin-top:-10px; border-radius:50%; background:var(--accent); }
  .tag { position:absolute; bottom:12px; padding:2px 8px; border-radius:4px; background:#000a; color:var(--fg); font-size:12px; z-index:4; pointer-events:none; }
  .blk { outline:1px dashed rgba(255,200,90,.7); pointer-events:none; }
  .blk.todo { outline-color:rgba(150,165,180,.5); background:rgba(15,23,32,.25); }
  .blk span { position:absolute; left:4px; top:4px; background:#000a; color:var(--accent); font:600 12px system-ui,sans-serif; padding:1px 6px; border-radius:4px; }
  .blk.todo span { color:var(--muted); }
  @media (max-width:600px) { #ctl { top:auto; bottom:12px; left:12px; right:12px; } }
</style></head><body>
<div id="v"></div>
<div id="bar"><i></i></div>
<div class="tag" id="tl">render</div><div class="tag" id="tr">MultiDiffusion</div>
<div class="panel" id="hud"><b>Tiny Logan: full run</b> <span>· __INFO__ · pending blocks show the render</span><br>
  <span id="z">scroll or pinch to zoom · drag the yellow bar to swipe</span></div>
<div class="panel" id="ctl">
  <label><input type="checkbox" id="sOn" checked> MultiDiffusion <span style="opacity:.6">(space)</span></label>
  <label>opacity <input type="range" id="op" min="0" max="100" value="100"></label>
  <label><input type="checkbox" id="swipe" checked> swipe bar <span style="opacity:.6">(W)</span></label>
  <label><input type="checkbox" id="bOn" checked> block outlines <span style="opacity:.6">(B)</span></label>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  const $ = id => document.getElementById(id), W = __W__, BLOCKS = __BLOCKS__;
  const v = OpenSeadragon({ id: 'v', tileSources: '../render/tiles.dzi', prefixUrl: 'https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/images/',
    maxZoomPixelRatio: 4, showNavigator: true, navigatorPosition: 'BOTTOM_RIGHT', visibilityRatio: 0.5, animationTime: 0.6 });
  let S = null, bx = 0.5, boxes = [];
  v.addTiledImage({ tileSource: __SRC__, x: 0, width: 1,
    success: e => { S = e.item; upd(); } });
  function upd() {
    if (!S) return;
    S.setOpacity($('sOn').checked ? $('op').value / 100 : 0);
    const sw = $('swipe').checked && $('sOn').checked, w = v.container.clientWidth, px = bx * w;
    $('bar').style.display = sw ? 'block' : 'none'; $('bar').style.left = px + 'px';
    $('tl').style.display = $('tr').style.display = sw ? 'block' : 'none';
    $('tl').style.right = (w - px + 10) + 'px'; $('tr').style.left = (px + 10) + 'px';
    if (!sw) { S.setClip(null); return; }
    const sz = S.getContentSize(), a = S.viewerElementToImageCoordinates(new OpenSeadragon.Point(px, 0)).x;
    S.setClip(new OpenSeadragon.Rect(Math.max(0, a), 0, sz.x, sz.y));  // sample right of the bar, render left
  }
  function outlines() {
    boxes.forEach(el => v.removeOverlay(el)); boxes = [];
    if (!$('bOn').checked) return;
    for (const b of BLOCKS) { const el = document.createElement('div'); el.className = 'blk' + (b.done ? '' : ' todo');
      el.innerHTML = `<span>${b.id} · p${b.p}${b.done ? '' : ' · pending'}</span>`;
      v.addOverlay(el, new OpenSeadragon.Rect(b.r[0] / W, b.r[1] / W, b.r[2] / W, b.r[3] / W)); boxes.push(el); }
  }
  v.addHandler('animation', upd); v.addHandler('resize', upd); v.addHandler('open', outlines);
  const bar = $('bar'), move = e => { bx = Math.max(0, Math.min(1, e.clientX / v.container.clientWidth)); upd(); };
  bar.addEventListener('pointerdown', e => { bar.setPointerCapture(e.pointerId); e.stopPropagation(); });
  bar.addEventListener('pointermove', e => { if (e.buttons) move(e); });
  $('sOn').onchange = upd; $('op').oninput = () => { $('sOn').checked = true; upd(); }; $('swipe').onchange = upd; $('bOn').onchange = outlines;
  v.addHandler('zoom', () => { const r = v.viewport.viewportToImageZoom(v.viewport.getZoom(true));
    $('z').textContent = `zoom ${(r * 100).toFixed(r < .1 ? 1 : 0)}% of full res · drag the yellow bar to swipe`; });
  addEventListener('keydown', e => { const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); $('sOn').checked = !$('sOn').checked; upd(); }
    if (k === 'w') { $('swipe').checked = !$('swipe').checked; upd(); }
    if (k === 'b') { $('bOn').checked = !$('bOn').checked; outlines(); } });
</script></body></html>
"""


if __name__ == "__main__":
    main()
