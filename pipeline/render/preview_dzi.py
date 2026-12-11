"""Deep Zoom pyramid of the raw render, for browsing at full resolution.

    uv run --with pillow python -m pipeline.render.preview_dzi [render_dir] [out_dir]
    cd data/preview && python3 -m http.server 8765   ->  http://localhost:8765/dev/render/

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
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/preview/dev/render")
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


INDEX = r"""<!doctype html>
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
  .sframe { outline:6px solid #2ee6d6; pointer-events:none; }
  .sframe span { position:absolute; right:0; bottom:0; background:#2ee6d6; color:#06201e; font:600 12px system-ui,sans-serif; padding:2px 6px; white-space:nowrap; }
  body.selecting #v { cursor:crosshair; }
  #notesBox { position:absolute; left:12px; bottom:12px; width:min(720px, calc(100vw - 24px)); height:220px; display:none; flex-direction:column;
    background:rgba(15,23,32,.92); border-radius:8px; padding:8px; box-sizing:border-box; resize:both; overflow:hidden; }
  #notesBox .bar { display:flex; gap:8px; align-items:center; margin-bottom:6px; }
  #notesBox button { background:#2a3644; color:var(--fg); border:1px solid #3d4b5c; border-radius:6px; padding:3px 10px; cursor:pointer; font:inherit; }
  #notesBox button:hover { background:#354457; }
  #notes { flex:1; width:100%; box-sizing:border-box; background:#0b1118; color:var(--fg); border:1px solid #2a3644; border-radius:6px;
    font:12px/1.5 ui-monospace,Menlo,monospace; padding:6px; resize:none; white-space:pre; overflow:auto; }
  @media (max-width:600px) { #layers { top:auto; bottom:12px; right:12px; left:12px; } }
</style></head><body>
<div id="v"></div>
<div id="hud"><b>Tiny Logan: raw render</b> <span>· heading 270° · 0.23 m/px · __W__ × __H__ px · __N__ shots</span><br><span id="z">scroll or pinch to zoom</span></div>
<div id="layers">
  <label><input type="checkbox" id="tOn" checked> Teacher images <span id="tN"></span> <span style="opacity:.6">(T)</span></label>
  <label>opacity <input type="range" id="tOp" min="0" max="100" value="100"></label>
  <label><input type="checkbox" id="rOn" checked> <span style="color:#ff6060">Rejected</span> <span id="rN"></span> <span style="opacity:.6">(R)</span></label>
  <label><input type="checkbox" id="sOn"> <b>Select mode</b> <span style="opacity:.6">(S) · click frames</span></label>
  <label><input type="checkbox" id="tBox"> frame outlines <span style="opacity:.6">(blue dashed = held out)</span></label>
</div>
<div id="notesBox">
  <div class="bar"><b>Selected frames</b> <span id="sN"></span><span style="flex:1"></span>
    <button id="copy">Copy</button><button id="clear">Clear</button></div>
  <textarea id="notes" spellcheck="false" placeholder="Turn on Select mode and click frames. Each one adds a line; write your verdict and notes on it, then Copy and paste it to Claude. Delete a line to unselect."></textarea>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>
  const v = OpenSeadragon({ id: 'v', tileSources: 'tiles.dzi', prefixUrl: 'https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/images/',
    maxZoomPixelRatio: 4, imageSmoothingEnabled: false, showNavigator: true, navigatorPosition: 'BOTTOM_RIGHT',
    visibilityRatio: 0.5, animationTime: 0.6 });
  const z = document.getElementById('z');
  // optional layers: passed + rejected teacher images (pipeline/teacher/overlay_dzi.py), same canvas as the render
  const $ = id => document.getElementById(id), W = __W__;
  const get = u => fetch(u).then(r => r.ok ? r.json() : []).catch(() => []);
  Promise.all([get('overlay_teacher/frames.json'), get('overlay_teacher_rejected/frames.json')]).then(([fr, rf]) => {
    if (!fr.length && !rf.length) return;
    $('layers').style.display = 'block'; $('tN').textContent = `(${fr.length})`; $('rN').textContent = `(${rf.length})`;
    const rect = f => new OpenSeadragon.Rect(f.x / W, f.y / W, f.w / W, f.h / W);
    const box = (f, cls, html) => { const el = document.createElement('div'); el.className = cls; el.title = f.n;
      if (html) el.innerHTML = html; v.addOverlay(el, rect(f)); return el; };
    let tl = null, rl = null, tb = [], rb = [];
    v.addTiledImage({ tileSource: 'overlay_teacher/tiles.dzi', x: 0, width: 1, success: e => { tl = e.item; show(); } });
    if (rf.length) v.addTiledImage({ tileSource: 'overlay_teacher_rejected/tiles.dzi', x: 0, width: 1, success: e => { rl = e.item; showR(); } });
    const show = () => { if (tl) tl.setOpacity($('tOn').checked ? $('tOp').value / 100 : 0); };
    const showR = () => { rb.forEach(el => v.removeOverlay(el)); rb = [];
      if (rl) rl.setOpacity($('rOn').checked ? 1 : 0);
      if ($('rOn').checked) rb = rf.map(f => box(f, 'rframe', `<span>rejected: ${f.fail}</span>`)); };
    $('tOn').onchange = show; $('tOp').oninput = () => { $('tOn').checked = true; show(); };
    $('rOn').onchange = showR; showR();
    $('tBox').onchange = () => { tb.forEach(el => v.removeOverlay(el)); tb = [];
      if ($('tBox').checked) tb = fr.map(f => box(f, 'tframe' + (f.ho ? ' ho' : ''))); };

    // ---- selection: click frames in Select mode; notes box lists them for copy/paste ----
    const all = [...rf.map(f => ({ ...f, st: 'rejected' })), ...fr.map(f => ({ ...f, st: 'passed' }))];
    const sel = new Map();  // name -> overlay element
    const line = f => `${f.n} | ${f.st}${f.fail ? ' (' + f.fail + ')' : ''} | ${f.ho ? 'holdout:' + f.ho : (f.cat || '-')}`
      + ` | shift ${f.shift ?? '-'}px struct ${f.struct ?? '-'}` + (f.txt && f.txt.length ? ` | text: ${f.txt.join(', ')}` : '')
      + ` | canvas ${f.cx},${f.cy} | my verdict: ?  notes: `;
    const ta = $('notes'), KEY = 'tl-teacher-notes';
    try { ta.value = localStorage.getItem(KEY) || ''; } catch (e) {}
    const save = () => { try { localStorage.setItem(KEY, ta.value); } catch (e) {} };
    const lines = () => ta.value.split('\n').filter(l => l.trim());
    const mark = n => { const f = all.find(f => f.n === n); if (f && !sel.has(n)) sel.set(n, box(f, 'sframe', `<span>${n}</span>`)); };
    lines().forEach(l => mark(l.split(' | ')[0].trim()));  // restore highlights for saved notes
    const count = () => { $('sN').textContent = `${sel.size} selected`; };
    const toggle = f => {
      if (sel.has(f.n)) { v.removeOverlay(sel.get(f.n)); sel.delete(f.n);
        ta.value = lines().filter(l => l.split(' | ')[0].trim() !== f.n).join('\n') + '\n'; }
      else { mark(f.n); ta.value = lines().concat(line(f)).join('\n') + '\n'; }
      ta.value = ta.value.replace(/^\n$/, ''); save(); count();
    };
    ta.oninput = () => { save();  // deleting a line in the box unselects that frame
      const keep = new Set(lines().map(l => l.split(' | ')[0].trim()));
      [...sel.keys()].forEach(n => { if (!keep.has(n)) { v.removeOverlay(sel.get(n)); sel.delete(n); } }); count(); };
    count();
    const setMode = on => { $('sOn').checked = on; $('notesBox').style.display = on || sel.size ? 'flex' : 'none';
      document.body.classList.toggle('selecting', on); };
    $('sOn').onchange = () => setMode($('sOn').checked); setMode(false); if (sel.size) $('notesBox').style.display = 'flex';
    v.addHandler('canvas-click', e => {
      if (!$('sOn').checked || !e.quick) return;
      e.preventDefaultAction = true;  // no click-to-zoom while selecting
      const p = v.viewport.pointFromPixel(e.position), x = p.x * W, y = p.y * W;
      const vis = f => f.st === 'rejected' ? $('rOn').checked : $('tOn').checked;
      const hit = all.filter(f => vis(f) && x >= f.x && x < f.x + f.w && y >= f.y && y < f.y + f.h);
      if (hit.length) toggle(hit[0]);
    });
    $('copy').onclick = () => { ta.select(); (navigator.clipboard ? navigator.clipboard.writeText(ta.value) : Promise.reject())
      .then(() => { $('copy').textContent = 'Copied'; setTimeout(() => $('copy').textContent = 'Copy', 1200); })
      .catch(() => document.execCommand('copy')); };
    $('clear').onclick = () => { sel.forEach(el => v.removeOverlay(el)); sel.clear(); ta.value = ''; save(); count(); };
    addEventListener('keydown', e => { if (e.target === ta) return;
      const k = e.key.toLowerCase();
      if (k === 't') { $('tOn').checked = !$('tOn').checked; show(); }
      if (k === 'r') { $('rOn').checked = !$('rOn').checked; showR(); }
      if (k === 's') setMode(!$('sOn').checked); });
  });
</script></body></html>
"""

if __name__ == "__main__":
    main()
