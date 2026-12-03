"""Swipe page for sampler output: pick an image for each side (render, MultiDiffusion, solo baseline, ...).

    PYTHONPATH=. uv run --with pillow python -m pipeline.sample.pilot_viewer [region ...]   ->  http://127.0.0.1:8765/sample/

Reads data/sample/<region>/{render.png, out/out.png, out/solo.png}. Rebuilding the main preview wipes
data/preview; rerun this after it.
"""

import json
import shutil
import sys
from pathlib import Path

OUT = Path("data/preview/sample")
IMAGES = [("render", "render.png"), ("MultiDiffusion", "out/out.png"), ("solo windows (no blending)", "out/solo.png")]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sampler Pilot</title>
<style>
:root{--bg:#12161c;--panel:#1b2129;--text:#eef0f2;--muted:#96a5b4;--accent:#ffc85a;--line:#2c3440}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.4 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;
  display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center}
h1{font-size:18px;margin:0;color:var(--accent)}
label{color:var(--muted);display:flex;gap:8px;align-items:center}
select{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
.hint{color:var(--muted);font-size:13px}
main{padding:16px}
.wrap{overflow:auto;border:1px solid var(--line);border-radius:10px;max-height:calc(100vh - 120px)}
.cmp{position:relative;cursor:ew-resize;touch-action:none;user-select:none;width:100%}
.cmp.full{width:var(--px)}
.cmp img{display:block;width:100%;-webkit-user-drag:none}
.cmp .old{position:absolute;inset:0;height:100%;clip-path:inset(0 calc(100% - var(--x)) 0 0)}
.cmp .bar{position:absolute;top:0;bottom:0;left:var(--x);width:2px;margin-left:-1px;background:var(--accent);pointer-events:none}
.tag{position:sticky;top:8px;float:left;margin:8px;padding:2px 8px;border-radius:4px;background:#000a;font-size:12px;z-index:2}
</style></head><body>
<header>
  <h1>Sampler pilot</h1>
  <label>region <select id="reg"></select></label>
  <label>left <select id="L"></select></label>
  <label>right <select id="R"></select></label>
  <label><input type="checkbox" id="full"> 1:1 pixels</label>
  <span class="hint">drag on the image to swipe · 1:1 scrolls at full size</span>
</header>
<main><div class="wrap"><div class="cmp" id="cmp" style="--x:50%">
  <img class="new" id="imgR" alt=""><img class="old" id="imgL" alt=""><div class="bar"></div></div></div>
  <p class="hint" id="info"></p></main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id), regs = Object.keys(D);
$("reg").innerHTML = regs.map(r => `<option>${r}</option>`).join("");
function fill() {
  const r = D[$("reg").value], opts = Object.keys(r.images).map(k => `<option>${k}</option>`).join("");
  $("L").innerHTML = opts; $("R").innerHTML = opts;
  $("L").value = "render"; $("R").value = "MultiDiffusion" in r.images ? "MultiDiffusion" : Object.keys(r.images)[0];
  $("cmp").style.setProperty("--px", r.w + "px"); $("info").textContent = r.info; draw();
}
function draw() {
  const r = D[$("reg").value];
  $("imgL").src = r.images[$("L").value]; $("imgR").src = r.images[$("R").value];
  $("imgL").title = $("L").value; $("imgR").title = $("R").value;
  $("cmp").classList.toggle("full", $("full").checked);
}
const cmp = $("cmp");
const move = e => { const b = cmp.getBoundingClientRect();
  cmp.style.setProperty("--x", Math.max(0, Math.min(100, (e.clientX - b.left) / b.width * 100)) + "%"); };
cmp.addEventListener("pointerdown", e => { cmp.setPointerCapture(e.pointerId); move(e); });
cmp.addEventListener("pointermove", e => { if (e.buttons) move(e); });
$("reg").onchange = fill; $("L").onchange = draw; $("R").onchange = draw; $("full").onchange = draw;
fill();
</script></body></html>
"""


def build(regions):
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    data = {}
    for r in regions:
        d = Path("data/sample") / r
        meta = json.loads((d / "windows.json").read_text())
        imgs = {}
        for label, rel in IMAGES:
            if (d / rel).exists():
                name = f"{r}_{Path(rel).stem}.png"
                shutil.copy2(d / rel, OUT / name)
                imgs[label] = name
        info = ""
        if (d / "out/log.json").exists():
            lg = json.loads((d / "out/log.json").read_text())
            info = (f"{meta['w']} x {meta['h']} px, {lg['windows']} windows, {lg['steps']} steps on {lg['gpu']}; "
                    f"LoRA {Path(lg['lora']).stem} x{lg['mult']}")
        data[r] = dict(w=meta["w"], h=meta["h"], images=imgs, info=info)
        print(f"{r}: {', '.join(imgs)}")
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data)))
    print(f"-> {OUT / 'index.html'}  (http://127.0.0.1:8765/sample/)")


if __name__ == "__main__":
    build(sys.argv[1:] or sorted(p.name for p in Path("data/sample").iterdir() if (p / "windows.json").exists()))
