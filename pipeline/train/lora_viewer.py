"""LoRA sample viewer: per held-out frame, a swipe slider between an older and a newer training step.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.train.lora_viewer [samples_dir]      ->  http://127.0.0.1:8765/lora/

samples_dir defaults to data/oscar/v1_samples (ai-toolkit names: <time>__<step:09d>_<i>.jpg, i = SAMPLES index).
Rerun after copying new checkpoints' samples. Rebuilding the main preview wipes data/preview; rerun this after it.
"""

import json
import re
import shutil
import sys
from pathlib import Path

from pipeline.train.prep_lora import SAMPLES

OUT = Path("data/preview/lora")
NAME = re.compile(r"__(\d{9})_(\d+)\.jpg$")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LoRA Samples</title>
<style>
:root{--bg:#12161c;--panel:#1b2129;--text:#eef0f2;--muted:#96a5b4;--accent:#ffc85a;--line:#2c3440}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.4 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;
  display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
h1{font-size:18px;margin:0;color:var(--accent)}
label{color:var(--muted);display:flex;gap:8px;align-items:center}
input[type=range]{width:min(340px,60vw);accent-color:var(--accent)}
select{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
b.step{color:var(--text);font-variant-numeric:tabular-nums;min-width:4.5em;display:inline-block}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,560px),1fr));gap:16px;padding:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.card h2{font-size:14px;margin:0;padding:10px 12px;display:flex;justify-content:space-between;gap:8px}
.card h2 span{color:var(--muted);font-weight:400}
.cmp{position:relative;aspect-ratio:1;cursor:ew-resize;touch-action:none;user-select:none}
.cmp img{position:absolute;inset:0;width:100%;height:100%;display:block;-webkit-user-drag:none}
.cmp .old{clip-path:inset(0 calc(100% - var(--x)) 0 0)}
.cmp .bar{position:absolute;top:0;bottom:0;left:var(--x);width:2px;margin-left:-1px;background:var(--accent);pointer-events:none}
.cmp .tag{position:absolute;top:8px;padding:2px 8px;border-radius:4px;background:#000a;font-size:12px;pointer-events:none}
.cmp .tl{left:8px}.cmp .tr{right:8px}
.hint{color:var(--muted);font-size:13px}
</style></head><body>
<header>
  <h1>LoRA samples</h1>
  <label>newer step <input id="step" type="range" min="0" step="1"> <b class="step" id="stepv"></b></label>
  <label>compare with <select id="vs">
    <option value="prev">previous step</option><option value="first">step 0 (untrained)</option>
    <option value="render">render (input)</option><option value="teacher">teacher</option></select></label>
  <span class="hint">drag on an image: left = older, right = newer · ← → change step</span>
</header>
<main id="grid"></main>
<script>
const D = __DATA__;
const steps = D.steps, $ = id => document.getElementById(id);
const range = $("step"), vs = $("vs");
range.max = steps.length - 1; range.value = steps.length - 1;
let x = 50;
const cards = D.frames.map(f => {
  const c = document.createElement("div"); c.className = "card";
  c.innerHTML = `<h2>${f.name}<span>${f.label}</span></h2><div class="cmp" style="--x:50%">
    <img class="new" alt=""><img class="old" alt=""><div class="bar"></div>
    <span class="tag tl"></span><span class="tag tr"></span></div>`;
  $("grid").appendChild(c);
  const cmp = c.querySelector(".cmp");
  const move = e => { const r = cmp.getBoundingClientRect();
    x = Math.max(0, Math.min(100, (e.clientX - r.left) / r.width * 100));
    document.querySelectorAll(".cmp").forEach(el => el.style.setProperty("--x", x + "%")); };
  cmp.addEventListener("pointerdown", e => { cmp.setPointerCapture(e.pointerId); move(e); });
  cmp.addEventListener("pointermove", e => { if (e.buttons) move(e); });
  return {f, cmp};
});
function src(f, s) { return s === "render" ? f.render : s === "teacher" ? f.teacher : f.steps[s]; }
function name(s) { return s === "render" ? "render" : s === "teacher" ? "teacher" : "step " + s; }
function draw() {
  const i = +range.value, n = steps[i];
  const o = vs.value === "prev" ? steps[Math.max(0, i - 1)] : vs.value === "first" ? steps[0] : vs.value;
  $("stepv").textContent = n;
  for (const {f, cmp} of cards) {
    cmp.querySelector(".new").src = src(f, n) || "";
    cmp.querySelector(".old").src = src(f, o) || "";
    cmp.querySelector(".tl").textContent = name(o);
    cmp.querySelector(".tr").textContent = name(n);
  }
  try { localStorage.setItem("lora-vs", vs.value); } catch (e) {}
}
try { const v = localStorage.getItem("lora-vs"); if (v) vs.value = v; } catch (e) {}
range.oninput = draw; vs.onchange = draw;
addEventListener("keydown", e => {
  if (e.key === "ArrowRight") range.value = Math.min(+range.max, +range.value + 1);
  else if (e.key === "ArrowLeft") range.value = Math.max(0, +range.value - 1);
  else return;
  draw();
});
draw();
</script></body></html>
"""


def build(src: Path):
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    prompts = json.loads(Path("data/lora/holdout/prompts.json").read_text())
    sets = json.loads(Path("data/teacher/full/set.json").read_text())
    meta = {m["name"]: m for m in sets}
    frames = [{"name": n, "label": meta[n]["holdout"] or "", "render": f"img/{n}_render.png",
               "teacher": f"img/{n}_teacher.png", "steps": {}} for n in SAMPLES]
    for f in frames:
        shutil.copy2(f"data/lora/holdout/control/{f['name']}.png", OUT / f["render"])
        shutil.copy2(f"data/lora/holdout/target/{f['name']}.png", OUT / f["teacher"])
    steps = set()
    for p in sorted(src.glob("*.jpg")):
        m = NAME.search(p.name)
        if not m:
            continue
        step, i = int(m.group(1)), int(m.group(2))
        if i >= len(frames):
            continue
        rel = f"img/{frames[i]['name']}_{step:05d}.jpg"
        shutil.copy2(p, OUT / rel)
        frames[i]["steps"][step] = rel
        steps.add(step)
    assert prompts.keys() >= set(SAMPLES)
    data = {"steps": sorted(steps), "frames": frames}
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(data)))
    print(f"steps {sorted(steps)} -> {OUT / 'index.html'}  (http://127.0.0.1:8765/lora/)")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "data/oscar/v1_samples"))
