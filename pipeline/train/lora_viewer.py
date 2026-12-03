"""LoRA sample viewer: per held-out frame, a swipe slider between an older and a newer training step.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.train.lora_viewer      ->  http://127.0.0.1:8765/lora/

Reads every data/oscar/<run>_samples folder (v1, v2, ..., and strength_* tests; ai-toolkit names: <time>__<step:09d>_<i>.jpg,
i = SAMPLES index). Compare a step with the previous step, step 0, the render, the teacher or another run.
Rerun after copying new checkpoints' samples. Rebuilding the main preview wipes data/preview; rerun this after it.
"""

import json
import re
import shutil
import sys
from pathlib import Path

from pipeline.train.prep_lora import SAMPLES, STRENGTHS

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
  <label>run <select id="run"></select></label>
  <label><span id="unit">newer step</span> <input id="step" type="range" min="0" step="1"> <b class="step" id="stepv"></b></label>
  <label>compare with <select id="vs"></select></label>
  <span class="hint">drag on an image: left = older, right = newer · ← → change step</span>
</header>
<main id="grid"></main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const range = $("step"), vs = $("vs"), runSel = $("run");
const runs = Object.keys(D.runs);
runSel.innerHTML = runs.map(r => `<option>${r}</option>`).join("");
let x = 50;
const cards = D.frames.map((f, fi) => {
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
  return {fi, f, cmp};
});
const steps = r => D.runs[r].steps;
// a run's image for a step; for another run, the latest step it has at or below that step
function pick(fi, r, s) {
  const have = steps(r).filter(t => t <= s && D.runs[r].img[fi][t]);
  if (!have.length) return null;
  const t = have[have.length - 1];
  return {src: D.runs[r].img[fi][t], tag: `${r} ${D.runs[r].unit} ${t}`};
}
function fillVs() {
  const keep = vs.value, r = runSel.value;
  const opts = [["prev", "previous step"], ["first", "step 0 (untrained)"], ["render", "render (input)"], ["teacher", "teacher"]]
    .concat(runs.filter(o => o !== r).map(o => ["run:" + o, `${o}, same step`]));
  vs.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  if (opts.some(o => o[0] === keep)) vs.value = keep;
}
function setRun() {
  const st = steps(runSel.value);
  range.max = st.length - 1; range.value = st.length - 1; fillVs(); draw();
}
function draw() {
  const r = runSel.value, st = steps(r), i = Math.min(+range.value, st.length - 1), n = st[i];
  $("stepv").textContent = n; $("unit").textContent = D.runs[r].unit === "step" ? "newer step" : "LoRA strength";
  for (const {fi, f, cmp} of cards) {
    const nw = pick(fi, r, n);
    let old;
    if (vs.value === "render") old = {src: f.render, tag: "render"};
    else if (vs.value === "teacher") old = {src: f.teacher, tag: "teacher"};
    else if (vs.value === "first") old = pick(fi, r, st[0]);
    else if (vs.value.startsWith("run:")) old = pick(fi, vs.value.slice(4), n);
    else old = pick(fi, r, st[Math.max(0, i - 1)]);
    cmp.querySelector(".new").src = nw ? nw.src : "";
    cmp.querySelector(".old").src = old ? old.src : "";
    cmp.querySelector(".tl").textContent = old ? old.tag : "(none)";
    cmp.querySelector(".tr").textContent = nw ? nw.tag : "(none)";
  }
  try { localStorage.setItem("lora-view", JSON.stringify({run: r, vs: vs.value})); } catch (e) {}
}
try { const v = JSON.parse(localStorage.getItem("lora-view") || "{}");
  if (v.run && runs.includes(v.run)) runSel.value = v.run; fillVs(); if (v.vs) vs.value = v.vs; } catch (e) {}
runSel.onchange = setRun; range.oninput = draw; vs.onchange = draw;
addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight") range.value = Math.min(+range.max, +range.value + 1);
  else if (e.key === "ArrowLeft") range.value = Math.max(0, +range.value - 1);
  else return;
  draw();
});
setRun();
</script></body></html>
"""


def build(root: Path = Path("data/oscar")):
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    meta = {m["name"]: m for m in json.loads(Path("data/teacher/full/set.json").read_text())}
    frames = [{"name": n, "label": meta[n]["holdout"] or "", "render": f"img/{n}_render.png",
               "teacher": f"img/{n}_teacher.png"} for n in SAMPLES]
    for f in frames:
        shutil.copy2(f"data/lora/holdout/control/{f['name']}.png", OUT / f["render"])
        shutil.copy2(f"data/lora/holdout/target/{f['name']}.png", OUT / f["teacher"])
    runs = {}
    for d in sorted(root.glob("*_samples")):
        run = d.name.removesuffix("_samples")
        if run == "smoke":  # 30-step test, one frame only
            continue
        img, steps = [{} for _ in frames], set()
        strength = run.startswith("strength")  # strength test: sample k = strength k // 4, frame k % 4
        for p in sorted(d.glob("*.jpg")):  # top level only: ignores grids and nested copies
            m = NAME.search(p.name)
            if not m:
                continue
            step, i = int(m.group(1)), int(m.group(2))
            if strength:
                if step != 0 or i >= len(frames) * len(STRENGTHS):  # the lr-0 step-1 repeat is identical
                    continue
                step, i = STRENGTHS[i // len(frames)], i % len(frames)
            elif i >= len(frames):
                continue
            rel = f"img/{run}_{frames[i]['name']}_{step:05}.jpg"
            shutil.copy2(p, OUT / rel)
            img[i][step] = rel
            steps.add(step)
        if steps:
            runs[run] = {"steps": sorted(steps), "img": img, "unit": "strength" if strength else "step"}
            print(f"{run}: steps {sorted(steps)}")
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps({"runs": runs, "frames": frames})))
    print(f"-> {OUT / 'index.html'}  (http://127.0.0.1:8765/lora/)")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/oscar"))
