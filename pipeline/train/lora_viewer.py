"""LoRA sample viewer: per held-out frame, a swipe between two (run, step) pairs, e.g. v1 vs v3 step by step.

    PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless \
      python -m pipeline.train.lora_viewer      ->  http://127.0.0.1:8765/lora/

Reads every data/oscar/<run>_samples folder (v1, v2, ..., and strength_* tests; ai-toolkit names: <time>__<step:09d>_<i>.jpg,
i = SAMPLES index). Each side picks a run (or the render / teacher) and a step; linked sides move together.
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
input[type=range]{width:min(260px,50vw);accent-color:var(--accent)}
select{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 6px}
b.step{color:var(--text);font-variant-numeric:tabular-nums;min-width:5.5em;display:inline-block;font-weight:500}
.side{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.side .lab{color:var(--muted)}
input[type=range]:disabled{opacity:.3}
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
  <div class="side"><span class="lab">left</span><select id="runL"></select>
    <input id="stepL" type="range" min="0" step="1"><b class="step" id="valL"></b></div>
  <div class="side"><span class="lab">right</span><select id="runR"></select>
    <input id="stepR" type="range" min="0" step="1"><b class="step" id="valR"></b></div>
  <label><input id="link" type="checkbox" checked> move steps together</label>
  <span class="hint">drag on an image to swipe · ← → change the right step (both when linked)</span>
</header>
<main id="grid"></main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const runs = Object.keys(D.runs);
const S = {L: {sel: $("runL"), rng: $("stepL"), val: $("valL")}, R: {sel: $("runR"), rng: $("stepR"), val: $("valR")}};
const fixed = [["render", "render (input)"], ["teacher", "teacher"]];
const label = r => r in D.runs ? (D.runs[r].unit === "step" ? r : `${r} (strength)`) : fixed.find(f => f[0] === r)[1];
for (const k of ["L", "R"])
  S[k].sel.innerHTML = runs.concat(fixed.map(f => f[0])).map(r => `<option value="${r}">${label(r)}</option>`).join("");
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
const steps = r => r in D.runs ? D.runs[r].steps : [];
const stepOf = k => steps(S[k].sel.value)[+S[k].rng.value];
// index of the largest step <= v in run r (or the first)
const near = (r, v) => { const st = steps(r); let i = 0; st.forEach((t, j) => { if (t <= v) i = j; }); return i; };
// the image for a side; a run without that step falls back to its latest step below it
function img(k, fi, f) {
  const r = S[k].sel.value;
  if (r === "render") return {src: f.render, tag: "render"};
  if (r === "teacher") return {src: f.teacher, tag: "teacher"};
  const st = steps(r), have = st.slice(0, +S[k].rng.value + 1).filter(t => D.runs[r].img[fi][t]);
  if (!have.length) return null;
  const t = have[have.length - 1];
  return {src: D.runs[r].img[fi][t], tag: D.runs[r].unit === "step" ? `${r} step ${t}` : `${r} ×${t}`};
}
function setRange(k, keepVal) {
  const r = S[k].sel.value, st = steps(r);
  S[k].rng.disabled = !st.length; S[k].rng.max = Math.max(0, st.length - 1);
  S[k].rng.value = keepVal === undefined ? st.length - 1 : near(r, keepVal);
}
// linking needs two runs on the same scale (training steps, or two strength tests)
const unit = k => D.runs[S[k].sel.value]?.unit;
const linkable = () => unit("L") !== undefined && unit("L") === unit("R");
function follow(from) {
  if (!$("link").checked || !linkable()) return;
  const to = from === "L" ? "R" : "L";
  S[to].rng.value = near(S[to].sel.value, stepOf(from));
}
function draw() {
  for (const k of ["L", "R"]) {
    const r = S[k].sel.value, v = stepOf(k);
    S[k].val.textContent = v === undefined ? "" : (D.runs[r].unit === "step" ? `step ${v}` : `×${v}`);
  }
  $("link").disabled = !linkable();
  for (const {fi, f, cmp} of cards) {
    const L = img("L", fi, f), R = img("R", fi, f);
    cmp.querySelector(".old").src = L ? L.src : "";
    cmp.querySelector(".new").src = R ? R.src : "";
    cmp.querySelector(".tl").textContent = L ? L.tag : "(none)";
    cmp.querySelector(".tr").textContent = R ? R.tag : "(none)";
  }
  try { localStorage.setItem("lora-view2", JSON.stringify({L: S.L.sel.value, R: S.R.sel.value,
    sL: stepOf("L"), sR: stepOf("R"), link: $("link").checked})); } catch (e) {}
}
for (const k of ["L", "R"]) {
  S[k].sel.onchange = () => { const o = k === "L" ? "R" : "L";
    setRange(k, linkable() && $("link").checked ? stepOf(o) : undefined); draw(); };
  S[k].rng.oninput = () => { follow(k); draw(); };
}
$("link").onchange = () => { follow("R"); draw(); };
addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || S.R.rng.disabled) return;
  const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
  if (!d) return;
  S.R.rng.value = Math.max(0, Math.min(+S.R.rng.max, +S.R.rng.value + d)); follow("R"); draw();
});
// default: v1 vs the newest training run, both at their last step
const train = runs.filter(r => D.runs[r].unit === "step");
let st = {L: train[0] || runs[0], R: train[train.length - 1] || runs[0], link: true};
try { Object.assign(st, JSON.parse(localStorage.getItem("lora-view2") || "{}")); } catch (e) {}
for (const k of ["L", "R"]) {
  if (![...S[k].sel.options].some(o => o.value === st[k])) st[k] = k === "L" ? (train[0] || runs[0]) : (train[train.length - 1] || runs[0]);
  S[k].sel.value = st[k]; setRange(k, st["s" + k]);
}
$("link").checked = st.link !== false;
draw();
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
