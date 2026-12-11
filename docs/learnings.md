# Learnings

## Render (Day 1)
- Heading picked from three preview sheets (180–340°): **270°** shows the whole airfield in front and the full skyline across the harbour.
- At 270° the area of interest lines up with the screen axes: 27,594 × 19,914 px (0.55 GP), 165 shots of 2048 px.
- Headless Chromium on the M5 uses ANGLE Metal. Shots take 1.7–5 s at full detail. The whole map took about 10 min, through the Cesium ion free plan.
- The three.js camera matches `geo.py` to 0.0000 px on every probe.
- Height frames: median about −25 m ENU at sea level, as expected from the geoid offset of about −28 m.
- An invalid ion token produced an all-magenta frame that was first saved as "ok". Fix: a shot passes only if `tiles.root` loaded and no load-error fired, setup errors included.
- **Mesh holes in open water**: magenta horizontal dashes in the outer harbour (bottom-left shots `-008_+001`, `-004_+002`, `-008..-005_+003`, up to 2.4% of a frame). These need filling in `clean_render` (water colour, sea-level height) before the teacher and sampler see them. Otherwise the model will draw something in the gaps, as in London's light-blue triangle.
- **Tone step in the water**: Google imagery changes capture date along a line near Logan (dark inner harbour, light outer). Water pinning from polygons should flatten it. Check it in the drawn map.
- **Grown canvas** (backups in `data/render/main/backups/`, with old shots checked by sha256 after each step):
  - +5 rows east.
  - +4 columns south (to about 42.315) and +4 north (to about 42.412).
  - +1 row west (to about −71.10).
  - Result: 391 shots, 23 × 17, 47,104 × 34,816 px (1.64 GP). The manifest is now the canonical canvas, and `shots.py --grow L,R,T,B` only appends.
- **Offshore, Google has no photogrammetry.** About 1–2 km past the shore (most of the 5 east rows and Dorchester Bay), the tiles are flat, low-res base imagery:
  - a uniform purple-blue sea
  - darker rectangular patches with hard, blocky boundaries (south-west of Castle Island, around Thompson Island)
  - This makes polygon water pinning even more important. The model must never see these patch edges as content.
- Magenta mesh holes also appear in the south outer harbour (near Long Island).
- **"Perspective jumps" are water-height jumps, not shot seams.**
  - All 742 shot borders are pixel-continuous: the median jump across a border equals the jump between neighbouring pixels inside a shot. The fixed camera with whole-pixel frustums works as intended.
  - Google's water surface is not flat. With curvature corrected, the height splits into:
    - Flat patches at exactly −28.4 m ellipsoidal, which is about MSL (the geoid). These have blocky quadtree outlines.
    - Mesh that sags to between −35 and −45 m, as far as −129 m, in the main channel and the outer bay. 22% of 32 px blocks are below −34 m.
  - At 30° tilt, 1 m of height moves the image by 3.77 px vertically. A 10–12 m step at a patch edge therefore moves the texture by about 40 px. That is why boat wakes break and lines kink.
  - The magenta dashes are the same effect. A horizontal tile edge with a height step leaves a gap 3.77 px tall per metre of step.
  - Fix (free): in `clean_render`, set height to sea level inside water polygons, fill the gaps, and don't trust the water texture placement, since it gets pinned anyway. Overlays must project ferries and boats at sea level, not from the height frame. A sea-level occluder plane at render time is an alternative.
  - Debug maps: `data/render/main/relief.png` and `hband.png`.
- **Water height fixed (sea clamp):**
  - `render_opts.seaLevel = -28.4` raises any vertex below MSL to MSL, in both the colour and height shaders.
  - The tile-culling camera is padded 128 px. Without the padding, the raised water came from tiles below the frame that had been culled, leaving a 17-row magenta strip on 135 shots.
  - Re-rendered 317 shots into `data/render/sea/`. `merge_sea.py` takes only water from them: the large connected below-sea and flat-sea regions, widened by 96 px, with colour feathered 32 px. Road cuts, docks and land keep their original pixels. This also avoids tile LOD varying from run to run.
  - Result: magenta went from about 2.4% of the worst frames to 629 px on the whole map, all pinholes. All 742 shot borders are still continuous. Originals are in `backups/sea-20261130-231455/`.
- **Render cleaning** (`pipeline/clean_render.py`, output `data/render/clean/`; `main` is never modified):
  - OSM via Overpass (`pipeline/osm.py`, cached in `data/osm/`). Fetching buildings for the whole canvas 502s, so buildings are fetched for Logan only. The public servers are flaky: retry, with kumi.systems as fallback.
  - Logan's main apron is a multipolygon whose two member ways meet only to about 1e-12 m. Round to the millimetre before `polygonize`, or the apron disappears.
  - **Ground estimate matters most.** A grey opening (28 m) treats wide buildings as ground, so their edges get removed. A 110 m opening picks up sea level near the seawall, so runways look 3–4 m tall. What works is a robust smooth average of the pavement's own height (Logan is flat), then MIN_REL 1.8 m.
  - Object = component of pixels more than 1.8 m above ground whose ground footprint (y + 3.77 px per metre) is at least 50% on OSM apron, taxiway or runway, and not on an OSM building or jet bridge (+8 px). Area 40–120k px, top under 26 m.
  - Baked aircraft shadows: dark blobs (under 0.72 × local pavement brightness) within 80 px of a removed object. Fill = smooth local colour plus fine texture borrowed from nearby clean pavement. TELEA inpainting smears big holes, so it's only used for 1–3 px pinholes.
  - A "grey ground inside the aerodrome" extension for unmapped aprons was tried and dropped: it removed elevated roadways and building facades. A few aircraft on unmapped aprons survive, such as the GA apron and part of North Cargo.
  - Result: 673 objects removed, 26.6k hole px filled, and the 742 shot borders still continuous, because airport shots are cleaned with 384 px of neighbour context.

## 2026-12-01: Teacher checks on the full set
- The fine-edge keep score (light blur, Canny 60/160, keep < 0.55) flagged 22 of 322 frames, and every one was a false alarm. Grass, bushes and tarmac texture get repainted as brush strokes while roads, runways and shorelines stay put. The check now uses structural edges (blur σ 2.5, edge components ≥ 60 px) and fails only below 0.30. Nothing failed under the new rule.
- The model copies real signs faithfully (EVERETT, JetBlue, BC HIGH) and garbles painted hold-short text ("4L-22R" became "4C-22R"). Retries ask for all lettering as blank shapes, and real runway designators get painted in post.
- Phase correlation reported a 20 px "shift" on water with boats: the model moved and multiplied the boats, while the shore lined up exactly.
- Gemini prepaid credits can run out mid-project: a batch create then returns 402 `RESOURCE_EXHAUSTED` ("prepayment credits are depleted") and nothing is billed.
- urllib reads the batch results download as 0 bytes, while curl gets the full 1.26 GB.

## 2026-12-01: Map review by the user (Select mode)
- **Invented cities on open water:** two flat water inputs came back as whole harbour towns. The checks skipped them because an input with no edges skips the shift and edge tests. New `invented` check: input structural edges < 2000 and output > 6000. The two bad frames had 67k and 39k; the next-highest clean water frame had 3.6k.
- **Ghost planes:** faint silhouettes and shadows of removed aircraft left in the cleaned render get painted as solid planes. Cleaning gap.
- **Gates:** smears and half-removed planes at the jet bridges get copied faithfully. Cleaning gap.
- Manual verdicts live in `pipeline/teacher/manual_review.json` and override the automatic checks.
- **Land added in water** (Tobin Bridge frame: a parking lot by the pier). A colour- and height-based water mask can't catch it: it covers only part of the dark Mystic River and flags breaking waves as "land". A future check should rasterise the OSM water polygons per frame, the same mask the sampler needs for water pinning.
- **Land cover flips** (Winthrop beach frame): sand painted as grass, and the wide wet-sand band painted as water, which moves the shoreline landward. Wet sand at mid-tide is a Logan-specific risk. The OSM water and coastline check should catch the shoreline part. A coarse sand/grass/water class comparison could catch the rest.

- The `pytorch/pytorch` container's Python has no `ensurepip`, so `python -m venv` fails. Make the venv with `--system-site-packages --without-pip` and run `venv/bin/python -m pip` (it borrows the container's pip).
- Building the SIF from `pytorch:2.13.0-cuda12.6` took about 10 min in a 4-core interact session; the `xattr ... ENOTSUP` warnings are harmless.
- The container has no `git`. ai-toolkit pins diffusers as `git+https://…@c943837`; `setup_env.sh` rewrites it to the GitHub zip archive of the same commit, and pins torch to the container version with a constraints file.
- `opencv-python` (GUI build) fails in the slim container (`libgthread-2.0.so.0` missing); `setup_env.sh` swaps in `opencv-python-headless` of the same version and test-imports the ai-toolkit job chain.
- ai-toolkit `extensions_built_in.diffusion_models` cannot be imported on a CPU node (OmniGen2 calls `torch.cuda.current_device()` at import). Test it only on GPU nodes.
- Training cannot run with `HF_HUB_OFFLINE=1`: `Qwen/Qwen-Image-2.1/processor` has no `config.json`, which the tokenizer loader looks up; offline that is a hard error. `train.sbatch` runs online (cache first). Smoke test 9889764 got past DiT + adapter loading before this.

### v2 final, v3 at 2000 (2026-12-02)
- Geometry holds in all runs: shift < 0.2 px, Seaport edge keep 0.69–0.77 (teacher 0.63).
- Mean-RGB gap to teacher (512 px, 4 samples): v1 3000 13.4; v2 3000 20.0 (olive/green cast, swings 14–43 between checkpoints); v3 2000 26.4 (lighter, grey-green water).
- No run paints the water: teacher open water |Laplacian| 2.9, runs 0.8–1.9 (v3 2000 and v2 3000 highest). Buildings pick up flat painted shading in all runs.
- v2 (lr 2e-4) is not better than v1: less stable colour, no more brushwork.

### More brushwork: v4 and a strength test (2026-12-02)
- ai-toolkit's `loss_type: wavelet` (one-level Haar, orthonormal) equals the plain loss: no use for texture.
- `do_fft_loss` adds an MSE on the FFT magnitude of the x0 prediction: texture energy per frequency, not stroke
  position, so smooth water is penalised. `do_fft_velocity_equiv_weight` scales it (1/t^2) to the velocity loss.
  Qwen-Image 2 latents are (B, 64, h, w), so rfft2 runs over the image plane. v4 = v3 + both.
- `content_or_style: style` does apply to qwen_image_2 (no fixed_train_sigmas on its turbo scheduler).
- Strength test: `pretrained_lora_path` loads a finished LoRA when the run folder has no checkpoint; per-sample
  `network_multiplier` sets the strength; 1 step at lr 0 keeps the weights as they are.

### v3 final (2026-12-03)
- Buildings: no building lost at 3000. The weakest 128 px tiles (edge keep < 0.35) are softened facades/roofs, present in v1 and v3 alike.
- Open water (f-06144_-05120) drifts with steps: wake streaks turn into tan land spits from ~2000, solid by 3000, and the water goes pale green (colour gap 75.9 vs v1 5.7). The style bias trains few high-noise steps, where "water stays water" is decided.
- v3 has the most texture of the runs (runway 8.1 vs v1 6.3, teacher 9.6; open water 2.0 vs v1 0.5, teacher 4.1).
- Use v3 1500-2000, not 3000; v4 (also style-biased) needs the same open-water check.

### Strength test on v3 final (2026-12-03)
- LoRA loaded correctly: x1.0 matches v3's own step-3000 sample (mean abs diff 1-2 of 255).
- Geometry holds up to x2.0 (edge keep 0.71-0.79, same as x1.0). Texture metric barely moves (Seaport 12.6 -> 13.3, teacher 16.9).
- Visually, x1.5-2.0 paints more ripple strokes on water, and the open-water land spits turn back into wakes (x2.0 tips one wake with a small boat). Water stays pale green at every strength.
- Strength is a mild lever, not the fix: the brushwork has to come from training (v4).
- Strength test on v3 step 2000: wakes stay wakes at every strength (no land spits). Edge keep rises with strength on the
  runway (0.74 -> 0.84 at x2.0); texture flat or slightly down; open water olive-grey (colour gap ~66) at every strength.

### v4 step 500 (2026-12-03)
- Land frames: best so far. Runway texture 9.2 (teacher 9.6, v1 5.0), edge keep 0.82 (v1 0.51, v3 0.76); FiDi and Seaport on par with v3.
- Open water: already invents land at 500: both wakes become tree-lined spits; water pale blue (colour gap 51 vs v1 9).
  The FFT loss wants texture energy and finds it by adding structure where the render has none; the style bias leaves
  few high-noise steps to hold "water stays water". Same failure as v3 at 3000, six times sooner.

### MultiDiffusion sampler (2026-12-03)
- Choice: v3 step 2000 at x1.5 (user). v4 cancelled.
- `pipeline/sample/multidiffusion.py` patches `BaseSDTrainProcess.sample` and then runs ai-toolkit's `run.py`: the
  trainer loads model, turbo adapter and LoRA exactly as for the strength test, and the first sample call becomes
  the sampler. It mirrors `generate_images`: assistant adapter off, `network.multiplier`, `with network:`.
- Per window it builds inputs the way ai-toolkit's sampler does: `encode_prompt(..., control_images=[crop])` (the VL
  text encoder sees the reference) and `encode_condition_images` for the reference latents. Positions are on the
  32 px grid (`get_bucket_divisibility`). Turbo schedule = `TURBO_SAMPLE_SIGMAS` + 0, Euler x += (s1 - s0) v.
- Loop checked on CPU with a stub model (pointwise velocity): blended windows equal a whole-canvas Euler pass
  (max diff 5e-7), resume is exact, both grids cover every cell.
- The trainer unloads the text encoder (to meta) when `cache_text_embeddings` is on; samples use pre-encoded prompts. The sampler encodes per window, so `lora_sample.yaml` sets it false (first pilot failed: "Tensor on device meta").

### Pilot: harbour 2560 px (2026-12-03)
- L40S: 1.69 s per window eval (grid A 9 windows 15.2 s, grid B 16 windows 27.1 s), solo baseline 127 s.
- Seam score (mean abs step across the grid-A window lines / the same on the 32 lines nearby; render ~1):
  render 1.03 / 0.62 (vertical / horizontal), MultiDiffusion 0.89 / 1.03 (grid-B lines 1.18 / 1.01),
  solo windows 2.44 / 10.6. Blending removes the seams; solo windows differ visibly in water tone.
- Open water: wakes stay wakes, no invented land (v3 2000 x1.5). Water teal with painted ripples near piers.
- Tone drifts slowly across the region: water lighter and greener towards the open-water corner. Global tone
  match in post (plan step 7) should handle it; watch it on the full canvas.
- Full map: 2745 + 2852 windows per grid pair, ~22.4k evals = ~10.5 GPU h at 1.69 s; canvas latent 1.6 GB fp32.
  Per-window prompts (~10 MB each with the reference slots) cannot all be cached: needs blocks (plan step 6).

### Full-map run design (2026-12-03)
- `prep_blocks.py`: 6 x 5 blocks (~7850 x 6960 px cores), phase (bx % 2) + 2 (by % 2), margin 768 px towards
  lower-phase neighbours only, feather 128 px. 7019 windows, 118 distinct captions, ~28k evals (~13 GPU h).
  Water sentences for 7019 windows took 7.5 min on 8 processes (arrays passed to `water_sentence`, no crop files).
- Canvas noise comes from 64-cell tiles with their own seeds, so a block, its pinned margin and any later block
  see the same noise in the same place.
- Queue on scratch: claim = mkdir, done = atomic rename, heartbeat per step, takeover after 30 min.
  Tested on CPU with a stub model and 2 workers, one killed mid-block: takeover resumed at step 3, phases in order,
  assembled latent = whole-canvas Euler (4e-7), 9 decode tiles stitched with 0 px difference.
- Full run started 2026-12-03 as array 10023110 (tasks 10023113 / 10023110 own ids), both on gpu3104 (L40S): encode 0.31-0.37 s per window, 1.68 s per eval; ~22 min per phase-0 block. `latent_preview.py` maps latents to RGB with a linear fit on the pilot (4.2/255 error at 1/16 scale).

### Full-map result (2026-12-04)
- All 30 blocks + 108 decode tiles done (array 10023110). Land is faithful and painterly; decode-tile edges
  (every 4096 px) are invisible.
- **Block edges show a hard 1-2 px seam** (zigzag VAE ringing, buildings offset across it). Cause: `feather()`
  puts the ramp inside the margin, so the margin cells next to the core are only 1/8 pinned and the new core
  grows against them; `assemble()` then puts the *old* core there. Fix for next time: keep the later block's
  margin latent and stitch with it (ramp deep in the margin, the outer margin edge equals the old latent exactly),
  or put the seam where the pin weight is 1. Only cores were saved, so the margins are lost for this run.
  The stub test could not see this (stub velocity ignores neighbours); the 1/16 latent seam score (~1.0) missed
  it too: check block edges in the decode at full res.
- Water shows soft per-block tone patches; the open sea at the bottom (flat blue filler in the render) came out
  blotchy, with copied render glitches at its edge.

### Water tone lines (2026-12-04)
- Lines in the map's water were two things, neither on the 2048 px shot grid: per-block tone steps (6×5 block
  edges) and source seams of the photo mosaic (straight polygon edges, e.g. a low-tide photo off Dorchester), which
  the sampler copied faithfully.
- Fixed in post (`pipeline/post/water_tone.py`): Poisson solve at 1/32 with target gradient 0 across those steps.
  Anchors must be very weak (shore 1e-3, all 2e-5); at 0.3/1e-3 only half of a short bay's step went away.
  The offset has to jump exactly where the image steps: per-block upsampling for block edges, per-pixel side
  choice by colour at 1/8 for mosaic seams. A plain gradient threshold flags all real water gradients; seams are
  found as sharp 3-cell steps that stand out locally, in long straight components.
- Not fixable by tone: texture differences across a seam (sand ripples of the low-tide photo), and the 1–2 px
  zigzag on block edges.

### Patch pass came back NaN (2026-12-10)
- First `fix` patch run (job 10379852, 4 h 40 min on an L40S) decoded black tiles: the latent was NaN. Cause: the
  MultiDiffusion step divides by the window weights (`acc / wsum`); a patch only has windows near its free cells,
  so every other cell was 0/0. Re-pinning didn't help (`1 * x0 + 0 * NaN` is NaN), and grid B's windows then read
  those cells and spread NaN through the whole patch. Block runs never hit it: their windows cover every cell.
- Fix: `wsum.clamp_min(1e-8)` (uncovered cells keep x, then get pinned) and a NaN check after every step that
  stops the job, so a bad run fails after one step instead of five hours. Reproduced and checked on CPU with a
  stand-in velocity that mixes each window.

### Seam + sea patch pass (2026-12-10)
- Before a big patch run, run the small `test` patch (one block corner at Logan, 44 windows, 8.5 min incl. model
  load): it has windowless cells like the big one and real seams to look at. It caught nothing this time, but it
  would have caught the NaN for 10 min of GPU instead of 4 h 40 min.
- `fix` (sea + 192 px strips along every block edge, 2,191 windows): 4 h 51 min on an L40S. The zigzag is gone at
  full res (buildings and jet bridges continuous), the sea's block grid and copied render glitches are gone.
- The redrawn strips come out a little darker/lighter in open water, a soft 400 px band. water_tone now notices
  the edges were redrawn: one offset for the whole map (the per-block jump would cut through the strip) and zero
  target gradient inside the strips, which evens the band out.
- Left: the open sea is still mottled (sea_fill's low-frequency field + the sampler), and the dark rim where the
  photo water met the old filler still shows as a curved line.
