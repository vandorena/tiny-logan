# Tiny Logan: plan

## Context
Build an isometric illustrated map of **Boston Logan Airport, the Inner Harbor and downtown** (about 50 km²), with live planes, MBTA, ferries and simple traffic. It follows Isometric NYC (Coenen), Tiny London (Starkov), Isometric Toronto (Fewell) and Isometric Burlington (Holland). The repo `vandorena/tiny-logan` is empty and has a remote set.

**Decisions so far:**
- Area: Logan, East Boston, Winthrop, Inner Harbor, Seaport, North End, FiDi and Charlestown.
- Camera: one angle, heading 270° (due west from over the harbour), picked from preview sheets. More angles later.
- Scale: 0.23 m/px, about 1 GP.
- Style and teacher: picked by bake-off between Gemini 3 Pro Image and GPT Image.
- Aprons: cleaned, with live plane sprites added in the browser.
- Runway markings: painted in post.
- Live layers: ADS-B planes, MBTA + ferries, and simple traffic and people.
- Stack: OpenSeadragon + Cloudflare R2/Pages/Worker. Renders on the Mac (M5, 24 GB). Models on Oscar (exploratory account: 2 standard GPUs, 5760 GPU-min, 48 h walltime).
- Tiles via a free Cesium ion account.
- Budget: **under $30**. Deadline: **v1 in 4 days**.

**Working rules (CLAUDE.md):**
- Commit small and often, with no co-author line, and **push after every commit**.
- Ask lots of questions.
- Get explicit approval before interacting with Oscar. Do not ssh into it automatically, ensure that the user gets a full understanding of what any command sent to Oscar will do. It is not the User's system so it should be handled with uptmost care.
- **Get explicit approval before any action that costs money.** Paid actions are marked 💲GATE below, and spend is logged in `docs/ledger.md`.

## Method (proven upstream, re-implemented here)
1. **Render**:
   - Playwright + headless Chromium + three.js + `3d-tiles-renderer` (Google tiles via Cesium ion).
   - One fixed orthographic camera, 30° down, heading 270° (W). Shots are 2048 px, moved only by whole-pixel `camera.setOffset`.
   - Each shot saves a colour PNG and a height PNG (`h = (R<<16|G<<8|B)/100 − 200` m, alpha 0 = no data).
   - A shot is dropped if any tile failed to load, and every frame gets a checksum.
2. **Geo**: WGS84 → ECEF → ENU at one origin (about Logan Terminal C) → ortho pixel. The same maths is ported to TS for the viewer and verified to round-trip within 0.1 px.
3. **Clean renders**:
   - Aircraft blobs are found on OSM `aeroway=apron|taxiway|runway` as height over 1.5 m outside building footprints.
   - Inpaint them with sampled tarmac and set height to ground.
   - This happens *before* the teacher and the sampler, so both see clean aprons.
4. **Teacher**:
   - Round 1 bake-off: 10 frames × 2 models × 2–3 style prompts (💲GATE, about $4).
   - Round 2: 20 frames with the winner (💲GATE, about $1.5).
   - Full set: about 280–320 frames (💲GATE, about $20).
   - Frames are stratified by DINOv2 clusters, plus hard cases: runways, aprons, tidal flats, seawalls, cranes, Tobin and Zakim bridges, towers and open water.
   - Prompt says how to draw, not what to draw ("fidelity first"), plus one OSM/MassGIS water sentence per frame.
   - Checks, after Burlington's `teacher.py`:
     - shift over 1.5 px
     - edge keep under 0.55
     - colour p95
     - neon green
     - water vs polygons
     - OCR (relaxed on runways)
     - photo-copy flatness
   - Max 3 tries per frame. Cap output count per call (Toronto's $1.50 surprise).
   - Hold out about 20 frames: 1 airfield, 1 harbour and 1 dense-city set.
5. **LoRA on Oscar**:
   - Qwen-Image-2.1-Turbo **int8**, edit mode, ai-toolkit with ostris' turbo adapter. Rank 32, lr 1e-4, about 3000 steps, checkpoints every 500.
   - Choose the checkpoint on held-out frames by shift, edge keep and eye.
   - Runs on one 48 GB "standard" GPU, about 3–5 h, within the 48 h walltime.
6. **Joint sampler** (`pipeline/sample/`), MultiDiffusion as in London and Toronto:
   - 1024 windows, stride 768, alternate grid shifted 384, tent weights, 8 Euler steps.
   - Blocks of about 8192 px with a 1024 px pinned margin from finished neighbours (RePaint re-noise each step).
   - Four parity phases, so 2 GPUs work in parallel.
   - Block states: pending → running (checkpoint every step) → done. Atomic writes.
   - Decode in CPU memory, and save the latent first.
   - Estimate: about 13k window evals at about 1 s each on L40S/A6000, so about 2–4 h on 2 GPUs.
   - **Water pinning**: open water is held fixed from polygons shrunk 30 m from the shore, which avoids Toronto's "beach painted as lake" bug.
7. **Post**:
   - Global tone match calibrated on solo windows.
   - Measure LoRA drift and shift the canvas (Toronto: 1 px).
   - Fix the VAE edge rim with a line-mean ramp.
   - Scrub water objects: polygon check, mask, texture fill, Poisson blend.
   - **Paint runway markings**: OSM/FAA runway geometry projected with the height frame, rasterised in the map palette at 0.23 m/px. Covers centreline, thresholds, touchdown zone and designators from a hand-made pixel font.
8. **Tiles**: libvips/pyvips → DZI WebP 512 px tiles → R2 under `v{N}/`, with immutable caching.
9. **Viewer and overlays** (`viewer/`):
   - Vite + TS + OpenSeadragon, with an overlay canvas.
   - Occlusion mask from the height frame, so sprites hide behind buildings, bridges and towers.
   - **Planes**:
     - The Worker polls adsb.lol (free) every 5–10 s and caches it. The browser dead-reckons positions.
     - Screen position = project(lat, lon, alt), plus a ground shadow.
     - Sprites at 16 headings, made by rendering a simple 3D jet in three.js with the same camera and quantising to the palette.
     - Runway in use comes from the KBOS METAR.
   - **MBTA + ferries**:
     - MBTA V3 API (free key) vehicle positions via the Worker.
     - Blue Line shown only on its surface sections.
     - SL1/SL3 and harbour ferries drawn on their OSM routes.
   - **Traffic and people** (simple):
     - Cars drift along OSM drivable ways and are hidden inside tunnels (Ted Williams, Sumner, Callahan). No signals.
     - Pedestrians wander the footways.
     - Everything runs in the browser.
10. **Deploy**: Pages for the app, R2 for tiles, Worker for the feed proxy. Free tiers only. A domain is optional (💲GATE).

## Repo layout
```
pipeline/  geo.py  render/(playwright+three)  clean_render.py  teacher.py  checks.py
           train/(ai-toolkit yaml)  sample/(sampler.py, blocks.py, queue)  post/  tiles.py  r2.py  osm.py
slurm/     setup_env.sh  train.sbatch  sample.sbatch (array, 2 GPUs)  common.sh
viewer/    src/(main.ts, geo.ts, overlays/{planes,transit,traffic,people,occlusion}.ts)
worker/    src/index.ts  (adsb, mbta, metar proxies + cache)
docs/      ledger.md  learnings.md  decisions.md
data/      (gitignored) renders, heights, teacher, latents, tiles
```
Python is managed with uv. Large data stays out of git, and frames are synced to Oscar `~/scratch` with rsync.

## Known issues and challenges to solve
**Inherited:**
- Seams: handled by the sampler, not by QA.
- Tone drift in large joint canvases.
- VAE edge rim on blocks.
- About 1 px LoRA drift.
- Missing tiles turn black, and the model hallucinates a city there.
- Final decode runs out of memory.
- Invented objects in water.
- Stale CDN cache.
- Teacher invents text, signs and neon parks.
- Melted cars.
- Rented or shared GPU running slow: benchmark it before trusting it.

**Logan-specific:**
- Water is about half the frame, and it was every predecessor's worst failure.
- Tidal flats and seawalls vs polygons (Wood Island, Bird Island Flats, Winthrop shore).
- Large sparse tarmac, where the model may invent texture.
- Garbled runway designators, solved by painting them in post.
- Ghosted aircraft, solved by cleaning renders.
- Thin structures: ATC tower, cranes, Tobin/Zakim, approach-light piers.
- Tunnels and decks for overlays.
- No street grid, so the heading was chosen by view (270°).
- Altitude-to-screen mapping and shadows for planes.

**Oscar:**
- Apptainer only, no Docker.
- Exploratory QOS limits.
- Unknown GPU mix, so constrain to 48 GB cards.
- Check that compute nodes can reach Hugging Face. Otherwise download on the login or transfer node.
- Home quota is small, so weights (about 40 GB) go to `~/scratch`.

**Licences:**
- Google tiles attribution and ToS: non-commercial, as all predecessors.
- Qwen Research Licence: non-commercial.
- ODbL credits for OSM, plus MassGIS, MBTA and adsb.lol attribution on a `/how` page.

## 4-day schedule
- **Day 1**:
  - Scaffold the repo and push.
  - Write `geo.py` and its round-trip tests.
  - Build the renderer and run a heading test at 3–4 headings to confirm SW by eye.
  - Run the full-area renders on the Mac (about 1–2 h).
  - Oscar: check `sinfo`/`myaccount`, the GPU types and internet access. Build the env and download Qwen-Image-2.1-Turbo and ai-toolkit.
  - Teacher bake-off (💲GATE).
- **Day 2**:
  - Clean the renders.
  - Teacher round 2 and the full set (💲GATE each), with checks and contact sheets.
  - Launch LoRA training on Oscar.
  - Meanwhile, build the joint sampler and pilot it on a 2560 px area with the base model to measure seams.
- **Day 3**:
  - Select the checkpoint and run the 2560 px pilot (seam score ≈ render).
  - Full sampling run on 2 GPUs.
  - Post-processing: tone, shift, rim, water scrub, runway paint.
- **Day 4**:
  - Build the DZI and upload v1 to R2.
  - Viewer, occlusion, planes, MBTA and ferries, simple traffic and people.
  - Worker and Pages deploy. `/how` page with credits.
- **Fallbacks if time runs short**:
  - Use exploratory GPU time before anything paid.
  - Renting an H100 is a 💲GATE and would blow the $30 budget, so it needs explicit approval.
  - If the full-area run is late, ship the Logan + harbour core and grow the canvas with pinning later.

## What I need from you before starting
- A free Cesium ion account token.
- Gemini and OpenAI API keys (for the gated bake-off).
- Your Oscar login working: `ssh <user>@ssh.ccv.brown.edu`.
- A free MBTA V3 API key.
- Cloudflare: R2 enabled and an API token (free tier).

## Verification
- **Geo**: lat/lon ↔ px round-trip within 0.1 px. A 45-shot mosaic vs a single big render agrees on at least 99.5% of pixels. The OSM runway centreline lands on the rendered runway within 2 px.
- **Teacher**: check pass rate and contact sheets reviewed with you. Spend logged in `docs/ledger.md`.
- **LoRA**: shift 0 px, edge keep over 85%, no OCR text, and water stays blue on held-out airfield, harbour and city frames.
- **Sampler**: London seam score on the pilot ≈ the render's (about 1.0). Visual check on block joins and water.
- **Viewer**: registration test against OSM features. Live planes appear on final approach over the harbour on the active runway. Sprites are occluded behind towers. Works on phone and desktop with no horizontal scroll.
- **Each stage is resumable**: kill and restart a sampling job mid-block and confirm the outputs are byte-identical.


## Progress (as of 2026-12-01)
**Done**
- Repo, `geo.py` + round-trip tests, renderer (heading 270, 0.23 m/px), full-area render on the Mac.
- Perspective jumps fixed: they were water-height jumps. A sea-level clamp in the shader plus a padded cull camera, then a water-masked merge into `data/render/main`.
- Render cleaning (`pipeline/clean_render.py`): aircraft and shadows removed on OSM pavement plus unmapped grey aprons at ground level inside the aerodrome. OSM roads, bridges and skywalks are protected, and light masts are split from aircraft. Last run: 899 objects removed.
- Teacher bake-off (11 frames × 2 models × 3 styles, $5.53). Then round 2 (20 random frames, gouache A vs B, $1.34). The user chose **Nano Banana 2.1, gouache A**, run in batch mode.
- **Full teacher set** (`pipeline/teacher/fullset.py`): 322 frames (292 new from batch `batches/d5bu6yeph0gngzsr0odq0f5e85za69h6167s` + 30 reused), 21 of them held out as the airfield, harbour and downtown blocks. All 322 images are in `data/teacher/full/out/`. Cost $4.91. **Total spent $11.78 / $30.**
- Batch API notes: state names are `BATCH_STATE_*`; results are at `response.responsesFile`; result lines carry `key`, and images come back as JPEG. urllib downloads the 1.26 GB results file as 0 bytes, so `poll` uses curl.

**Check results** (`fullset check`, under Python 3.13 because onnxruntime has no 3.15 wheels): 29 of 322 flagged.
- 22 "edges": on a quick look, nearly all are **false positives**. They are flat grass, tarmac or marsh, where the model smooths photo texture while the geometry stays. Plan: score edge keep only on strong edges (or the OSM/height-derived edges) before deciding on retries.
- 6 "text": these are real signs in the input (EVERETT, JetBlue, BC HIGH, a stadium name), plus "32-1N" on a runway that should be allowed. Retry with the no-lettering line, or mask them in post.
- 1 "shift" (f-18432_-04096, 20 px): near-open water with boats, probably a phase-correlation miss. Check by eye.

**Next**
1. Re-score edges, decide on retries (`fullset submit` resubmits only failures, max 3 tries, cap $7), and build a `/teacher/` review grid.
2. Oscar probe: the user runs `bash slurm/probe.sh` on a login node. Every Oscar command needs explicit approval.
3. LoRA training (Qwen-Image-2.1-Turbo int8, ai-toolkit), sampler, post (including runway markings), tiles to R2, viewer, deploy.
4. Still needed from the user: MBTA V3 key, Cloudflare R2 token.

### Map review by the user (2026-12-01): done
- **308 of 322 frames pass. 14 are rejected:**
  - 5 garbled airfield text
  - 1 boat shift
  - 2 cities invented on open water
  - 1 frame with ghost planes
  - 3 frames with messy gates
  - 1 frame with land added in water (Tobin)
  - 1 frame where sand became grass and wet sand became water
- Verdicts are in `pipeline/teacher/manual_review.json`. Rules are in `docs/decisions.md`: faithful real text is OK, and invented structure on flat input is rejected automatically.
- The viewer at http://127.0.0.1:8765/ has teacher and rejected layers plus Select mode with copyable notes.
- **Next, free:**
  1. Fix cleaning at the gates and ghost planes (jet-bridge smears, faint leftover planes and shadows).
  2. Add an OSM water/coastline check per frame (catches added land and moved shorelines; the sampler water pinning reuses it).
- **Next, paid:** re-paint the airport frames whose cleaned input changed, plus the retries (about 20 frames, about $0.35 batch). This needs the Gemini prepaid credits topped up first (they are depleted). Alternatively, train on the 308.
