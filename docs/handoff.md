# Tiny Logan: handoff (2026-12-01)

The project is an isometric illustrated map of Boston Logan, the harbour and downtown, in the line of Isometric NYC, Tiny London and Isometric Toronto.
- The full plan is in `docs/plan.md`. Decisions are in `docs/decisions.md`, gotchas in `docs/learnings.md`, spend in `docs/ledger.md`, and Oscar facts in `docs/oscar.md`.
- **Status:** renders are done, cleaning is done, and the **teacher set is complete (322/322 frames pass)**. Oscar has been probed, and the setup script is written but not yet run. The next step is LoRA training.

## Working rules (from the user / CLAUDE.md)
- Commit small and often, with no co-author or attribution lines and short messages, and **push after every commit**.
- **Ask before anything that costs money**, and log every paid call in `docs/ledger.md`. The budget is **under $30**.
- **Oscar:** never ssh or run anything there automatically. The user runs every command, after a line-by-line explanation of what it does, because it is not the user's system.
- Secrets live in `.env` (gitignored, never printed). `.env.example` stays blank. Keep the user's name, username and email out of committed files and external requests.
- Ask questions often. Real signs copied faithfully are fine; invented or garbled text is not.

## Spend: $12.50 of $30
| Item | $ |
|---|---|
| Teacher bake-off (Pro + 2.1, 11 frames × 3 styles) | 5.53 |
| Round 2 (20 frames, gouache A vs B) | 1.34 |
| Full set batch (292 frames) | 4.91 |
| Re-paint after cleaning fix + retries (37) | 0.62 |
| Third text try (5) | 0.08 |
| Manual redo, hangar signs (1) | 0.02 |
- Gemini runs on prepaid credits. The user topped up $5, and about $0.72 of that is used.
- The full-set script refuses to go over **$7 total** (`CAP_USD` in `pipeline/teacher/fullset.py`). Batch price is $0.0168 per 1K image for `gemini-nano-banana-2.1`.

## What was built, in pipeline order
1. **Render** (`pipeline/render/`)
   - Playwright + three.js + 3d-tiles-renderer over Google 3D tiles (Cesium ion).
   - Orthographic camera, heading 270°, 30° tilt, 0.23 m/px, 2048 px shots.
   - Canvas is 47104 × 34816 px, 391 shots, in `data/render/main`.
   - **Sea clamp:** water heights were jumping, which caused the perspective breaks. The fix is an `onBeforeCompile` vertex clamp at ellipsoidal MSL −28.4 m with curvature correction, plus a cull camera padded 128 px. It was merged into `main` through a water mask only (`merge_sea.py`). Backup: `data/render/main/backups/sea-20261130-231455`.
2. **OSM** (`pipeline/osm.py`)
   - aeroway, buildings_logan, highways_logan and water, cached in `data/osm/`.
   - Overpass, with kumi.systems as the fallback.
3. **Cleaning** (`pipeline/clean_render.py` → `data/render/clean/{color,height,mask}`)
   - Aircraft are removed where they stand more than 1.8 m above robust pavement ground and their dropped footprint falls on OSM pavement, or on grey ground-level apron inside the aerodrome.
   - Kept: buildings, jet bridges, major or elevated roads, and light masts (split from aircraft).
   - **Shadows:** for each shot, a sun vector is found by projecting aircraft pixels along height and searching for the darkest footprint. A second pass catches compact dark leftovers.
   - **Fill:** smooth colour plus borrowed texture, taken from ground-level pavement only, never from shadow-dark pixels.
   - Last run: 899 objects. Mask values: 100 = removed, 200 = hole.
4. **Teacher** (`pipeline/teacher/`)
   - Model **Nano Banana 2.1 (`gemini-nano-banana-2.1`), gouache prompt A**, chosen by the user.
   - Prompt = `FIDELITY` + gouache style + a water sentence for each frame (`bakeoff.py`).
   - `fullset.py` steps:
     - `select`: stratified frames + 3 held-out blocks
     - `refresh`: re-crop after re-cleaning and mark changed frames stale
     - `submit`: Gemini Batch API, JSONL upload
     - `poll`: downloads through **curl**, because urllib reads 0 bytes
     - `check`: see below
   - `check` measures:
     - shift (phase correlation)
     - **structural** edge keep, failing below 0.30
     - invented structure on flat input (input < 2000 and output > 6000 edges)
     - neon
     - OCR text compared against the input (faithful text passes)
   - Max 3 tries per frame. Manual verdicts in `pipeline/teacher/manual_review.json` (`reject` / `keep` / `redo` with a per-frame `prompt` and `allow_text`) override the automatic checks.
   - **Result:** 322 frames in `data/teacher/full/` (`set.json`, `frames/{color,height,mask}`, `out/`, `checks.json`, `batches.jsonl`). 21 are held out (airfield, harbour and downtown blocks); 30 are reused from the bake-off and round 2. Old outputs are in `out_stale/`.
   - **Python 3.13 is needed** for OCR (`--python 3.13 --with rapidocr-onnxruntime`), because onnxruntime has no 3.15 wheels.
5. **Viewer** (local only)
   - `python3 -m http.server 8765` in `data/preview`.
   - `/`: the cleaned render. Layers: teacher images (T), rejected (R, red borders), frame outlines, and **Select mode (S)**, which builds copyable notes per frame (saved in localStorage).
   - `/teacher/`: review grid. `/bakeoff/` and `/round2/`: comparison grids.
   - Rebuild with:
     - `pipeline/render/preview_dzi.py`, then `pipeline/teacher/overlay_dzi.py`
     - `bakeoff_viewer.py <out> <round_dir>` and `fullset_viewer.py`
   - Rebuilding the main preview wipes `data/preview`, so rebuild the other grids after it.

## Review history
- The user rejected:
  - 2 cities invented on open water (an automatic check now catches these)
  - ghost planes and messy gates (fixed in cleaning, then re-painted)
  - land added by the Tobin pier
  - sand painted as grass and wet sand painted as water on a Winthrop beach
- All of these re-painted cleanly.
- Airfield hold-short text was garbled twice, so the third try asked for blank lettering.
- The hangar frame `f+03072_-03072` was redone to keep the real JetBlue and American signs.
- `f+00000_-01024` has slightly blue-tinted tarmac; the user chose to leave it for post-processing.

## Oscar (see `docs/oscar.md`)
- QoS `norm-gpu`: 2 GPUs, 12 CPUs, 192 GB. **No walltime and no GPU-minute cap.** `gpu-debug`: 1 hour maximum.
- 48 GB cards (L40S ×~116, A40, A6000) via `--constraint="l40s|a40|a6000"`.
- Storage: scratch 512 GB, home 100 GB.
- The login node reaches Hugging Face and PyPI. Apptainer 1.4.5 is available.
- **Training stack** (verified in source):
  - ai-toolkit `e811eda`, arch `qwen_image_2`, `model_kwargs.turbo: true`, `qtype convrot8`
  - weights from `Comfy-Org/Qwen-Image-2.1` in `MODELS_PATH`
  - adapter `ostris/qwen_image_2_turbo_training_adapter/..._v1.safetensors`
  - configs from `Qwen/Qwen-Image-2.1`
  - about 17.5 GB to download
- `slurm/probe.sh` was run (no `--gpu`). It has since been updated: `--gpu` now prints the **driver version**, uses the debug QoS, and only takes 48 GB cards.
- `slurm/setup_env.sh` has been **run successfully**. It writes only under `~/scratch/tiny-logan`: container, pinned ai-toolkit, venv, model files.

## Next steps
1. ~~GPU probe~~ done; ~~smoke test~~ passed 2026-12-02 (see `docs/oscar.md`): A40, driver 575.57.08, compute nodes have internet. `setup_env.sh` now uses the `2.13.0-cuda12.6-cudnn9-runtime` container.
2. ~~Setup~~ done in an interact session; versions and disk use in `docs/oscar.md`. Then check the printed versions and disk use.
3. **Claude:** (written 2026-12-01: `pipeline/train/prep_lora.py` builds `data/lora/` (301 pairs, 21 holdout) and `train/lora_gouache{,_smoke}.yaml`; `slurm/train.sbatch` runs either, `smoke` arg for the 30-step test. GPUs: any 48 GB card. Smoke test before the full run.)
   - Write the LoRA config: edit mode, control = cleaned render and target = teacher output; rank 32, lr 1e-4, about 3000 steps, checkpoints every 500; 1024 px; exclude holdout frames.
   - Write `slurm/train.sbatch` with `--time` about 12 h and the 48 GB constraint (not offline, see learnings).
   - Prepare the rsync of `data/teacher/full` to scratch.
   - Explain each command before the user runs it.
4. Later steps:
   - choose a checkpoint on the held-out frames
   - MultiDiffusion sampler (`pipeline/sample/`) on 2 GPUs
   - post-processing: tone, shift, rim, water scrub, **paint runway markings**
   - an OSM water and coastline check (also used for water pinning in the sampler)
   - DZI to R2, viewer overlays (planes, MBTA, ferries, traffic), deploy
5. **Still needed from the user:** an MBTA V3 API key and a Cloudflare R2 token.

## Quick commands
```bash
# preview server
cd data/preview && python3 -m http.server 8765 --bind 127.0.0.1
# teacher pipeline (Python 3.13 for OCR)
PYTHONPATH=. uv run --python 3.13 --with pillow --with numpy --with scipy --with shapely \
  --with opencv-python-headless --with rapidocr-onnxruntime python -m pipeline.teacher.fullset {select|refresh|submit|poll|check}
# re-clean renders, then refresh frames
PYTHONPATH=. uv run --with pillow --with numpy --with scipy --with shapely --with opencv-python-headless python -m pipeline.clean_render
# map overlay layers
PYTHONPATH=. uv run --with pillow python -m pipeline.teacher.overlay_dzi
```
