# Oscar: what this account can use (probe run 2026-12-01)

## Queues (QoS), per user
| QoS | Limit | Use |
|---|---|---|
| norm-gpu | 2 GPUs, 12 CPUs, 192 GB RAM | training (1 GPU), sampling (2 GPUs) |
| gpu-debug | 4 GPUs, 8 CPUs, 96 GB RAM | short tests (walltime limit not yet checked) |
| normal | 64 CPUs, 492 GB RAM | CPU jobs (final decode/assembly) |

From `sacctmgr show qos`:
- **gpu-debug: MaxWall 1 h.** Use it for quick tests only.
- **norm-gpu: no time limit and no GPU-minute cap** at any level: QoS, partition `gpu` (MaxTime=UNLIMITED) and account association (all empty).
  The plan's "5760 GPU-min, 48 h" assumption does not apply. We still set an explicit `--time` on every job (about 12 h for training), as a courtesy and to help the scheduler start it sooner.

## GPUs in partition `gpu`
- **48 GB cards:** L40S (15 nodes, about 116 cards), A40 (3 nodes), RTX A6000 (4 nodes). One A6000 node carries the `a40` feature tag.
  Request with `--constraint="l40s|a40|a6000"`.
- 24 GB cards (too small for Qwen-Image training at our settings): A5000, A5500, RTX 3090, Quadro RTX 6000.

## Storage
- home: 100 GB soft limit. Keep only code here.
- **scratch** (`~/scratch` -> `/oscar/scratch/<user>`): 512 GB soft, 10 TB hard. Weights, frames, checkpoints and latents go here.
  Note that CCV purges old scratch files; check the policy before leaving anything there long-term.
- data: 0.88 TB. jobtmp: 1 TB per job, very fast, for temporary files inside a job.

## Network and tools
- The login node reaches huggingface.co (200) and pypi.org (200), so weights and packages can be downloaded on Oscar.
- Compute-node internet is unknown (`probe.sh --gpu` would test it). Plan: download on the login or transfer node.
- Apptainer 1.4.5 is installed, so we use a container instead of modules. `module avail cuda` printed nothing useful, and the container brings its own CUDA anyway.

## Training stack (checked 2026-12-01)
- ai-toolkit at commit `e811eda`. Arch `qwen_image_2`; Turbo is selected with `model_kwargs.turbo: true`.
- Turbo training goes through ostris' **training adapter** (`assistant_lora_path`): `ostris/qwen_image_2_turbo_training_adapter/qwen_image_2_turbo_training_adapter_v1.safetensors`.
- Weights come from the `Comfy-Org/Qwen-Image-2.1` repack (int8 convrot, qtype `convrot8`), read from `MODELS_PATH`. Configs and processor come from `Qwen/Qwen-Image-2.1`. Neither repo is gated; both use the qwen-research licence.
- Only about 17.5 GB of the 123 GB repack is needed: the turbo DiT int8 (7.26 GB), the Qwen3-VL-8B text encoder int8 (9.35 GB), the VAE (0.68 GB) and the adapter (0.16 GB).
- GPU probe (job 9871744, gpu1504): NVIDIA A40, **driver 575.57.08**, 46 GB. Compute nodes **reach huggingface.co (200)**.
- So the container is `pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime` (CUDA 13 needs driver ≥ 580). Other node types may run other drivers; CUDA 12.6 runs on any driver ≥ 560.
- Setup script: `slurm/setup_env.sh`. Login node only; it writes only under `~/scratch/tiny-logan`.

## Checked against CCV docs (2026-12-01)
- QoS `gpu-debug` belongs to the `gpu-debug` partition (1 node, 8 GPUs), not to `-p gpu`. The GPU probe now uses `-p gpu` with the 48 GB constraint and default `norm-gpu`.
- Arbiter2 throttles heavy login-node work (CPU/mem to 80% for 30 min). `setup_env.sh` now runs inside `interact -n 4 -m 16g -t 2:00:00` and exits if not in a job.
- `~/scratch` is a symlink. Container binds use the real path `/oscar/scratch/$USER`.
- Scratch purges files not *read* for 30 days. Copy kept checkpoints to `~/data` or locally.
- CCV keeps prebuilt NGC containers in `/oscar/runtime/software/external/ngc-containers/`; worth checking before pulling.
- Copy files with `scp file <user>@ssh.ccv.brown.edu:~/` (the trailing `:` matters) or via `transfer.ccv.brown.edu`.

## Setup result (2026-12-01, `setup_env.sh` in an interact session)
- Container: torch 2.13.0+cu126, torchvision 0.28.0+cu126, torchaudio 2.11.0+cu126 (kept by constraints file).
- venv: diffusers 0.39.0.dev0 (commit c943837), transformers 5.5.3, huggingface_hub 1.23.0 (pinned by ai-toolkit; do not `hf update`).
- Snapshots: `Qwen/Qwen-Image-2.1` d26bb61, `ostris/qwen_image_2_turbo_training_adapter` bf44edf.
- Disk: container 3.6 G, code 81 M, venv 1.6 G, models 17 G, hf 183 M (about 22.5 G of 512 G).
- Harmless warnings: `huggingface-hub 1.23.0 does not provide the extra 'cli'` (hf is built in), `spin requires click<8.4` (container build tool, unused), unauthenticated HF requests.

## Queue notes
- First LoRA smoke test (2026-12-01) failed in 39 s on gpu3005 (L40S, **driver 615**): `opencv-python` needs libgthread. Fixed in `setup_env.sh` (headless OpenCV).
- Resubmitted as 9879928 (`gpu`) and 9889764 (`gpu-debug`). Both pending for hours: on 2026-12-01 at about 16:05 CCV marked almost every GPU node `boot` (drain, then reboot; `sinfo -R`), apparently a rolling driver update during the first-Tuesday maintenance. With no walltime cap on `gpu`, a node only reboots once its longest job ends, so this can take a while. Only gpu3005 and gpu3103 took new jobs. No reservation, and nothing wrong with our jobs.
- `draining@` = no new jobs, reboot pending. `mixed-` = free GPUs held for higher-priority pending jobs.
- Useful checks: `squeue -u $USER -o "%.10i %.10P %.2t %.10M %.30R"`, `sinfo -p gpu -t idle,mixed`, `sinfo -R -p gpu`, `scontrol show reservation`.

## Smoke test result (2026-12-02, gpu-debug)
- Full path works: DiT + adapter + TE (pre-quantized convrot8 kept) + VAE load, 301 pairs in one 1024 bucket.
- Caching (on disk in `data/lora/target`, reused by later runs): latents 52 s, text embeddings 2 min 40 s; TE then unloaded.
- **9.68 s/step** at batch 1, 1024 px; loss 0.11 at step 30. Full 3000 steps is about 8 h, inside the 12 h limit. Samples about 20 s each.
- Samples (`data/oscar/smoke_samples`, runway holdout): step 0 (base turbo) invents a village and a lake on grass; step 30 already keeps grass as grass with aligned runways. Hold-short text is garbled, as in the teacher; designators are painted in post.
- Full run job 9940059 on gpu2708 (L40S), started 2026-12-02: **6.93 s/step**, about 5 h 45 min for 3000 steps. A40/A6000 ran 9.68 s/step.
- Step 500 (`data/oscar/v1_samples`, `pipeline/train/sample_grid.py`): faithful on all 4 holdouts (step 0 invented land or water on 3 of 4), but under-stylised: water and facades still close to the render. Check 1000/1500; if still photographic, a second run with a higher lr or more steps.
- Alignment (`pipeline/train/align_check.py`): step 0 is shifted (Seaport 6.9/17.4 px, tiles up to 35 px; runway 11.7 px); **step 500 is aligned to 0.04–0.15 px**, tile median 0.08–0.15 px, the same as the teacher. Edge keep at 500 matches or beats the teacher (Seaport 0.65 vs 0.63, towers 0.73 vs 0.79, runway 0.51 vs 0.69).
- The Seaport teacher painting added boats that are not in the render (a red ship top centre, one bottom right); step 500 did not copy them.
- Step 1000: still aligned (0.03–0.11 px); edge keep up on towers (0.78, teacher 0.79) and Seaport (0.68). Style moving slowly: warmer palette, softer facades, Seaport water bluer. Open water still close to the render (no painted ripples). Runway has a warm yellow cast; watch it at 1500.
- Step 1500: geometry best yet (edge keep runway 0.75, towers 0.82, Seaport 0.71; all above or near the teacher; shift < 0.11 px). Style stalled: water still the render's dark grey-blue (no painted ripples), and a growing warm/yellow cast (runway mean RGB 154,143,103 vs teacher 129,128,102; blue 10–15 below the teacher on towers and Seaport). Proposed a parallel v2 run on the second GPU.
- Step 2000: geometry steady (edge keep runway 0.70, towers 0.81, Seaport 0.75; shift < 0.1 px). The warm cast eased (runway mean 142,134,96 vs 154,143,103 at 1500; teacher 129,128,102), but the Seaport water went darker and duller (117,117,107 vs teacher 126,133,129). Open water still render-like. Style plateau confirmed; v2 (lr 2e-4) queued.
- Step 2500: plateau with drift. Edge keep slightly down (runway 0.64, towers 0.78, Seaport 0.72); one runway tile at 0.76 px (others below 0.3). Colours swing back warm (runway 148,138,100). Open water a little lighter, otherwise still render-like. Best v1 so far on these 4 frames: step 2000 (geometry plus the least colour cast).
- **v1 final (step 3000):** geometry as good as 2000 (edge keep runway 0.69, towers 0.80, Seaport 0.75; shift < 0.1 px) and the closest colours yet (mean |RGB − teacher| over the 4 samples: 7.1, vs 9.4 at 2000 and 8.6 at 2500). Style unchanged: lightly painted, water still render-like. So step 3000 replaces 2000 as the best v1 checkpoint on these 4 frames. To be confirmed on all 21 holdouts.
- **v2 (lr 2e-4), steps 500/1000:** alignment still fine (shift < 0.15 px), but the tone swings harder than v1. At 1000 it is brighter and hazier, not more painterly: open water mean 82,101,103 vs teacher 40,59,67; runway edge keep 0.48 (v1 at 1000: 0.50). Seaport water hue is closer to the teacher, but flat, with no ripples. Judge again at 1500–2000. `/lora/` page now has a run switch and a "v1, same step" comparison.
- `~/data` on this account (`data+nopi`) is a shared space without write access at its top level. Backups go to `~/tiny-logan-backup` in home (not purged, nightly snapshots). `slurm/backup.sh` picks this automatically.
