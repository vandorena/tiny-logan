# Oscar: what this account can use (probe run 2026-12-01)

## Queues (QoS), per user
| QoS | Limit | Use |
|---|---|---|
| norm-gpu | 2 GPUs, 12 CPUs, 192 GB RAM | training (1 GPU), sampling (2 GPUs) |
| gpu-debug | 4 GPUs, 8 CPUs, 96 GB RAM | short tests (walltime limit not yet checked) |
| normal | 64 CPUs, 492 GB RAM | CPU jobs (final decode/assembly) |

From `sacctmgr show qos`:
- **gpu-debug: MaxWall 1 h.** Use it for quick tests only.
- **norm-gpu: no MaxWall and no GrpTRESMins at the QoS level.** Any time limit comes from the `gpu` partition or the account association. Check with
  `scontrol show partition gpu | grep -o "MaxTime=[^ ]*"` and
  `sacctmgr show assoc user=$USER format=account,qos%30,maxwall,grptresmins -P`.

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
