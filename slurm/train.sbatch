#!/bin/bash
# Tiny Logan LoRA training (Qwen-Image 2.1 Turbo, ai-toolkit) on one 48 GB GPU.
#   smoke test (30 steps, 1 sample):  sbatch -t 01:00:00 train.sbatch smoke
#   full run v1 (3000 steps):         sbatch train.sbatch
#   other variant, e.g. v2:           sbatch train.sbatch v2     (uses train/lora_gouache_v2.yaml)
# Reads only what setup_env.sh and the rsync put under /oscar/scratch/$USER/tiny-logan; writes to runs/ there.
#SBATCH -J tl-lora
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a40|a6000"
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /oscar/scratch/%u/tiny-logan/runs/slurm-%j.out
set -euo pipefail

export TL_ROOT="/oscar/scratch/$USER/tiny-logan"   # the configs read ${TL_ROOT}
CFG="$TL_ROOT/train/lora_gouache.yaml"
[[ -n "${1:-}" ]] && CFG="$TL_ROOT/train/lora_gouache_$1.yaml"
[[ -f "$CFG" ]] || { echo "no config $CFG"; exit 1; }
SIF="$TL_ROOT/containers/pytorch-2.13-cu126.sif"

# weights are already on scratch and ai-toolkit reads the cache first. Not offline: transformers looks
# up optional files that Qwen/Qwen-Image-2.1 does not have (processor/config.json), and offline it cannot
# tell "missing on the hub" from "not downloaded". Compute nodes reach huggingface.co (probe 2026-12-01).
export HF_HOME="$TL_ROOT/hf" MODELS_PATH="$TL_ROOT/models"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname), config $CFG"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

cd "$TL_ROOT/code/ai-toolkit"
# --nv exposes the GPU inside the container; apptainer passes the exports above through
apptainer exec --nv --bind "$TL_ROOT" "$SIF" "$TL_ROOT/venv/bin/python" run.py "$CFG"
