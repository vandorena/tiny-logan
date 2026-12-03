#!/bin/bash
# Tiny Logan MultiDiffusion sampler on one 48 GB GPU (pipeline/sample/multidiffusion.py).
#   pilot (2560 px, ~15-30 min incl. model load):   sbatch sample.sbatch pilot_harbour
#   with the no-blending baseline for seams:          sbatch --export=ALL,TL_SOLO=1 sample.sbatch pilot_harbour
#   other LoRA or strength:   --export=ALL,TL_LORA=<file>.safetensors,TL_MULT=1.0
# Reads data/sample/<region>/{render.png,windows.json} (from prep_region.py, synced by rsync);
# writes data/sample/<region>/out/ on scratch. Resumes from the last saved step if rerun.
#SBATCH -J tl-sample
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a40|a6000"
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /oscar/scratch/%u/tiny-logan/runs/slurm-%j.out
set -euo pipefail

REGION="${1:?usage: sbatch sample.sbatch <region>}"
export TL_ROOT="/oscar/scratch/$USER/tiny-logan"
export TL_REGION="$TL_ROOT/data/sample/$REGION"
export TL_NAME="sample_$REGION"   # its own run folder: never resumes a training run
# chosen 2026-12-03: v3 step 2000 at strength 1.5
export TL_LORA="${TL_LORA:-$TL_ROOT/runs/tiny_logan_gouache_v3/tiny_logan_gouache_v3_000002000.safetensors}"
export TL_MULT="${TL_MULT:-1.5}"
SIF="$TL_ROOT/containers/pytorch-2.13-cu126.sif"
SCRIPT="$TL_ROOT/code/sample/multidiffusion.py"
for f in "$TL_REGION/render.png" "$TL_REGION/windows.json" "$TL_LORA" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml"; do
  [[ -f "$f" ]] || { echo "missing $f"; exit 1; }
done

export HF_HOME="$TL_ROOT/hf" MODELS_PATH="$TL_ROOT/models"   # same as train.sbatch (not offline, see there)
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname), region $REGION, LoRA $TL_LORA x$TL_MULT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

cd "$TL_ROOT/code/ai-toolkit"
apptainer exec --nv --bind "$TL_ROOT" "$SIF" "$TL_ROOT/venv/bin/python" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml"
