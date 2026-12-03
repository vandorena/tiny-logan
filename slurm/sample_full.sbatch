#!/bin/bash
# Tiny Logan full-map MultiDiffusion: 2 array tasks = 2 GPUs sharing one block queue (pipeline/sample/multidiffusion.py).
#   sbatch sample_full.sbatch          start (or restart: finished blocks are skipped, a killed block resumes)
# Reads data/sample/full/blocks.json (prep_blocks.py) and the cleaned render shots in data/render/color;
# writes data/sample/full/{blocks,state,tiles}/ on scratch. ~13 GPU h of sampling + decoding: ~7 h on 2 GPUs.
#SBATCH -J tl-full
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a40|a6000"
#SBATCH --array=0-1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 16:00:00
#SBATCH -o /oscar/scratch/%u/tiny-logan/runs/slurm-%A_%a.out
set -euo pipefail

export TL_ROOT="/oscar/scratch/$USER/tiny-logan"
export TL_BLOCKS="$TL_ROOT/data/sample/full"
export TL_NAME="sample_full_$SLURM_ARRAY_TASK_ID"   # its own run folder per task: never resumes a training run
# chosen 2026-12-03: v3 step 2000 at strength 1.5 (same as the pilot)
export TL_LORA="${TL_LORA:-$TL_ROOT/runs/tiny_logan_gouache_v3/tiny_logan_gouache_v3_000002000.safetensors}"
export TL_MULT="${TL_MULT:-1.5}"
SIF="$TL_ROOT/containers/pytorch-2.13-cu126.sif"
SCRIPT="$TL_ROOT/code/sample/multidiffusion.py"
for f in "$TL_BLOCKS/blocks.json" "$TL_LORA" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml" "$TL_ROOT/data/render/color/+000_+000.png"; do
  [[ -f "$f" ]] || { echo "missing $f"; exit 1; }
done
n=$(ls "$TL_ROOT/data/render/color" | wc -l)
[[ "$n" -eq 391 ]] || { echo "expected 391 render shots, found $n"; exit 1; }
# stagger the second task so the two do not load the model from scratch at the same moment
[[ "$SLURM_ARRAY_TASK_ID" == "0" ]] || sleep 60

export HF_HOME="$TL_ROOT/hf" MODELS_PATH="$TL_ROOT/models"   # same as train.sbatch (not offline, see there)
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1

echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), LoRA $TL_LORA x$TL_MULT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

cd "$TL_ROOT/code/ai-toolkit"
apptainer exec --nv --bind "$TL_ROOT" "$SIF" "$TL_ROOT/venv/bin/python" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml"
