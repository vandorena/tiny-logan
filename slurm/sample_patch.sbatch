#!/bin/bash
# Tiny Logan patch pass over the finished full map (pipeline/sample/multidiffusion.py, TL_PATCH mode).
#   sbatch sample_patch.sbatch sea      re-sample the filler sea with the sea_fill render (rerun resumes)
#   sbatch --export=ALL,TL_BLOCKS=/oscar/scratch/$USER/tiny-logan/data/sample/north sample_patch.sbatch north
# Reads data/sample/full/{blocks.json, blocks/*/core.pt, patches/<name>/{patch.json,free.npy}} and the patch's
# colour shots (patch.json "color", e.g. data/render/seafill/color); writes data/sample/full/patches/<name>/
# {patch.pt, tiles/, log.json}. The map's own tiles are never touched. sea: ~1.8 GPU h + 40 tiles, one GPU.
#SBATCH -J tl-patch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="l40s|a40|a6000"
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o /oscar/scratch/%u/tiny-logan/runs/slurm-%j.out
set -euo pipefail

PATCH="${1:?usage: sbatch sample_patch.sbatch <patch name>}"
export TL_ROOT="/oscar/scratch/$USER/tiny-logan"
export TL_BLOCKS="${TL_BLOCKS:-$TL_ROOT/data/sample/full}"   # TL_BLOCKS=.../data/sample/north for the north rows
export TL_PATCH="$PATCH"
export TL_NAME="sample_patch_$PATCH"   # its own run folder: never resumes a training run
# same LoRA and strength as the full run
export TL_LORA="${TL_LORA:-$TL_ROOT/runs/tiny_logan_gouache_v3/tiny_logan_gouache_v3_000002000.safetensors}"
export TL_MULT="${TL_MULT:-1.5}"
SIF="$TL_ROOT/containers/pytorch-2.13-cu126.sif"
SCRIPT="$TL_ROOT/code/sample/multidiffusion.py"
P="$TL_BLOCKS/patches/$PATCH"
for f in "$TL_BLOCKS/blocks.json" "$P/patch.json" "$P/free.npy" "$TL_LORA" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml"; do
  [[ -f "$f" ]] || { echo "missing $f"; exit 1; }
done
grep -q "def run_patch" "$SCRIPT" || { echo "$SCRIPT is the old sampler (no run_patch): upload the new one"; exit 1; }
n=$(ls "$TL_BLOCKS/state/done" | grep -c '^b')
[[ "$n" -eq 30 ]] || { echo "expected 30 finished blocks, found $n"; exit 1; }
COLOR=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['color'])" "$P/patch.json")
m=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['changed']))" "$P/patch.json")
k=$(ls "$TL_ROOT/$COLOR" 2>/dev/null | wc -l)
[[ "$k" -eq "$m" ]] || { echo "expected $m patch shots in $TL_ROOT/$COLOR, found $k"; exit 1; }

export HF_HOME="$TL_ROOT/hf" MODELS_PATH="$TL_ROOT/models"   # same as train.sbatch
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID on $(hostname), patch $PATCH, LoRA $TL_LORA x$TL_MULT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

cd "$TL_ROOT/code/ai-toolkit"
apptainer exec --nv --bind "$TL_ROOT" "$SIF" "$TL_ROOT/venv/bin/python" "$SCRIPT" "$TL_ROOT/train/lora_sample.yaml"
