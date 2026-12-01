#!/bin/bash
# One-time setup of the Tiny Logan training environment on Oscar.
# Run inside a CPU interactive session (not on the login node, which Arbiter2 throttles for heavy work):
#   interact -n 4 -m 16g -t 2:00:00
#   bash setup_env.sh
# Needs internet on the compute node (probe.sh --gpu reports this).
#
# Writes ONLY under /oscar/scratch/$USER/tiny-logan (nothing in home, no modules loaded, no GPU used).
# Safe to re-run: every step skips work that is already done.
# Downloads about 3 GB (container) + about 17.5 GB (model files) + Python packages. All sources are public, no login.
set -euo pipefail

# real path, not the ~/scratch symlink, so the container bind resolves
ROOT="/oscar/scratch/$USER/tiny-logan"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Not inside a Slurm job. Start one first:  interact -n 4 -m 16g -t 2:00:00"; exit 1
fi
AITK_COMMIT="e811eda3e4ab1684542eafc63ad3648d8dc532d9"   # ai-toolkit version checked on 2026-12-01
# CUDA 12.6 build: Oscar GPU driver is 575 (A40, 2026-12-01); CUDA 13 needs >= 580
IMAGE="docker://pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime"
SIF="$ROOT/containers/pytorch-2.13-cu126.sif"

echo "== 1. folders under $ROOT"
mkdir -p "$ROOT"/{containers,code,models,hf,data,runs,apptainer_cache,apptainer_tmp}
# keep apptainer's cache and temp files on scratch (home is only 100 GB)
export APPTAINER_CACHEDIR="$ROOT/apptainer_cache" APPTAINER_TMPDIR="$ROOT/apptainer_tmp"
# Hugging Face cache and the toolkit's model folder, both on scratch
export HF_HOME="$ROOT/hf" MODELS_PATH="$ROOT/models"

echo "== 2. PyTorch container (about 3 GB; image converted to one .sif file)"
if [[ ! -f "$SIF" ]]; then
  apptainer pull "$SIF" "$IMAGE"
else
  echo "   already there"
fi
run() { apptainer exec --bind "$ROOT" "$SIF" "$@"; }   # run a command inside the container
run python -c "import torch; print('   torch', torch.__version__, 'built for CUDA', torch.version.cuda)"

echo "== 3. ai-toolkit source, pinned to $AITK_COMMIT"
if [[ ! -d "$ROOT/code/ai-toolkit/.git" ]]; then
  git clone https://github.com/ostris/ai-toolkit.git "$ROOT/code/ai-toolkit"
fi
git -C "$ROOT/code/ai-toolkit" fetch --quiet origin "$AITK_COMMIT" 2>/dev/null || true
git -C "$ROOT/code/ai-toolkit" checkout --quiet "$AITK_COMMIT"
git -C "$ROOT/code/ai-toolkit" submodule update --init --recursive --quiet

echo "== 4. Python packages in a venv on scratch (uses the container's torch)"
# The container's Ubuntu Python has no ensurepip, so the venv is made without pip and borrows the
# container's pip through --system-site-packages. --clear replaces a half-made venv from an earlier failed run.
run python -m pip --version >/dev/null || { echo "container python has no pip"; exit 1; }
if [[ ! -f "$ROOT/venv/.ok" ]]; then
  run python -m venv --system-site-packages --without-pip --clear "$ROOT/venv"
  touch "$ROOT/venv/.ok"
fi
PIP=("$ROOT/venv/bin/python" -m pip)
run "${PIP[@]}" install --quiet --upgrade pip
# The container has no git, so git+https lines become GitHub zip archives of the same commit
# (ai-toolkit's only one: diffusers@c943837). requirements.txt is requirements_base.txt + scipy.
REQ="$ROOT/code/requirements.oscar.txt"
sed -E 's#^git\+https://github\.com/([^/]+)/([^@]+)\.git@(.+)$#https://github.com/\1/\2/archive/\3.zip#' \
  "$ROOT/code/ai-toolkit/requirements_base.txt" > "$REQ"
grep -v '^-r ' "$ROOT/code/ai-toolkit/requirements.txt" >> "$REQ"
if grep -q '^git+' "$REQ"; then echo "unhandled git+ line in $REQ"; exit 1; fi
# keep the container's torch: a different torch from PyPI could bring the wrong CUDA build
CON="$ROOT/code/constraints.oscar.txt"
run python -c "
import importlib.metadata as m
for p in ('torch', 'torchvision', 'torchaudio'):
    try: print(f'{p}=={m.version(p)}')
    except m.PackageNotFoundError: pass" > "$CON"
echo "   keeping: $(tr '\n' ' ' < "$CON")"
run "${PIP[@]}" install --quiet -r "$REQ" -c "$CON" "huggingface_hub[cli]"
# make sure the hf command lands in the venv even if huggingface_hub was already in the container
[[ -x "$ROOT/venv/bin/hf" ]] || run "${PIP[@]}" install --quiet --no-deps --force-reinstall "huggingface_hub[cli]"
# opencv-python (the GUI build) needs libgthread/GLib, which the slim container lacks; swap in the
# headless build of the same version (same cv2 module). Both share the cv2 folder, so the headless
# one is force-reinstalled after the GUI one is removed.
CV_VER=$(run "${PIP[@]}" show opencv-python 2>/dev/null | awk '/^Version:/{print $2}' || true)
if [[ -n "$CV_VER" ]]; then
  run "${PIP[@]}" uninstall --quiet -y opencv-python
  run "${PIP[@]}" install --quiet --force-reinstall --no-deps "opencv-python-headless==$CV_VER"
fi
run "$ROOT/venv/bin/python" -c "import cv2; print('   cv2', cv2.__version__)"
run "$ROOT/venv/bin/python" -c "import torch, diffusers, transformers; print('   ok: torch', torch.__version__, '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)"
# import the job chain run.py imports, to catch missing system libraries here rather than in a GPU job.
# (extensions_built_in.diffusion_models is left out: OmniGen2 queries the GPU at import, so it needs a GPU node.)
( cd "$ROOT/code/ai-toolkit" && run "$ROOT/venv/bin/python" -c "
from jobs import ExtensionJob
print('   ok: ai-toolkit imports')" )

echo "== 5. model files (about 17.5 GB, only what training loads)"
HF="$ROOT/venv/bin/hf"
# Comfy-Org repack, into MODELS_PATH in the ComfyUI layout the toolkit looks for first
run "$HF" download Comfy-Org/Qwen-Image-2.1 \
  diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  vae/qwen_image_2.1_vae_bf16.safetensors \
  --local-dir "$MODELS_PATH"
# base repo: configs + processor only (no weights)
run "$HF" download Qwen/Qwen-Image-2.1 --exclude "*.safetensors"
# ostris training adapter for the turbo model
run "$HF" download ostris/qwen_image_2_turbo_training_adapter qwen_image_2_turbo_training_adapter_v1.safetensors

echo "== done. disk used:"
du -sh "$ROOT"/{containers,code,venv,models,hf} 2>/dev/null
