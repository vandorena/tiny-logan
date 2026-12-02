#!/bin/bash
# Back up Tiny Logan training results from scratch (purged after 30 days unread) to ~/data (not purged).
# Run on an Oscar LOGIN node:   bash backup.sh
#
# Copies:  runs/<run>/*.safetensors (LoRA checkpoints), runs/<run>/samples, runs/<run>/*.yaml (configs as run),
#          runs/slurm-*.out (job logs), train/ (configs), code/requirements.oscar.txt + constraints.oscar.txt
# Skips:   optimizer.pt (only needed to resume a run; add --with-optimizer to include it),
#          container, venv, models, hf cache, latent/text caches: all rebuilt by setup_env.sh / training.
# Safe to re-run at any time, also while jobs are training: it only adds or updates files in the backup,
# never deletes anything, and never writes to scratch.
set -euo pipefail

SRC="/oscar/scratch/$USER/tiny-logan"
DST="$HOME/data/tiny-logan/backup"
OPT=(--exclude "optimizer.pt")
[[ "${1:-}" == "--with-optimizer" ]] && OPT=()

[[ -d "$HOME/data" ]] || { echo "no ~/data folder on this account"; exit 1; }
mkdir -p "$DST"

echo "== runs (checkpoints, samples, configs, logs) -> $DST/runs"
rsync -a "${OPT[@]}" \
  --include "*/" --include "*.safetensors" --include "*.yaml" --include "*.pt" \
  --include "*.jpg" --include "slurm-*.out" --exclude "*" \
  "$SRC/runs/" "$DST/runs/"

echo "== training configs -> $DST/train"
rsync -a "$SRC/train/" "$DST/train/"

echo "== pinned package lists -> $DST/code"
mkdir -p "$DST/code"
cp -p "$SRC"/code/{requirements,constraints}.oscar.txt "$DST/code/" 2>/dev/null || true
git -C "$SRC/code/ai-toolkit" rev-parse HEAD > "$DST/code/ai-toolkit.commit"

echo "== done $(date '+%F %T'). Backup contents:"
du -sh "$DST"/* 2>/dev/null
for d in "$DST"/runs/*/; do
  printf '   %-28s %3d checkpoints, %3d samples\n' "$(basename "$d")" \
    "$(find "$d" -maxdepth 1 -name '*.safetensors' | wc -l)" "$(find "$d/samples" -name '*.jpg' 2>/dev/null | wc -l)"
done
