#!/bin/bash
# Back up Tiny Logan training results from scratch (purged after 30 days unread) to ~/data, or to
# ~/tiny-logan-backup in home when ~/data is not writable (both are not purged).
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
OPT=(--exclude "optimizer.pt")
[[ "${1:-}" == "--with-optimizer" ]] && OPT=()

# ~/data if this account may write there; otherwise home (not purged, nightly snapshots, 100 GB).
# Exploratory accounts without a PI share a data space they cannot create folders in.
if mkdir -p "$HOME/data/tiny-logan/backup" 2>/dev/null; then
  DST="$HOME/data/tiny-logan/backup"
else
  DST="$HOME/tiny-logan-backup"
  mkdir -p "$DST"
fi
echo "== backing up to $DST"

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
