#!/bin/bash
# Read-only probe of what this Oscar account can use. Changes nothing, installs nothing.
# Run on an Oscar LOGIN node:   bash probe.sh
# Optional GPU check (~5 GPU-minutes of the exploratory quota): bash probe.sh --gpu

echo "== account, partitions, QOS limits =="
myaccount 2>/dev/null || echo "(myaccount not available)"

echo; echo "== GPU partition: node types, GPU models, features =="
sinfo -p gpu -o "%.12P %.6D %.8c %.10m %.40G %f" 2>/dev/null | sort -u | head -40

echo; echo "== storage quotas =="
checkquota 2>/dev/null || quota -s 2>/dev/null || echo "(no quota tool)"
echo "scratch dir: $HOME/scratch"; ls -ld "$HOME/scratch" 2>/dev/null

echo; echo "== can the login node reach Hugging Face / PyPI? =="
curl -s -o /dev/null -w "huggingface.co %{http_code}\n" -m 10 https://huggingface.co || echo "huggingface.co unreachable"
curl -s -o /dev/null -w "pypi.org %{http_code}\n" -m 10 https://pypi.org/simple/ || echo "pypi unreachable"

echo; echo "== apptainer / modules =="
command -v apptainer && apptainer --version
module avail cuda 2>&1 | tail -5

if [[ "$1" == "--gpu" ]]; then
  echo; echo "== 5-minute GPU job: which card do we get, and does a compute node have internet? =="
  srun -p gpu --qos=gpu-debug --constraint="l40s|a40|a6000" --gres=gpu:1 -c 2 --mem=8G -t 00:05:00 bash -c '
    hostname; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv
    curl -s -o /dev/null -w "compute->huggingface.co %{http_code}\n" -m 10 https://huggingface.co || echo "compute node: no internet"'
fi
