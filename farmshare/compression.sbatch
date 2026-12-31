#!/bin/bash
# Compression sweep (COMPRESSION_SWEEP.md): the 90 runs in compression_jobs.txt,
# spread over 24 array tasks (the gpu QOS allows 32 submitted jobs, 4 running).
# Each task takes every 24th line and runs two at a time on its GPU: these
# models are small, so one run leaves most of an L40S idle.
#   python3 -m lm.compression_jobs > farmshare/compression_jobs.txt
#   sbatch farmshare/compression.sbatch
#SBATCH --job-name=map-compress
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-23%4
#SBATCH --output=logs/compress_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
TASKS=24
awk -v n="$TASKS" -v i="$SLURM_ARRAY_TASK_ID" '(NR - 1) % n == i' farmshare/compression_jobs.txt \
  | xargs -P 2 -L 1 .venv/bin/python -m lm.heldout
