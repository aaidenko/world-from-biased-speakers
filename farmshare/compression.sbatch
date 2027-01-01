#!/bin/bash
# Compression sweep (COMPRESSION_SWEEP.md): the 90 runs in compression_jobs.txt,
# spread over 4 array tasks, one per GPU (the gpu QOS allows 4 running jobs per
# user, and only one waiting job per user gains queue priority at a time, so
# fewer, bigger tasks finish sooner than many small ones). Each task takes
# every 4th line and runs three at a time on its GPU: these models are small,
# so one run leaves most of an L40S idle. Task 0 also runs the surveyor
# refitting on the sixth run's checkpoints (lm/elicit.py) alongside.
#   python3 -m lm.compression_jobs > farmshare/compression_jobs.txt
#   sbatch farmshare/compression.sbatch
#SBATCH --job-name=map-compress
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/compress_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
TASKS=4
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  .venv/bin/python -m lm.elicit --runs 'heldout_regional_wd*' --controls > logs/elicit.out 2>&1 &
fi
awk -v n="$TASKS" -v i="$SLURM_ARRAY_TASK_ID" '(NR - 1) % n == i' farmshare/compression_jobs.txt \
  | xargs -P 3 -L 1 .venv/bin/python -m lm.heldout
wait
