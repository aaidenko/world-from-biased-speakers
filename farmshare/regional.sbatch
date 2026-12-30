#!/bin/bash
# Regional-bias world: the consensus is right in the west, too long in the east.
# 2 weight-decay settings x 2 worlds x 3 training seeds = 12 runs of 30k steps;
# runs with training seed 0 also train the shuffled-distance control.
#   sbatch farmshare/regional.sbatch
#SBATCH --job-name=map-regional
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-11%4
#SBATCH --output=logs/regional_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
WDS=(0.3 1.0)
i=$SLURM_ARRAY_TASK_ID
WD=${WDS[$((i / 6))]}
WORLD=$(((i % 6) / 3))
TRAIN=$((i % 3))
CONTROLS=$([ "$TRAIN" -eq 0 ] && echo 1 || echo 0)
.venv/bin/python -m lm.heldout --condition regional --steps 30000 --controls "$CONTROLS" \
  --world-seeds "$WORLD" --train-seeds "$TRAIN" --weight-decay "$WD" --dropout 0.1 \
  --tag "_wd${WD}_w${WORLD}_t${TRAIN}"
