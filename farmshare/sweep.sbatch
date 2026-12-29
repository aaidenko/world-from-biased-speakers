#!/bin/bash
# Reliability sweep: does map-learning depend on luck, the world, or settings?
# 4 settings x 2 worlds x 3 training seeds = 24 runs of 30k steps.
#   sbatch farmshare/sweep.sbatch
# Results land in results/heldout_per_speaker_sweep_*.json; summarise with
#   .venv/bin/python -m lm.sweep_summary
#SBATCH --job-name=map-sweep
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-23%4
#SBATCH --output=logs/sweep_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# Stop at once rather than silently training on the CPU.
.venv/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
# setting: weight decay, dropout
SETTINGS=("0.1 0.1" "0.3 0.1" "1.0 0.1" "0.1 0.3")
i=$SLURM_ARRAY_TASK_ID
read WD DO <<< "${SETTINGS[$((i / 6))]}"
WORLD=$(((i % 6) / 3))
TRAIN=$((i % 3))
.venv/bin/python -m lm.heldout --condition per_speaker --steps 30000 --controls 0 \
  --world-seeds "$WORLD" --train-seeds "$TRAIN" --weight-decay "$WD" --dropout "$DO" \
  --tag "_sweep_wd${WD}_do${DO}_w${WORLD}_t${TRAIN}"
