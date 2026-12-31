#!/bin/bash
# Refit the surveyor's voice on the sixth run's checkpoints with true sentences
# from different parts of the map (lm/elicit.py; no retraining).
#   sbatch farmshare/elicit.sbatch
#SBATCH --job-name=map-elicit
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/elicit.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
.venv/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
.venv/bin/python -m lm.elicit --runs 'heldout_regional_wd*' --controls
