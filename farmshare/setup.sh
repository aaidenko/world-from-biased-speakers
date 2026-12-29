#!/bin/bash
# One-time setup on a FarmShare login node:
#   git clone https://github.com/aaidenko/world-from-biased-speakers.git
#   cd world-from-biased-speakers && bash farmshare/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch numpy scipy matplotlib
mkdir -p logs
echo "Setup done. Next: bash farmshare/check_gpu.sh"
