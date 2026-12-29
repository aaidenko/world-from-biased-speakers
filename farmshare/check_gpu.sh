#!/bin/bash
# Grabs a GPU for a few minutes and checks that PyTorch can actually use it.
# (Very old GPUs such as the Tesla K40 are not supported by current PyTorch.)
cd "$(dirname "$0")/.."
srun -p gpu --qos=gpu -G 1 --time=00:10:00 bash -c '
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -c "
import torch, time
print(\"torch\", torch.__version__, \"cuda available:\", torch.cuda.is_available())
x = torch.randn(4096, 4096, device=\"cuda\"); torch.cuda.synchronize(); t = time.time()
for _ in range(20): x @ x
torch.cuda.synchronize(); print(\"GPU works:\", torch.cuda.get_device_name(0), f\"{20*2*4096**3/(time.time()-t)/1e12:.1f} TFLOP/s\")
"'
