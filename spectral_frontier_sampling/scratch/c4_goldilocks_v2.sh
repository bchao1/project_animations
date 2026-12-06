#!/bin/bash
# PyTorchJob entry for c4_goldilocks_v2.py (1 GPU). Submit from the launcher:
#   /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh c4v2-torii 1 bash /home/bchao/project_animations/spectral_frontier_sampling/scratch/c4_goldilocks_v2.sh
set -eo pipefail
source /home/bchao/wavelet-diffusion/configs/rhoda/env.sh
cd /home/bchao/wavelet-diffusion
nvidia-smi --query-gpu=name,memory.used --format=csv
$PY -W ignore /home/bchao/project_animations/spectral_frontier_sampling/scratch/c4_goldilocks_v2.py
