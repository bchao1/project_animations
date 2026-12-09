#!/bin/bash
# Job wrapper for decode_sf_m8.py (1 B200). Usage: bash decode_sf_m8.sh
D=/home/bchao/project_animations/spectral_frontier_sampling/scratch/logs
mkdir -p $D
exec > >(tee -a $D/decode_sf_m8_$(date +%H%M%S).log) 2>&1
set -x
source /home/bchao/wavelet-diffusion/configs/rhoda/env.sh
unset PYTHONPATH   # the repo's utils/ would hide Self-Forcing's utils namespace package
nvidia-smi -L
$PY -u /home/bchao/project_animations/spectral_frontier_sampling/scratch/decode_sf_m8.py
rc=$?
echo "EXIT $rc"
exit $rc
