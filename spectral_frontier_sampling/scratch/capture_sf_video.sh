#!/bin/bash
# Job wrapper for capture_sf_video.py (1 B200). Usage: bash capture_sf_video.sh [prompt_idx]
# Each attempt logs (shell trace + python output) to scratch/logs/capture_sf_video_<idx>_<time>.log.
D=/home/bchao/project_animations/spectral_frontier_sampling/scratch/logs
mkdir -p $D
L=$D/capture_sf_video_${1:-164}_$(date +%H%M%S).log
exec > >(tee -a $L) 2>&1
set -x
source /home/bchao/wavelet-diffusion/configs/rhoda/env.sh
unset PYTHONPATH   # the repo's utils/ would hide Self-Forcing's utils namespace package
nvidia-smi -L; free -g | head -2; df -h /dev/shm | tail -1
$PY -u /home/bchao/project_animations/spectral_frontier_sampling/scratch/capture_sf_video.py "${1:-164}"
rc=$?
echo "EXIT $rc"
exit $rc
