#!/usr/bin/env bash
# Render every roadmap strip clip of roadmap_strip_v2.py in parallel (2840 x 320, 60 fps). Logs: scratch/logs/v2_R_*.log
cd "$(dirname "$0")/.."
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH CAPTIONS=0
for M in ${@:-Uniform Steps Cheap Merge Freq Sfs Fov Lot All MergeToFreq FreqToFov}; do
  ( s=$(date +%s); manim -qh -r 2840,320 --media_dir media/R_${M}_v2 roadmap_strip_v2.py R_$M > scratch/logs/v2_R_$M.log 2>&1 \
    && echo "R_$M $(( $(date +%s) - s )) s" || echo "FAILED R_$M" ) &
done
wait
