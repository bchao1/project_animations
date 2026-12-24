#!/usr/bin/env bash
# Usage: ./render.sh [script] [build script]
# Renders T0_Title, T9_End and CaptionPNGs at 1080p60 (in parallel), then cuts the X clips into
# media/final/SpectralTracing_1min_vN_1080p60.mp4 with the build script.
set -euo pipefail
cd "$(dirname "$0")"
SCRIPT="${1:-animation_st_1min_v3.py}"
BUILD="${2:-build_1min_v3.py}"
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
NAME="$(basename "$SCRIPT" .py)"
mkdir -p scratch/logs
for S in T0_Title T9_End CaptionPNGs; do
  manim -qh --media_dir media "$SCRIPT" "$S" > "scratch/logs/${NAME}_${S}.log" 2>&1 &
done
wait
python "$BUILD"
