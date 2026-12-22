#!/bin/bash
# Render styles in parallel.  ./render_styles.sh [l|h] [NN ...]
#   l = 768x512 30 fps preview, h = 1536x1024 60 fps final (exactly 480 frames, libx264 crf 14, yuv420p, faststart)
# Finals: media/final/TokenEfficient_NN_<style>_<res>.mp4, logs: media/logs/
cd "$(dirname "$0")"
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
mode=${1:-l}; shift
mkdir -p media/logs media/final
sel=("$@")
for f in styles/te_s*.py; do
  nn=$(basename "$f" | cut -d_ -f2 | tr -d s)
  if [ ${#sel[@]} -gt 0 ] && [[ ! " ${sel[*]} " =~ " $nn " ]]; then continue; fi
  b=$(basename "$f" .py)
  ( python render.py "$f" "$mode" > "media/logs/${b}_$mode.log" 2>&1 && echo "ok   $b" || echo "FAIL $b (media/logs/${b}_$mode.log)" ) &
done
wait
