#!/bin/bash
# Frames + sound -> final mp4 (env anim). Light vignette (the scene is bright), cosine-like fade to black over the last 1.0 s.
# Usage: bash encode.sh [FRAMES_DIR] [OUT_MP4]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
FR=${1:-$HERE/media/frames_c1}
OUT=${2:-$HERE/media/final/ST_stacking_cups_c1_1080p60.mp4}
mkdir -p "$(dirname "$OUT")"
python "$HERE/audio.py" "$HERE/media/audio.wav"
N=$(ls "$FR"/f_*.png | wc -l)
[ "$N" -eq 1230 ] || { echo "only $N / 1230 frames"; exit 1; }
ffmpeg -v error -y -framerate 60 -i "$FR/f_%04d.png" -i "$HERE/media/audio.wav" \
  -vf "vignette=angle=PI/9:mode=forward,fade=t=out:st=19.5:d=1.0,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -maxrate 14M -bufsize 28M -profile:v high \
  -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
ffprobe -v error -show_entries format=duration,size,bit_rate -of default=nw=1 "$OUT"
