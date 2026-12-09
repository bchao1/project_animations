#!/bin/bash
# Frames + sound -> final mp4 (env anim). Soft vignette; cosine fade to black over the last 1.0 s (fade_frames.py).
# Usage: bash encode.sh [FRAMES_DIR] [OUT_MP4]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
FR=${1:-$HERE/media/frames}
OUT=${2:-$HERE/media/final/ST_lanterns_c1_1080p60.mp4}
mkdir -p "$(dirname "$OUT")" "$HERE/scratch"
python "$HERE/audio.py" "$HERE/media/audio.wav"
N=$(ls "$FR"/f_*.png | wc -l)
[ "$N" -eq 1230 ] || { echo "only $N / 1230 frames"; exit 1; }
python "$HERE/fade_frames.py" "$FR" "$HERE/media/frames_faded"
ffmpeg -v error -y -framerate 60 -i "$HERE/media/frames_faded/f_%04d.png" -i "$HERE/media/audio.wav" \
  -vf "vignette=angle=PI/5:mode=forward,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -maxrate 14M -bufsize 28M -profile:v high \
  -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
ffprobe -v error -show_entries format=duration,size,bit_rate -of default=nw=1 "$OUT"
ffmpeg -v error -y -i "$OUT" -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 "$HERE/scratch/final_sheet.jpg"
