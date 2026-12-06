#!/bin/bash
# Frames + sound -> final mp4 (env anim). Fade to black over the last 0.7 s, soft vignette.
# Usage: bash encode_v2.sh [FRAMES_DIR] [OUT_MP4]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
FR=${1:-$HERE/media/frames_v2}
OUT=${2:-$HERE/../media/final/ST_matryoshka_v2_3d_1080p60.mp4}
mkdir -p "$(dirname "$OUT")"
python "$HERE/audio_v2.py" "$HERE/media/audio_v2.wav"
N=$(ls "$FR"/f_*.png | wc -l)
[ "$N" -eq 1080 ] || { echo "only $N / 1080 frames"; exit 1; }
ffmpeg -v error -y -framerate 60 -i "$FR/f_%04d.png" -i "$HERE/media/audio_v2.wav" \
  -vf "vignette=angle=PI/5:mode=forward,fade=t=out:st=17.3:d=0.7,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -maxrate 14M -bufsize 28M -profile:v high \
  -c:a aac -b:a 192k -shortest -movflags +faststart "$OUT"
ffprobe -v error -show_entries format=duration,size,bit_rate -of default=nw=1 "$OUT"
