#!/usr/bin/env bash
# Make the master and a contact sheet after all final frames are present.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
export OPENBLAS_NUM_THREADS=1

slug=${1:?Usage: bash encode.sh CLIP}
clip="$here/$slug"
frames="$clip/media/frames_v1"
out="$clip/media/final/ST_${slug}_v1_1080p60.mp4"
wav="$clip/media/audio_v1.wav"
sheet="$clip/scratch/final_sheet.jpg"

read -r fps fade duration < <(cd "$clip" && python - "$frames" <<'PY'
from pathlib import Path
import sys
from timeline import DUR, FPS, NFRAMES, T_FADE0

directory = Path(sys.argv[1])
missing = [i for i in range(NFRAMES) if not (directory / f'f_{i:04}.png').is_file()]
if missing:
    sys.exit(f'{len(missing)} frames missing. First missing frame: {missing[0]}')
print(FPS, T_FADE0, DUR)
PY
)

mkdir -p "$(dirname "$out")" "$(dirname "$sheet")"
if [[ ! -f "$out" ]]; then
    python "$here/audio.py" "$slug" "$wav"
    tmp=$(mktemp "${out%.mp4}.XXXXXX.mp4")
    trap 'rm -f -- "$tmp"' EXIT
    ffmpeg -v error -y -framerate "$fps" -i "$frames/f_%04d.png" -i "$wav" \
        -filter_threads 4 -vf "vignette=angle=PI/5:mode=forward,fade=t=out:st=$fade:d=1,format=yuv420p" \
        -c:v libx264 -threads:v 8 -preset slow -crf 16 -maxrate 14M -bufsize 28M -profile:v high \
        -c:a aac -b:a 192k -movflags +faststart -t "$duration" "$tmp"
    chmod 644 "$tmp"
    ln -- "$tmp" "$out"
fi
ffmpeg -v error -y -i "$out" -vf 'fps=2,scale=320:180,tile=6x7' -frames:v 1 "$sheet"
ffprobe -v error -show_entries format=filename,duration,size -of default=nw=1 "$out"
