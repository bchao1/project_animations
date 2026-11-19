#!/usr/bin/env bash
# Usage: ./render_clips.sh [l|h] [script] [Scene ...]   l = 480p15 check, h = 1080p60 final (copied to clips/ with faststart)
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
Q="${1:-l}"; shift || true
SCRIPT="${1:-$(ls x_clips_v*.py | sort -V | tail -1)}"; shift || true
mapfile -t ALL < <(grep -oP '^class \KM\w+(?=\()' "$SCRIPT")
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=("${ALL[@]}")
NAME="$(basename "$SCRIPT" .py)"
case "$Q" in h) FLAG=(-qh); RES=1080p60 ;; *) FLAG=(-ql); RES=480p15 ;; esac
mkdir -p logs clips
for S in "${SCENES[@]}"; do
  ( manim "${FLAG[@]}" --media_dir media "$SCRIPT" "$S" > "logs/${NAME}_${RES}_${S}.log" 2>&1 \
    && { [ "$Q" = h ] && ffmpeg -y -loglevel error -i "media/videos/${NAME}/${RES}/${S}.mp4" -c copy -movflags +faststart "clips/${S}.mp4" || true; } \
    || echo "FAILED $S (logs/${NAME}_${RES}_${S}.log)" ) &
done
wait
for S in "${SCENES[@]}"; do f="media/videos/${NAME}/${RES}/${S}.mp4"; [ -f "$f" ] && echo "$f $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")s"; done
