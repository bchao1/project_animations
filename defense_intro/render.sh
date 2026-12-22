#!/usr/bin/env bash
# Usage: ./render.sh [l|h] [script] [Scene ...]
#   l = quarter-size 15 fps preview (default), h = full size 60 fps final.
#   T* scenes are 1920 x 1080 (title loop), P* scenes are 960 x 1080 (structure panels).
#   h also copies faststart mp4s to media/final/ and, if DECK is set (default ~/slides/assets/clips/defense_intro),
#   into the deck.
# Env: the conda env `anim` (manim 0.19.1). No GPU needed. Caching is off: the frames come from an updater,
# so manim's play-call hash does not see code changes.
# h writes PNG frames to local scratch (PNGDIR, default /tmp/defense_intro_png) and encodes them with x264 (CRF, default 8; v1 used 14):
# manim's own crf 23 makes the keyframe at the loop point visibly sharper than the frames before it.
# x264 params (X264P, 2026-12-22): one keyframe per clip (keyint 1200) and the same quality for I, P and B frames
# (ipratio = pbratio = 1). With crf 14 and the x264 defaults the dense token grids pulsed at every 250th frame and at the
# loop seam (P03: max pixel step 66 at the seam; crf 8 with these params: 13).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="${ANIM_ENV:-$HOME/miniforge3/envs/anim}/bin:$PATH"
Q="${1:-l}"; shift || true
SCRIPT="${1:-$(ls animation_defense_intro_v*.py | sort -V | tail -1)}"; shift || true
mapfile -t ALL < <(grep -oP '^class \K[TP]\d\w+(?=\()' "$SCRIPT")
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=("${ALL[@]}")
NAME="$(basename "$SCRIPT" .py)"
[ -f data/corgi_layout.json ] || python prep_assets.py
mkdir -p scratch/logs media/final media/texts media/images "media/videos/${NAME}/1080p60" "media/videos/${NAME}/540p15"   # pre-create: parallel mkdir races
for S in "${SCENES[@]}"; do
  if [[ $S == T* ]]; then W=1920; else W=960; fi
  if [ "$Q" = h ]; then R="$W,1080"; FPS=60; else R="$((W / 2)),540"; FPS=15; fi
  (
    LOG="scratch/logs/${NAME}_${Q}_${S}.log"
    if [ "$Q" = h ]; then
      PNG="${PNGDIR:-/tmp/defense_intro_png}/${S}"; rm -rf "$PNG"; mkdir -p "$PNG"
      manim --disable_caching --media_dir "$PNG" --format png -r "$R" --fps "$FPS" "$SCRIPT" "$S" > "$LOG" 2>&1 \
        || { echo "FAILED $S (see $LOG)"; exit 1; }
      OUT="media/final/${S}.mp4"
      ffmpeg -y -loglevel error -framerate "$FPS" -pattern_type glob -i "$PNG/images/${NAME}/${S}*.png" \
        -c:v libx264 -crf "${CRF:-8}" -preset slow -x264-params "${X264P:-keyint=1200:min-keyint=1200:ipratio=1.0:pbratio=1.0}" \
        -pix_fmt yuv420p -movflags +faststart "$OUT"
      ffmpeg -y -loglevel error -i "$OUT" -frames:v 1 -q:v 2 "media/final/${S}.jpg"     # poster = frame 0
      rm -rf "$PNG"
      DECK="${DECK:-$HOME/slides/assets/clips/defense_intro}"
      [ -n "$DECK" ] && mkdir -p "$DECK" && cp "$OUT" "media/final/${S}.jpg" "$DECK/"
      echo "wrote $OUT"
    else
      manim --disable_caching --media_dir media -r "$R" --fps "$FPS" "$SCRIPT" "$S" > "$LOG" 2>&1 \
        || { echo "FAILED $S (see $LOG)"; exit 1; }
    fi
  ) &
done
wait
