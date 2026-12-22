#!/usr/bin/env bash
# Usage: ./render.sh [l|h|s] [script] [Scene ...]   (kit render.sh, set up for the Rhoda pod: conda env anim)
#   l = 480p15 test (default), h = 1080p60, s = 1080p60 with --save_sections (one mp4 per click, for the deck).
#   Scenes render in parallel, logs in scratch/logs/. Sections land in media/videos/<script>/<res>/sections/.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
export CAPTIONS=0
Q="${1:-l}"; shift || true
SCRIPT="${1:-animation_defense_tokens_v1.py}"; shift || true
mapfile -t ALL < <(grep -oP '^class \K[SR]\w+(?=\()' "$SCRIPT")
SCENES=("$@"); [ ${#SCENES[@]} -eq 0 ] && SCENES=("${ALL[@]}")
NAME="$(basename "$SCRIPT" .py)"
EXTRA=()
[ -n "${RES_WH:-}" ] && EXTRA=(-r "$RES_WH")
case "$Q" in
  h) FLAG=(-qh) ;;
  s) FLAG=(-qh --save_sections) ;;
  *) FLAG=(-ql --save_sections) ;;
esac
mkdir -p scratch/logs
for S in "${SCENES[@]}"; do
  manim "${FLAG[@]}" "${EXTRA[@]}" --media_dir "media/$S" "$SCRIPT" "$S" > "scratch/logs/${NAME}_${Q}_${S}.log" 2>&1 || echo "FAILED $S (see scratch/logs/${NAME}_${Q}_${S}.log)" &
done
wait
echo done
