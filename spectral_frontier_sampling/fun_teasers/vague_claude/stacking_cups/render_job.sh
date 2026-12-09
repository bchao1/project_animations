#!/bin/bash
# GPU render of the stacking-cups teaser: one Cycles OptiX process per visible GPU, frames split by stride.
# Resumable: frames that exist are skipped, so a dead job can be resubmitted (vc-stacking-cups-2).
# Usage: bash render_job.sh [OUT_DIR] [MODE]
# Submit: PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-stacking-cups 2 bash <this dir>/render_job.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/media/frames_c1}
MODE=${2:-final}
PY=/home/bchao/bulk/envs/bpy45/bin/python
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
NG=$(nvidia-smi -L | wc -l)
echo "gpus: $NG  out: $OUT  mode: $MODE  $(date)"
NF=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import timeline; print(timeline.NFRAMES)")
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g $PY "$HERE/scene.py" --mode "$MODE" --device GPU --out "$OUT" \
    --frames "$g:$NF" --stride "$NG" >> "$OUT/log_gpu$g.txt" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date): $(ls "$OUT"/f_*.png | wc -l) / $NF frames"
