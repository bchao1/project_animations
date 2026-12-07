#!/bin/bash
# GPU render of the v4 3D doll teaser (realistic look): one Cycles process per visible GPU, frames split by stride (resumable:
# existing frames are skipped). Usage: bash render_job.sh [OUT_DIR] [MODE]
# Submit as a batch job:
#   <job submit script> dolls-v4 4 bash <this dir>/render_job.sh   (4-GPU batch job)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/media/frames_v4}
MODE=${2:-final}
PY=/home/bchao/bulk/envs/bpy45/bin/python
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
NG=$(nvidia-smi -L | wc -l)
echo "gpus: $NG  out: $OUT  mode: $MODE  $(date)"
NF=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import timeline_v3 as timeline; print(timeline.NFRAMES)")
pids=()
for g in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$g $PY "$HERE/scene_v4.py" --mode "$MODE" --device GPU --out "$OUT" \
    --frames "$g:$NF" --stride "$NG" > "$OUT/log_gpu$g.txt" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "done $(date): $(ls "$OUT"/f_*.png | wc -l) / $NF frames"
