#!/usr/bin/env bash
# Run inside the Rhoda batch job. Each worker renders one interleaved frame range.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=/home/bchao/bulk/envs/bpy45/bin/python
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=1 BTHREADS=${BTHREADS:-4}

devices=${CUDA_VISIBLE_DEVICES:-}
if [[ -z "$devices" ]]; then
    devices=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd ,)
fi
IFS=, read -r -a gpus <<< "$devices"
ngpu=${#gpus[@]}
if [[ "$ngpu" -eq 0 || $# -eq 0 ]]; then
    echo 'Usage: render_job.sh <clip> [clip ...] (inside a GPU batch job)' >&2
    exit 2
fi

failed=0
for slug in "$@"; do
    scene_dir="$here/$slug"
    nframes=$(cd "$scene_dir" && "$py" -c 'from timeline import NFRAMES; print(NFRAMES)')
    out="$scene_dir/media/frames_v1"
    mkdir -p "$out"
    pids=()
    for i in "${!gpus[@]}"; do
        CUDA_VISIBLE_DEVICES=${gpus[$i]} "$py" -u "$scene_dir/scene.py" \
            --mode final --device GPU --out "$out" --frames "$i:$nframes" --stride "$ngpu" \
            > "$out/gpu_${i}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if ! "$py" - "$out" "$nframes" <<'PY'
from pathlib import Path
import sys

out = Path(sys.argv[1])
expected = int(sys.argv[2])
complete = sum((out / f'f_{i:04}.png').is_file() for i in range(expected))
print(f'{out.parent.parent.name}: {complete}/{expected} frames', flush=True)
sys.exit(complete != expected)
PY
    then
        failed=1
    fi
done
exit "$failed"
