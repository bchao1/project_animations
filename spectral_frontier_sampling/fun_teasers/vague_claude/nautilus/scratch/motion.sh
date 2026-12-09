#!/bin/bash
# low-res motion check: every 2nd frame, 480x270, 12 samples, 4 CPU processes
cd "$(dirname "$0")"
OUT=${1:-motion}
mkdir -p $OUT
for g in 0 1 2 3; do
  BTHREADS=36 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python ../scene.py \
    --mode preview --res 480x270 --samples 12 --frames $((g*2)):1230 --stride 8 --out $OUT > $OUT/log$g.txt 2>&1 &
done
wait
echo done $(ls $OUT/f_*.png | wc -l)
