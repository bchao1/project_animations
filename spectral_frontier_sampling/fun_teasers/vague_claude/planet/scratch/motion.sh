#!/bin/bash
# low-res motion check on the launcher CPU: every 2nd frame, 480x270, 12 samples, 4 processes
cd "$(dirname "$0")/.."
OUT=scratch/motion
mkdir -p $OUT
export BTHREADS=16 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib
for g in 0 1 2 3; do
  /home/bchao/bulk/envs/bpy45/bin/python scene.py --mode preview --res 480x270 --samples 12 --out $OUT \
    --frames $((2*g)):1230 --stride 8 > $OUT/log$g.txt 2>&1 &
done
wait
echo done $(ls $OUT/f_*.png | wc -l)
