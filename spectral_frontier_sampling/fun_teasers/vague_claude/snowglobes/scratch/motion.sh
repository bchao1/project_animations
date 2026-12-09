#!/bin/bash
# low-res motion check on the launcher CPU: every 2nd frame, 480x270, 12 samples, 4 processes
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$HERE/scratch/motion
mkdir -p $OUT
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib
for g in 0 1 2 3; do
  BTHREADS=36 /home/bchao/bulk/envs/bpy45/bin/python $HERE/scene.py --mode preview --res 480x270 --samples 12 \
    --frames $((2*g)):1230 --stride 8 --out $OUT > $OUT/log$g.txt 2>&1 &
done
wait
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
ffmpeg -v error -y -framerate 30 -pattern_type glob -i "$OUT/f_*.png" -c:v libx264 -crf 20 -pix_fmt yuv420p $HERE/scratch/motion_preview.mp4
ffmpeg -v error -y -i $HERE/scratch/motion_preview.mp4 -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 $HERE/scratch/motion_sheet.jpg
echo done
