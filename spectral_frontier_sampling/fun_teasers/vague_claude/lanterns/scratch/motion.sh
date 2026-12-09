#!/bin/bash
# low-res motion check on the launcher CPU: every 2nd frame, 480x270, 12 samples, 4 processes
cd /home/bchao/project_animations/spectral_frontier_sampling/fun_teasers/vague_claude/lanterns
OUT=${1:-scratch/motion}
mkdir -p $OUT
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib BTHREADS=36
for g in 0 1 2 3; do
  /home/bchao/bulk/envs/bpy45/bin/python scene.py --mode preview --frames $((2*g)):1230 --stride 8 --res 480x270 --samples 12 --out $OUT > $OUT/log$g.txt 2>&1 &
done
wait
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
python audio.py $OUT/audio.wav 2>/dev/null
ls $OUT/f_*.png | wc -l
ffmpeg -v error -y -framerate 30 -pattern_type glob -i "$OUT/f_*.png" $( [ -f $OUT/audio.wav ] && echo "-i $OUT/audio.wav -shortest" ) -c:v libx264 -crf 22 -pix_fmt yuv420p scratch/motion_preview.mp4
ffmpeg -v error -y -i scratch/motion_preview.mp4 -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 scratch/motion_sheet.jpg
