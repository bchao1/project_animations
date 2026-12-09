#!/bin/bash
# low-res motion check: every 2nd frame, 480x270, 12 samples, 4 CPU processes
HERE=/home/bchao/project_animations/spectral_frontier_sampling/fun_teasers/vague_claude/stacking_cups
OUT=${1:-$HERE/scratch/motion}
export LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib BTHREADS=10
mkdir -p $OUT
for g in 0 1 2 3; do
  /home/bchao/bulk/envs/bpy45/bin/python $HERE/scene.py --mode preview --frames $((2*g)):1230 --stride 8 --res 480x270 --samples 12 --out $OUT > $OUT/log$g.txt 2>&1 &
done
wait
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
ffmpeg -v error -y -framerate 30 -pattern_type glob -i "$OUT/f_*.png" -c:v libx264 -pix_fmt yuv420p $HERE/scratch/motion.mp4
python $HERE/audio.py $HERE/media/audio.wav 2>/dev/null && ffmpeg -v error -y -i $HERE/scratch/motion.mp4 -i $HERE/media/audio.wav -c:v copy -c:a aac -shortest $HERE/scratch/motion_snd.mp4
ffmpeg -v error -y -i $HERE/scratch/motion.mp4 -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 $HERE/scratch/motion_sheet.jpg
echo done
