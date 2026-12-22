#!/bin/bash
# 12-frame contact sheet of a video:  scratch/qa.sh <video> <out.jpg>
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$1")
ffmpeg -v error -y -i "$1" -vf "fps=12/$d,scale=512:-2,tile=4x3:padding=4:color=white" -frames:v 1 "$2"
