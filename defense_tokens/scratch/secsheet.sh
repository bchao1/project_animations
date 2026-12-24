#!/usr/bin/env bash
# scratch/secsheet.sh <scene> <res> <n>: contact sheet of every section of a scene (n frames each, last frame included)
cd "$(dirname "$0")/.."; export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH
D=media/$1/videos/animation_defense_tokens_v1/$2/sections
/home/bchao/miniforge3/envs/anim/bin/python /tmp/claude-0/s/388388558944/scratchpad/dt/sheet.py scratch/sheet_$1_$2.png $3 $(ls $D/*.mp4)
