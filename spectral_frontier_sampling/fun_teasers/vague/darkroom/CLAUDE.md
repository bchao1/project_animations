# A photo in a developing tray

Read [storyboard.md](storyboard.md) for the beats. The Blender scene is `scene.py`. Its timing is in `timeline.py`.

`make_textures.py` maps `x0(12, step)` and `final(12)` into print textures.
From this folder, run `/home/bchao/miniforge3/envs/anim/bin/python make_textures.py` to rebuild the textures.

Use the GPU job and encode commands in [the render guide](../README.md) with `darkroom` as the clip name.
Master path is `media/final/ST_darkroom_v1_1080p60.mp4`. Review `scratch/final_sheet.jpg` after encoding.
