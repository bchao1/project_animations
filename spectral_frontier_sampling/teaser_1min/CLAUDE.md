# Spectral Tracing: 1-minute teaser

This folder holds the 1-min cut of the Spectral Tracing teaser. `storyboard.md` is the ground truth. It names the current script at its top.

- The teaser reuses the picked X launch clips in `../social/clips/`. Manim renders only the title card, the end card and the caption images. ffmpeg cuts, speeds up and places the clips, then adds the captions.
- Environment: conda env `anim`. `render.sh` sets the PATH.
- To render, run `./render.sh [animation script] [build script]`. The output is `media/final/SpectralTracing_1min_vN_1080p60.mp4`.
- To check a render, build 1-second contact sheets with ffmpeg (`fps=1,scale=480:-1,tile=4x4`) into `scratch/qa_vN/`. Look at every sheet.
- If a clip changes upstream, measure its content box again with `python scratch/extent.py <clip>`. Then update `box` in the build script.
- Versions: each fix round copies the three files (`animation_st_1min_vN.py`, `build_1min_vN.py`, `captions_vN.json`) to vN+1. Never overwrite a rendered version. Update `storyboard.md` after each round.
