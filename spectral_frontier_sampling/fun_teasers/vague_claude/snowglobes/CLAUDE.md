# snowglobes teaser (3D, Blender)

This folder holds a 20.5 s teaser for the Spectral Tracing launch on X. It has no text on screen. A tiny snow globe
sits on a windowsill at night. Fourteen times, a bigger glass dome comes down over it like a bell jar. Each new globe
shows a sharper picture and a snowman with more detail. At the end, the nested globes hop out into a row on the sill,
from small to big. The exact times are in [storyboard.md](storyboard.md). The shared rules are in
[../BRIEF.md](../BRIEF.md), and the idea is section B of [../STORYBOARDS_2.md](../STORYBOARDS_2.md).

## Real data

- The prompt is the mountain lake (cinematic 50) from `../../common.py`.
- The globe scale is the latent side of the real schedule `OURS[50]` divided by 64. The 15 sizes are 64 66 68 72 82
  92 102 112 114 122 144 164 172 194 256. So the steps on screen have the real rhythm: small steps first, larger
  ones at the end.
- The backdrop card in globe k shows the real x0-hat (`x0(50, step)`) at the step where that size starts. The
  smallest globe runs steps 0 to 28 in the intro. The biggest globe runs steps 46 to 49 and then shows `final(50)`.

## How the scene works

- `scene.py` builds 15 globes once, at unit scale. Each globe is a base, a glass dome and a "world" (snow mound,
  backdrop card, snowman, 34 flakes). Each frame only moves, scales and hides objects, and swaps the card image.
- In the growth part, only the outer dome, the dome just inside it and the dome that comes down are visible. The
  world inside belongs to the outer globe. It grows from the old size to the new size after each landing.
- The glass is a thin-glass shader (transparent plus a fresnel gloss). It has no refraction and casts no shadow.
- The window, the glows, the bokeh discs and the lights are children of a rig. The rig follows the camera target and
  scales with the camera distance, so the background looks the same at every size. The sill grain and the room
  dust stay fixed in the world, so the growth reads against them.
- In the ladder part, the camera frames the row from just ahead of the hopping stack to the big globe
  (`fit_view` in `scene.py`). So the row comes into view as the globes land.
- `audio.py` makes the sound in numpy: an original lullaby in G major at 120 bpm, glass clinks, sleigh bells and
  a music box. Every sound sits on the beat grid.

## Commands

Set the environments first:

```bash
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH        # numpy, scipy, PIL, ffmpeg
BPY="env LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python"
```

1. Make the textures (about 6 s): `python make_textures.py`. This writes `data/tex/`.
2. Render preview stills on the launcher CPU: `BTHREADS=32 $BPY scene.py --mode preview --times 0,9.3,20 --out scratch/p`.
3. Run the low-res motion check (every 2nd frame, 480 x 270, about 12 min): `bash scratch/motion.sh`.
4. Submit the final render as a preemptible GPU job:
   `PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-snowglobes 2 bash $PWD/render_job.sh`.
   The job skips frames that exist. If it dies, submit it again as `vc-snowglobes-2`.
   A frame takes about 14 s on one B200 (the image has no OptiX, so Cycles uses CUDA). To halve the wall time, a
   helper job renders from the last frame back and meets the first job in the middle:
   `PREEMPT=1 .../submit.sh vc-snowglobes-r 2 env REVERSE=1 bash $PWD/render_job.sh`.
5. Encode the frames and the sound: `bash encode.sh`. This also writes `scratch/final_sheet.jpg`.

## Output

- Final clip: `media/final/ST_snowglobes_c1_1080p60.mp4` (1920 x 1080, 60 fps, AAC, 20.5 s).
- Frames: `media/frames_c1/`. Sound: `media/audio.wav`.
- A fix round makes a new cut (`_c2`). Do not overwrite c1.
