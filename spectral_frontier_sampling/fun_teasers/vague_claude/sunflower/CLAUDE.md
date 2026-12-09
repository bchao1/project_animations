# sunflower teaser (3D, Blender)

This folder holds a 20.5 s teaser for the Spectral Tracing launch on X. It has no text on screen. A sunflower head
grows ring by ring on the golden-angle spiral, a cute bee visits, the petals open, and the 12 growth stages light up
from the center out. The clip shows three ideas of the method: many small growth steps, coarse detail first and fine
detail last, and growth only when it is needed. The storyboard with exact times is [storyboard.md](storyboard.md). The
shared rules are in [../BRIEF.md](../BRIEF.md).

## Real data

The head radius follows the real schedule `OURS[14]` (climber on a ridge) from `../../common.py`. The radius is the
latent side divided by 64. The sides are 64 74 78 84 92 102 110 132 156 180 214 256. The seed count at each stage is
proportional to the side squared (120 to 1920 seeds). The step sizes on screen therefore have the real rhythm: small
steps first, larger ones at the end. The clip uses no images from the model.

## How the scene works

- The seeds are one point mesh. A geometry-nodes modifier puts a seed on each point. Each point stores its birth
  time, so a seed pops in at that time. The modifier input `Time` is set each frame.
- The seed material reads the point attributes `col`, `tb` and `band`. It adds a warm glow when a seed pops in, and
  a glow per stage for the ladder.
- The background (sky glows, field flowers, bokeh discs, lights) is a child of a rig. The rig follows the camera target
  and scales with the framing. Pollen motes stay fixed in the world, so the growth reads.
- The f-stop is divided by the framing scale, so the background blur stays the same as the camera pulls back.

## Commands

Set the environments first:

```bash
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH        # numpy, scipy, ffmpeg
BPY="env LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python"
```

1. Render preview stills on the launcher CPU: `BTHREADS=16 $BPY scene.py --mode preview --times 0,8.5,15.5 --out scratch/p`.
2. Run the low-res motion check (every 2nd frame, 480 x 270): `bash scratch/motion.sh`.
3. Submit the final render as a preemptible GPU job:
   `PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-sunflower 2 bash $PWD/render_job.sh`.
   The job skips frames that exist. If it dies, submit it again as `vc-sunflower-2`.
4. Encode the frames and the sound: `bash encode.sh`.

## Output

- Final clip: `media/final/ST_sunflower_c1_1080p60.mp4` (1920 x 1080, 60 fps, AAC).
- Frames: `media/frames_c1/`. Sound: `media/audio.wav`. Contact sheet: `scratch/final_sheet.jpg`.
- A fix round makes a new cut (`_c2`). Do not overwrite c1.
