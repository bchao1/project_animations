# Vague teaser: stacking cups (cut c1, 2026-12-07)

A 3D teaser for the Spectral Tracing launch on X. Soft pastel stacking cups with faces sit on a sunny play mat. Each
new cup flips over in the air and lands upside down over the old one, so the bigger cup keeps the smaller one inside.
At the end the cups pop out one by one and stack into a tower. The tower is the schedule: small steps first, then
bigger ones. No text, no numbers. The shot list with exact times is in [storyboard.md](storyboard.md). The rules are in
[../BRIEF.md](../BRIEF.md) and section C of [../STORYBOARDS_2.md](../STORYBOARDS_2.md).

Never overwrite a cut that Brian saw. A fix round is cut c2: new output names (`_c2`) and a new frames folder.

## Real data

- The schedule is `OURS[14]` (climber on a ridge) from `../../common.py`. Its 12 distinct latent sides are 64 74 78 84
  92 102 110 132 156 180 214 256. Cup k is `SIZES[k] / 64` units tall, and its radius scales the same way.
- The sticker on cup k shows the real x0-hat `x0(14, s_k)` as a mosaic of (n/2)^2 tokens. s_k is the step where that
  size starts. The smallest cup runs steps 0 to 19 in the intro. Its first 1.4 s mix in the real noisy state `xt(0)`.
- The biggest cup shows the real final image `final(14)` after the reveal.

## Commands

Set the environments first:

```
export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH                     # numpy, PIL, ffmpeg
BPY="env LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python"
```

1. Make the textures (about 6 s): `python make_textures.py`. It writes 40 PNG files to `data/tex/`.
2. Render stills on the launcher CPU: `BTHREADS=16 $BPY scene.py --mode preview --times 0,8.6,19 --out scratch/x`.
3. Check every frame for cups that pass through each other or the floor: `$BPY scratch/check.py [t0 t1]`.
4. Run the low-res motion check (every 2nd frame, 480 x 270): `bash scratch/motion.sh`. It writes
   `scratch/motion_snd.mp4` and `scratch/motion_sheet.jpg`.
5. Render the final frames on 2 GPUs as a preemptible batch job:
   `PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-stacking-cups 2 bash $PWD/render_job.sh`.
   The frames go to `media/frames_c1/`. The script skips frames that exist. If the job dies, submit it again as
   `vc-stacking-cups-2`. When the job is done, delete it.
6. Encode: `bash encode.sh`. It makes the sound (`audio.py`), adds a soft vignette and a 1 s fade, and writes the mp4.

## Output

`media/final/ST_stacking_cups_c1_1080p60.mp4` (1920 x 1080, 60 fps, AAC, faststart, 20.5 s).

## Status

- c1 rendered on 2026-12-07 with the job `vc-stacking-cups` (2 B200 GPUs, preemptible). It waited 75 min in Pending.
  Then it took 2.5 h, at 14 s a frame on each GPU. Sampling took 3.6 s of that time. The other 10 s was the denoiser
  on the CPU. `scene.py` now sets `denoising_use_gpu`, but no render has used that change yet.
- The job is deleted. The frames are in `media/frames_c1/` (1230 PNG files).
