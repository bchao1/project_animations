# Vague teaser posts: shared brief (2026-12-06)

Brian loved the 3D nesting-doll clip (`../matryoshka/v2_3d/`, v3 is the current cut) as a vague teaser post for the
Spectral Tracing launch on X. He asked for 10 more in the same spirit. Each one is a short, cute, elevated 3D animation
of a real object that grows. The clip has no text, no method name and no numbers, but someone who later reads the paper
says "oh, that was it".

## What every clip must get across (without words)

The method grows the image in small steps, right behind the detail that has appeared. Pick an object where all three of
these are physically true:

1. It gets bigger in many **small steps** (not a few big jumps, never "doubles").
2. Detail appears **coarse first, fine last**.
3. It grows **only when it needs to** (when the detail or the body is ready).

Use a real growth schedule for the step sizes: `OURS[idx]` in `../common.py` gives the latent side per step (50 steps).
Its distinct values are the sizes. Example: `sorted(set(OURS[35]))` = 64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214,
256. Make the object's size proportional to these (or to their square root for areas), so the rhythm of small then larger
steps is the real one. Where the object has a picture surface, show the real images: `x0(idx, step)` (the model's
estimate at a step, blurry early, sharp late) and `final(idx)`. Read `../common.py` for these.

## Shared rules

- 18 to 21 s, 1920 x 1080, 60 fps, AAC sound, faststart. No text, no logo, no UI on screen.
- Original designs only: no real brands, characters, shows or game art.
- Cute and elevated: warm cinematic light, shallow depth of field, soft bokeh, a dark mysterious space or a calm real
  place. One camera idea per beat. The last 2 s rest on a beautiful final view (the "ladder" of the dolls: the stages
  side by side, small to big, is a strong ending where it fits).
- Sound: synthesized in numpy. One tune, on a beat grid (120 bpm: beat 0.5 s, eighth 0.25 s). **Every** sound event
  sits on that grid (Brian's feedback on the dolls v2: "the music beats is off" and "the end feels very abrupt"). The tune
  ends with a phrase that resolves on the tonic on the last big moment, then 2 s of ring-out and a cosine fade with the
  picture. Do not stop a melody in the middle of a phrase.
- Never overwrite a version Brian has seen: a fix round is a new file (`_v2`).

## Template: the dolls (copy, do not edit)

`../matryoshka/v2_3d/`: `timeline_v3.py` (all times), `make_textures.py` (PIL textures), `scene_v3.py` (Blender scene,
per-frame animation, render), `audio_v3.py` (music + effects), `render_job_v3.sh` (one Cycles process per GPU,
resumable), `encode_v3.sh` (frames + wav -> mp4, vignette, fade). Copy what you need into your own folder.

Environments:
- Blender 4.5 as the pip package `bpy`: `LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py ...`
- numpy, PIL, scipy, ffmpeg: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`

Lessons from the dolls (they cost a few rounds):
- Bokeh: camera-facing planes with an additive soft-disc emission (`mat_glow` in scene_v3.py), not emissive spheres
  (those render sharp and white). Keep them warm and dim (strength about 1).
- No opaque backdrop sphere around the camera (it made a hard black edge). Use a large soft glow plane behind the subject.
- A floor that appears late must fade in (alpha) and fade out with distance, or it shows a hard horizon line.
- Growth must read on screen: let the camera follow the size with a lag (about 0.45 s) and keep some dust fixed in the
  world, so each step visibly makes the object bigger.
- Check every beat on stills for clipping at the frame edge and for parts passing through each other.

## Work steps

1. Write `storyboard.md` in your folder: the object, why it matches 1-3 above, the beats with times on the grid, the
   real schedule you use, the final view. Keep it short.
2. Build the scene. Preview stills on the launcher CPU (it has no GPU for us). Use `BTHREADS=16` (10 clips are built at
   the same time on this CPU), `--mode preview` at 640 x 360. Look at them and fix.
3. Low-res motion check (optional but recommended): every 2nd frame at 480 x 270, 12 samples.
4. Final render as a GPU batch job:
   `/home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vq-<slug> <ngpu> bash <abs path>/render_job.sh`.
   Before you submit, run `kubectl get pytorchjobs` and count GPUs of our running/pending jobs. Our dedicated quota is 4
   GPUs (non-preemptible). If dedicated GPUs are free, use at most 2 of them non-preemptible. Otherwise submit with
   `PREEMPT=1` (2 GPUs). Preemptible jobs can be evicted: the render script skips frames that exist, so just resubmit
   under a new name if it dies. Never run CUDA on the launcher. Watch with `kubectl get pods | grep vq-<slug>` and
   `kubectl logs`. Delete your finished job (`kubectl delete pytorchjob vq-<slug>`).
5. Encode to `<folder>/media/final/ST_<slug>_v1_1080p60.mp4` and make a contact sheet
   (`ffmpeg -i X -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 scratch/final_sheet.jpg`). Look at it.
6. Write `<folder>/CLAUDE.md` (what it is, real data used, commands, output path). Plain simple English.

Do not commit, do not touch the thread editor page, do not edit other folders. Keep scratch files in your folder's
`scratch/`. Big frame folders are fine in `<folder>/media/` (it is git-ignored).

Report back: final mp4 path, duration, size, 3 lines on the beats, and anything that is still weak.
