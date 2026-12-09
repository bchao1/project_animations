# Vague teasers, Claude-only build: shared brief (2026-12-07)

Brian loved the 3D nesting-doll clip (`../matryoshka/v2_3d/`, v3 is the current cut) as a vague teaser post for the
Spectral Tracing launch on X. He asked for 10 more in the same spirit, built by Claude alone, end to end.

## Sandbox rule (hard)

Another tool (Codex) built its own versions in `../vague/`. **Do not open, read, list, grep, copy or run anything in
`../vague/`**, and do not look at its GPU jobs (names `vq-*`) or its logs. Work only in your own folder
`vague_claude/<slug>/`. Your only code sources are `../matryoshka/v2_3d/` (Claude's dolls), `../common.py`, and what you
write. Name your GPU jobs `vc-<slug>` (lower case, `-` instead of `_`).

## What every clip must get across (without words)

The method grows the image in small steps, right behind the detail that has appeared:

1. It gets bigger in many **small steps** (not a few big jumps, never doubling).
2. Detail appears **coarse first, fine last**.
3. It grows **only when it needs to**.

The step sizes come from a real schedule: `OURS[idx]` in `../common.py` is the latent side per step (50 steps). Its
distinct values are the sizes. Make the object's height or radius proportional to them, so the rhythm of small steps
then larger ones is the real one. Real images where a picture surface exists: `x0(idx, step)` (blurry early, sharp
late) and `final(idx)`. Read `../common.py` for these helpers.

## Shared rules

- 1920 x 1080, 60 fps, AAC sound, faststart, 20 to 21 s. No text, no logo, no UI, no numbers on screen.
- Original designs only: no real brands, characters, shows or game art.
- Cute and elevated: warm cinematic light, shallow depth of field, soft bokeh, a dark mysterious space or a calm real
  place. The first frame already looks good (it is the poster frame). The last 2 s rest on a beautiful final view.
- Structure on a 120 bpm grid (beat 0.5 s, eighth 0.25 s), like the dolls v3:
  intro 0 to 6.0 s (12 beats, the small object alone, a music-box or soft intro), growths from 6.0 s one per beat
  (one per eighth only if there are more than 12), a reveal, then the "ladder" (all stages side by side, small to big,
  or the equivalent), the last big moment on a beat with a resolving strum, 2 s of ring-out, cosine fade.
- Sound in numpy. **Every** event on the grid. The tune ends with a phrase that resolves on the tonic on the last big
  moment. Never stop a melody mid-phrase. (Brian on dolls v2: "the music beats is off", "the end feels very abrupt".)
- Never overwrite a version Brian has seen: a fix round is a new file (`_c2`).

## Template: the dolls (copy, do not edit)

`../matryoshka/v2_3d/`: `timeline_v3.py`, `make_textures.py`, `scene_v3.py` (Blender scene, per-frame animation,
render; note `mat_glow` bokeh, floor fade, camera lag), `audio_v3.py`, `render_job_v3.sh`, `encode_v3.sh`.

Environments:
- Blender 4.5 as pip `bpy`: `LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py ...`
- numpy, PIL, scipy, ffmpeg: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`

Lessons from the dolls:
- Bokeh = camera-facing planes with additive soft-disc emission, warm and dim. Not emissive spheres.
- No opaque backdrop sphere around the camera. Use a large soft glow plane behind the subject.
- A floor that appears late must fade in, and fade out with distance (no hard horizon line).
- Growth must read: camera follows the size with a lag (about 0.45 s); some dust fixed in the world.
- Check every beat on stills for clipping at the frame edge and for parts passing through each other.

## Render cost (important)

The GPUs are shared and busy. Keep a frame under about 4 s on one B200 at 1080p: Cycles, 96 to 160 samples with
adaptive sampling and OptiX denoise, caustics off, max 8 bounces (glass: transmission bounces 8), no volumetrics (fake
light shafts with soft emissive planes). Avoid rebuilding big meshes every frame; build once, then move, scale, swap
visibility or shape keys. Test the speed on a preview still before you submit.

## Work steps

1. Read your storyboard in `STORYBOARDS.md` (written by the lead). You may refine details, but keep the idea, the
   schedule and the ending. Copy your section to `<slug>/storyboard.md` with the exact times you choose.
2. Build the scene. Preview stills on the launcher CPU (it has no GPU for us): `BTHREADS=16`, 640 x 360, 16 samples.
   Look at them and fix. Then a low-res motion check (every 2nd frame, 480 x 270, 12 samples) and look at a sheet.
3. Final render as a GPU batch job:
   `/home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-<slug> 2 bash <abs path>/render_job.sh`.
   Use `PREEMPT=1` (our dedicated GPUs are taken). The job may wait in Pending: that is normal, do not work around it.
   The render script must skip frames that exist, so a dead job can be resubmitted as `vc-<slug>-2`. Never run CUDA on
   the launcher. Delete your job when it is done.
4. Encode to `<slug>/media/final/ST_<slug>_c1_1080p60.mp4`, make a contact sheet
   (`ffmpeg -i X -vf "fps=2,scale=320:180,tile=6x7" -frames:v 1 <slug>/scratch/final_sheet.jpg`) and look at it.
5. Write `<slug>/CLAUDE.md` (what it is, the real data used, commands, output path) in plain, simple English.

Do not commit, do not touch the thread editor page, do not edit other folders.

Report back: final mp4 path, duration, size, 3 lines on the beats, and what is still weak.
