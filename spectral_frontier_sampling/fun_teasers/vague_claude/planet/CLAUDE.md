# Vague teaser 9: planet (from dust to city lights)

A 3D teaser clip with no text. A small dusty rock gathers dust and grows into a living planet in 11 small steps. Its
detail comes coarse to fine: a grey lump, warm cracks, first seas, continents, green land, mountains and snow, clouds.
Then the star swings behind it, the night side shows city lights, and the moon passes. At the end the 11 earlier
stages pop up in a row beside it, small to big. Brief: `../BRIEF.md`. Times and stages: `storyboard.md`.

Never overwrite a version Brian has seen. A fix round is a new file with `_c2` in the name.

## Real data

- The 12 planet sizes are the 12 distinct latent sides of `OURS[35]` in `../../common.py` (astronaut in dunes):
  64 66 68 72 74 86 90 112 126 160 214 256. The planet radius is proportional to the side (1 to 4 scene units).
- `timeline.py` reads the sizes from `common.py`. The Blender venv has no scipy, so there it uses a stored copy of
  the same list, and an assert checks the two match.
- Stage j has detail level j. The terrain noise gets 0.4 + 1.25 j octaves, so finer detail comes with each growth.
- There is no picture surface, so the clip uses no x0-hat images.

## Commands

Environments: Blender 4.5 as pip `bpy` (`/home/bchao/bulk/envs/bpy45`, needs
`LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib`), and conda env `anim` for numpy, PIL, scipy and ffmpeg
(`export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`).

1. Backdrop (env anim, about 5 s): `python make_bg.py` writes `data/bg.png`.
2. Stills on the launcher CPU:
   `BTHREADS=16 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py --mode preview --times 0,6.3,13.5 --out scratch/x`
3. Low-res motion check (CPU, 4 processes, about 6 min): `bash scratch/motion.sh`, frames in `scratch/motion/`.
4. Final render, a 2-GPU preemptible batch job (resumable: frames that exist are skipped):
   `PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-planet 2 bash <abs path>/render_job.sh`.
   Frames go to `media/frames/`. Delete the job when it is done (`kubectl delete pytorchjob vc-planet`).
5. Encode (env anim): `python encode.py` builds the sound (`audio.py`, `media/audio.wav`), adds a soft vignette and a
   cosine fade, and writes the mp4.

## Output

`media/final/ST_planet_c1_1080p60.mp4` (1920 x 1080, 60 fps, AAC, faststart, 20.5 s). Contact sheet:
`scratch/final_sheet.jpg`.
