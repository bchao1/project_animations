# Lanterns: a vague teaser for Spectral Tracing (Claude build, c1, 2026-12-07)

This clip is a 3D teaser with no text. A small paper lantern floats over a pond at night. It grows in 10 small steps.
Each new lantern closes around the old one and shows a sharper picture. At the end, all 11 lanterns hang on a string
in a row, small to big. The shared rules are in `../BRIEF.md`. The beats are in `storyboard.md`.

## Real data

- The prompt is the Kyoto torii (cinematic 12). The schedule is `OURS[12]` from `../../common.py`.
- The sizes are 64, 92, 110, 114, 122, 134, 144, 156, 166, 200 and 256. The height of a lantern is size / 64 scene
  units.
- Each lantern shows `x0(12, step)` at the step where its size starts (27, 29, 33, 34, 35, 36, 38, 39, 41, 42). The
  picture is a mosaic of (n/2)² tokens. The tiny lantern runs through steps 0 to 26. The big lantern shows `final(12)`
  after the reveal.

## Files

| File | What it does |
|---|---|
| `timeline.py` | Times on the 120 bpm grid, sizes, steps, and the lantern shape |
| `make_textures.py` | Paper textures (face, bands, hoops, blossoms, picture) in `data/tex/` |
| `scene.py` | The Blender scene, the animation for each frame, and the render |
| `audio.py` | The sound in numpy (music box, koto tune, tocks, bell runs) |
| `render_job.sh` | The GPU render, one Cycles process for each GPU. It skips frames that exist. |
| `fade_frames.py` | The cosine fade to black over the last 1 s |
| `encode.sh` | Frames and sound to the final mp4, and the contact sheet |

## Commands

Use the anim environment for textures, sound and the encode: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`.

1. Make the textures (about 40 s): `python make_textures.py`.
2. Make preview stills on the launcher CPU:
   `BTHREADS=32 LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib /home/bchao/bulk/envs/bpy45/bin/python scene.py --mode preview --times 3,7.8,12.6,19 --out scratch/prev`.
3. Run the low-res motion check (every second frame, 480 x 270): `bash scratch/motion.sh`. It writes
   `scratch/motion_preview.mp4` and `scratch/motion_sheet.jpg`.
4. Submit the final render as a preemptible GPU job from the launcher:
   `PREEMPT=1 /home/bchao/wavelet-diffusion/configs/rhoda/submit.sh vc-lanterns 2 bash <this folder>/render_job.sh`.
   The frames go to `media/frames/`. If the job dies, submit it again with a new name (`vc-lanterns-3`).
   The first frame of each process waits about 5 min for the CUDA kernels. After that a frame takes about 2 to 3 s.
   The bpy wheel finds no OptiX, so the scene uses CUDA and runs the OIDN denoiser on the GPU. On the CPU of the pod,
   the denoiser took 6 to 10 s for each frame.
5. Encode: `bash encode.sh`.

## Output

`media/final/ST_lanterns_c1_1080p60.mp4` (1920 x 1080, 60 fps, AAC, 20.5 s). A fix round makes a new file (`_c2`).
Never overwrite a version that Brian saw.
