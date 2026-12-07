# Spectral Tracing fun teaser #7: nesting dolls (matryoshka)

Current script: `render_matryoshka_v1.py` (v1, 2026-12-06). Never overwrite a version shown to Brian: a fix round is `_v2.py`.
No manim. numpy + PIL frames go to ffmpeg through `../common.py` (`cli`, 14 workers). Plucked folk tune and wood clacks
are made in numpy.

Render (env `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`):
`python render_matryoshka_v1.py l|h` writes `media/final/ST_matryoshka_v1_<540p30|1080p60>.mp4` and
`scratch/sheet_*.jpg`. `python render_matryoshka_v1.py still 3.4 12.3` writes stills. h takes about 35 s.

- Prompt: astronaut in dunes (cinematic 35). There are 12 dolls, one per latent size of our real schedule `OURS[35]`
  (64 to step 37, then 66 ... 256 at steps 38 to 48). Doll height is proportional to n. Each belly shows the real x0-hat
  at that step as (n/2)² tokens. The largest doll shows the final image.
- Cut-away part: our shells and the SPEED-3 shells (64, then 128 at step 27, then 256 at step 36). The inside is warm wood
  up to 2 × the spectral frontier (`common.frontier`), and grey static elsewhere. "N still noise" = tokens(n) −
  tokens(2·frontier). The step clock is slow over steps 25 to 48, where the two schedules differ.
- Numbers: compute 12% vs 35% of full res (`compute_frac`, FLOP model); 7.7× faster, 9.2 s vs 70.7 s (measured,
  `PROMPTS[35]`).

## v2 3D (2026-12-06): `v2_3d/`, for the vague teaser post

Brian's brief: no text and no method name, no 2x comparison, no numbers. Only a cute, mysterious 3D nesting doll that
grows. Keep the row of dolls (the "ladder") and the plucked folk tune. 18 s, 1920 x 1080, 60 fps.

- Story (`v2_3d/timeline.py`): A (0 to 6 s) the small doll floats in a dark warm space, its belly picture comes out of
  noise (real x0-hat, steps 0 to 37). B (6 to 11 s) 11 growths, one per beat at 120 bpm: halves of the next doll fly in
  and screw shut around it. The sizes are the real schedule `OURS[35]` (64, 66, 68, ... 256). C (11 to 13.2 s) the big
  doll twirls, its belly turns into the final picture, it winks. D (13.2 to 18 s) it lands on a glossy floor, opens, and
  the 11 inner dolls pop out into a row, smallest on the left. All hop on the last strum, fade out.
- Textures: `python v2_3d/make_textures.py` (env anim, about 7 s, writes `v2_3d/data/tex/` and `data/plan.json`).
- Scene: `v2_3d/scene_v2.py` (Blender 4.5 via pip `bpy`, venv `~/bulk/envs/bpy45`; needs
  `LD_LIBRARY_PATH=/home/bchao/bulk/envs/bpylibs/lib`). Stills on the launcher CPU:
  `... python scene_v2.py --mode preview --times 3,12.9 --out scratch/x`. Low-res motion check:
  `--frames 0:1080 --stride 2 --res 480x270 --samples 12` (about 8 min with 4 processes, `BTHREADS=36`).
- Final: a 4-GPU batch job running `bash v2_3d/render_job.sh` (job name dolls-v2). One
  Cycles OptiX process per GPU, resumable, frames in `v2_3d/media/frames_v2/`. Then `bash v2_3d/encode_v2.sh` writes
  `media/final/ST_matryoshka_v2_3d_1080p60.mp4` (sound from `v2_3d/audio_v2.py`, vignette, fade).
- The camera follows each growth with a 0.45 s lag, so each new doll looks bigger for a moment. Dust stays fixed in
  the world, so the growth reads against it.

## v3 (2026-12-06): the current cut

Brian on v2: "the music beats is off" and "the end feels very abrupt". v3 puts every event on the 120 bpm grid (twirl,
ting, wink, floor landing, lid, one pop per eighth note as a rising bell run), adds a closing phrase that resolves on D
with the last strum at 18.5 s, and 2 s of ring-out with a cosine fade. 20.5 s. Frames before 11.0 s are the v2 frames.
Files: `v2_3d/timeline_v3.py`, `scene_v3.py`, `audio_v3.py`, `render_job_v3.sh`, `encode_v3.sh`. Master:
`media/final/ST_matryoshka_v3_3d_1080p60.mp4`. In the editor as F11_Dolls3D.

## v4 (2026-12-07): realistic, high-end look

Brian on v3: "make the dolls so realistic, high-end, classy, and nicer ... F13 snow globes is so good with the specular
glass and highlights, feels real. dolls feels like cartoon". v4 keeps the v3 motion, times and sound. Only the look
changes:

- Textures (`v2_3d/make_textures_v4.py`, writes `v2_3d/data/tex_v4/`, about 3 min): the dolls are painted like a
  lacquer miniature. The colours are deep oxblood, black, midnight blue and emerald. The scarves have fine gold
  brocade, and there are painted roses and gold leaves. The face is painted porcelain: almond eyes with lashes and
  catchlights, thin brows, soft blush and rosebud lips. The picture is an oval miniature in a gilt bead frame. The
  alpha channel is a gold-leaf mask. Everything is drawn at 2 to 3 times the size, then scaled down.
- Scene (`v2_3d/scene_v4.py`):
  - The gold leaf is real metal under a clear coat. The clear coat has a faint orange-peel.
  - The bare wood inside the halves is pale linden.
  - A studio HDRI (Poly Haven `brown_photostudio_02`, CC0, in `v2_3d/data/hdri/`, not in git) shows only in the
    reflections. The camera sees a dark, warm space.
  - Rectangular softbox and strip lights draw long highlights. Light linking makes them light only the dolls, so
    there are no hard streaks on the table.
  - The ladder part sits on a dark walnut table.
  - The colour look is AgX Medium High Contrast. There is a faint glare on the highlights.
  - The backdrop and the bokeh are warm amber (no mauve).
- Render: `bash v2_3d/render_job_v4.sh` as a 4-GPU job (`dolls-v4`). It takes about 8 s a frame on each GPU, and
  the frames go to `v2_3d/media/frames_v4/`. Then run `bash v2_3d/encode_v4.sh`. It adds faint film grain and writes
  `media/final/ST_matryoshka_v4_3d_1080p60.mp4`.
