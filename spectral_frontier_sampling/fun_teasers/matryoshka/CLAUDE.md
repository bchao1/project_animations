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
