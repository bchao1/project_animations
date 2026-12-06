# Spectral Tracing: 20-s 8-bit platformer teaser (platformer)

Current script: `render_platformer_v1.py`. Never overwrite a version shown to Brian: a fix round is `_v2.py`.
No manim: numpy + PIL frames at 480 x 270, scaled x4 (nearest) to 1080p, then the x0-hat inset and the final image
are pasted at full resolution. Chiptune and sound effects are made with numpy (`build_audio`). Font: Press Start 2P.

Render (env `anim`: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`):
- `python render_platformer_v1.py l` gives `media/final/ST_platformer_v1_540p30.mp4` (about 15 s).
- `python render_platformer_v1.py h` gives `media/final/ST_platformer_v1_1080p60.mp4` (about 35 s).
- `python render_platformer_v1.py still 0 8.4 ...` writes `scratch/still_ST_platformer_v1_<t>.png`.

What the level means (paper Fig. 2 on the climber, prompt 14):
- x = sampling step 1 to 50. Height = compute per step (paper FLOP model `cost(n)`; full res = top of the screen).
- Bricks (colors of the final image) fill each column up to the spectral frontier: signal. Static above it: noise.
- TRACER (ours, amber) walks on `OURS[14]`. Its path appears only under its feet (it is not known ahead).
- 2X STAGES (SPEED-3, cyan) walks a fixed path: 64 to 128 at step 27, to 256 at step 36 ("X4 TOKENS!").
- FULL RES (red) walks on the top at 256.
- Walked columns are tinted in the runner's color up to its path (= compute paid). Hatching = noise that a rival
  paid above our path (only pixels above both our path and the frontier).
- Coins per step = round(6 x cost(n)), at least 1. Bottom bars = compute paid so far, as a share of 50 full-res steps.

Numbers: 17.2% / 34.7% / 100% = `compute_frac` (asserted against `sfs_v3.json`); "2X LESS" = 34.7 / 17.2 = 2.01;
5.3X and 13.2 s vs 70.5 s = measured (`PROMPTS[14]`). Inset tokens = (n/2)^2 of 16,384.
Note: from step 41 to 45 our grid is a little behind the true frontier (the bricks rise above the hero). That is the
real run; it is not a drawing error.
