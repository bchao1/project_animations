# Spectral Tracing fun teaser #10: CRT TV (crt_tv)

Current script: `render_crt_tv_v1.py` (v1, 2026-12-06). Never overwrite a version shown to Brian: a fix round is `_v2.py`.
No manim: numpy + PIL + cv2 frames piped to ffmpeg through `../common.py` (`cli`, 14 workers). Sound is made in numpy.

- Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`, then `python render_crt_tv_v1.py l|h`
  (output `media/final/ST_crt_tv_v1_<540p30|1080p60>.mp4`, contact sheet in `scratch/`), or
  `python render_crt_tv_v1.py still 5.2 12.9` (frames in `scratch/`). The 1080p60 render takes about 30 s.
- Content: the climber (prompt 14). Both sets show the REAL decoded noisy states x_t of the two runs (`common.xt`).
  Scan lines are latent rows: full res always has 256 lines, ours has `OURS[14][step]` lines. The LINES dial clicks at the
  11 real growth steps. The steps follow the measured wall clocks (`step_times`), and the clock runs at 1.25x real time.
- Numbers: 13.2 s vs 70.5 s and 5.3x (`PROMPTS[14]`). Tokens are (n/2)^2 of 16,384. "Compute used" is the cumulative
  FLOP-model cost divided by 50 full-res steps, so ours ends at 17.2%. The POWER needle shows the per-step cost(n).
- Sound: hiss per set that follows that set's sigma, an e-piano theme low-passed by our line count, a clunk at each growth.
