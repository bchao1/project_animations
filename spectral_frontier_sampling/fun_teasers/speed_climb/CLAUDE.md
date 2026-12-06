# Spectral Tracing: 20-s speed-climbing broadcast teaser (speed_climb)

Current script: `render_speed_climb_v1.py`. Never overwrite a version that Brian has seen. A fix round goes in `_v2.py`.
No manim. The script draws numpy and PIL frames at 2x size, scales them down, and pipes them to ffmpeg through
`../common.py` (`cli`, `encode`). The sound is made in numpy: crowd, start beeps, hold slaps, pickup clinks, buzzers.

- Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`, then `python render_speed_climb_v1.py l|h`.
  Output: `media/final/ST_speed_climb_v1_<540p30|1080p60>.mp4`, about 40 s for h with 14 workers.
  `... still 6.5 10.5` writes `scratch/still_*.png`. Each render also writes a contact sheet to `scratch/`.
- Story: a made-up event ("DIFFUSION OPEN · SPEED FINAL"). The wall has 50 holds, and one hold is one denoising step.
  Each climber's pack has an area that grows with its tokens, (n/2)^2. Full res carries 16,384 tokens from hold 1.
  Spectral Tracing starts at 1,024 tokens and gains tokens only at its 11 real growth steps (`OURS[14]`).
- Times: the seconds per hold come from `step_times()`. The measured totals are 13.24 s and 70.50 s, and the
  paper's FLOP model splits them per step. The race clock runs at 2x real time and then ramps to 16x. The clock bug
  shows the rate. Speedup 5.3x = 70.5 / 13.2.
- Monitors: the real decoded x_t of each arm per step (`xt(k, 'cont_mode' | 'fullres')`). Each is drawn as a token
  mosaic at its latent size. Each monitor shows the final image after its climber tops out.
