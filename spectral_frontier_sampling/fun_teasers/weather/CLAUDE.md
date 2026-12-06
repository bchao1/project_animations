# Spectral Tracing fun teaser #3: TV weather broadcast (weather)

The current script is `render_weather_v1.py`. Do not overwrite a version that Brian has seen. Copy it to `_v2.py` for a fix round.
There is no manim. The script draws numpy, PIL and cv2 frames and pipes them to ffmpeg with `../common.py` (14 workers). It synthesizes the jingle in numpy.

- Render (env anim): `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`, then
  `python render_weather_v1.py l|h`. The output is `media/final/ST_weather_v1_<540p30|1080p60>.mp4` plus `scratch/sheet_*.jpg`.
  `python render_weather_v1.py still 0 10.5` writes `scratch/still_*.png`. A 1080p render takes about 1 min.
- Beat 1 (0 to 12 s): the climber's spectrogram, lsnr(14), drawn as a temperature map. Blue is noise and red is signal.
  The colours are the paper's RdBu_r. The y axis is half linear ring and half compute-scaled (c = 0.5).
  - The red warm front is `frontier(14)`. The amber line is `OURS[14]/2`. The white dashed line is `SPEED3/2`.
  - The hatched area is the part of the 2x rule above ours ("forecast: noise").
  - The cam inset shows x0-hat on the token grid. The step counter counts steps done (0 to 50), so growths fall at the same
    steps that the other clips name: the climber's first growth is at step 20.
  - At 9.6 s the tags show 17.2% and 34.7% compute (FLOP model). The lower third shows 13.2 s vs 70.5 s, 5.3x faster.
- Beat 2 (12.6 to 20 s): 7 cards sorted by measured speedup. The icon depends on the speedup: 7x or more is sun, 5x or
  more is partly cloudy, 3.5x or more is rain, and below that is storm. Each card shows the first growth step and a mini
  chart of `OURS[idx]`. The speedups pop in from 15.1 s. The end card at 18 s says "2.9x to 7.7x".
- Known: ours runs below the oracle frontier on steps 42 to 45. This is the real data; the line was not tuned to stay above.
