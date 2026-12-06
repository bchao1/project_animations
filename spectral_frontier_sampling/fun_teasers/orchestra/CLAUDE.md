# Spectral Tracing fun teaser #9: orchestra

Current script: `render_orchestra_v1.py` (v1, 2026-12-06). Never overwrite a version shown to Brian: a fix round is `_v2.py`.
No manim. numpy + PIL frames go to ffmpeg through `../common.py` (`cli`, 14 workers). The music is synthesized
(additive strings, hall reverb, applause).
Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH; python render_orchestra_v1.py l|h|still t ...`
writes `media/final/ST_orchestra_v1_<540p30|1080p60>.mp4` (h takes about 40 s) and `scratch/sheet_*.jpg`.

- Concept: a concert stage seen from above. Each row of chairs is a frequency ring (32 drawn rows, 4 rings each, seats
  ∝ radius). Players wake from the inner bass rows outward when `frontier(14)` passes their ring. Full res pays all
  16,384 seats from step 1. Spectral Tracing hires rows only up to n/2 of `OURS[14]`, in 11 growths (amber edge).
- Payroll = compute (`cost()`, paper FLOP model). Hatched grey = pay to players still asleep (cost above the frontier).
- Numbers: 83% (full res pay to sleeping players = 0.835, same as clip M3), 17.2% (`compute_frac(OURS[14])`),
  5.3× faster and 13.2 s vs 70.5 s (measured, `PROMPTS[14]`), seat counts = tokens (n/2)².
- Timeline: 0 to 1.6 s poster, 1.6 to 13.2 s steps 0 to 50, 13.2 to 15.2 s results, 15.2 to 20 s bow and end card.
- Sections enter in pitch order as the frontier passes them (basses ring 1, cellos 9, violas 25, violins 49, piccolos 89).
