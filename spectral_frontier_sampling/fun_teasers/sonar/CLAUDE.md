# Spectral Tracing fun teaser #2: sonar

Current script: `render_sonar_v1.py` (v1, 2026-12-06). Never overwrite a version shown to Brian; a fix round is `_v2.py`.
No manim: numpy + PIL + cv2 frames to ffmpeg via `../common.py` (`cli`, 14 workers), sound synthesized in numpy.
Env: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`.
Render: `python render_sonar_v1.py l|h` -> `media/final/ST_sonar_v1_<540p30|1080p60>.mp4` (+ contact sheet in scratch/);
`python render_sonar_v1.py still 0 7.8 18.9` -> `scratch/still_*.png`. 1080p60 takes about 1 min.

- Prompt: jellyfish (54). Scope = 2D frequency plane, radius = ring 0..128. Ring echo strength = real log10 SNR per step
  (`common.lsnr(54)`, echo at >= delta), angular texture = 2D FFT magnitude of the final image (normalised per ring).
- Amber range circle = our latent's n/2 (`OURS[54]`): 32 until step 40, growths at steps 41..48 (36, 40, 52, 56, 72,
  94, 111, 128). Outside it the scope is dimmed (not scanned). Red dashed = fixed 2x rule (`SPEED3`: 32, 64 at step 27,
  128 at step 36), "pinging empty sea" at its jumps.
- Periscope: x0-hat at the step on its real token grid (`token_mosaic`, n/2 tokens per side).
- End: 7.4X faster, 9.6 s vs 70.5 s at full size (`PROMPTS[54]` measured times).
- Known: the oracle frontier (final-image P) runs ahead of our range for this prompt, so emerged echoes show faintly
  outside the range at steps 38..47. That is the real data (the rule tests residual power, not P).
