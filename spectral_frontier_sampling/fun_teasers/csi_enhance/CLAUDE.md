# Spectral Tracing fun teaser #4: crime-lab "ENHANCE!" (csi_enhance)

Current script: `render_csi_enhance_v1.py` (v1, 2026-12-06). Never overwrite a version shown to Brian: a fix round is `_v2.py`.
No manim: numpy + PIL frames piped to ffmpeg through `../common.py` (`cli`, 14 workers), sound synthesized in numpy/scipy.
Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH; python render_csi_enhance_v1.py l|h` (about 15 s / 1 min)
-> `media/final/ST_csi_enhance_v1_<540p30|1080p60>.mp4` + `scratch/sheet_*.jpg`; `... still 0 9.9 19` -> `scratch/still_*.png`.

- Prompt: Kyoto torii (12). Left: x0-hat per step (`x0`) on its real token grid (`OURS[12]`), viewed through a window that
  pushes in on the gate characters (TARGET = (0.27, 0.12) of the image, found on the final image).
- Two refused ENHANCE commands (steps ~21 and ~26: frontier ring 9 / 15 vs grid edge 32), then one ENHANCE per real growth
  (`growth_steps(12)`: steps 27, 29, 33, 34, 35, 36, 38, 39, 41, 42; 64 -> 92 -> ... -> 256). Each growth = a scan sweep that
  re-tiles the whole grid uniformly, then a zoom push (window = 40 tokens across). DECODE shows the real 2048 px final.
- Readouts: step, grid, tokens "N of 16,384", frontier ring vs grid edge (`frontier(12)`), run clock = measured 18.6 s split
  over the steps by the FLOP model (`step_times`). End: 3.8x faster, ours 18.6 s | full res 70.6 s (`PROMPTS[12]`).
