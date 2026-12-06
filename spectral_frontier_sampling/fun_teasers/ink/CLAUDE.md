# Spectral Tracing: 20-s sumi-e ink teaser (ink)

Current script: `render_ink_v1.py` (never overwrite a version shown to Brian; a fix round is `_v2.py`).
No manim: numpy + PIL + cv2 frames piped to ffmpeg through `../common.py` (`cli`, workers 14). Sound is synthesized:
Karplus-Strong plucks (`pluck`), noise brush swishes, wind.
Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH; python render_ink_v1.py l|h` ->
`media/final/ST_ink_v1_<540p30|1080p60>.mp4` and `scratch/sheet_*.jpg`; `python render_ink_v1.py still 0.5 10.3` -> `scratch/still_*.png`.

- Prompt: mountain lake (50). Painting = real x0-hat per step (`x0(50, k)`), turned into ink wash on procedural rice paper.
  The final frame uses `final(50)` with more vermilion and a little indigo.
- Painted side is drawn to scale: 760 px * n / 256, with n from `OURS[50]` (64 for steps 0-28, then 14 growths up to 256).
- 15 brushes on the rack, one per latent size, bristle width 7 px * 256 / n. At each growth the brush in hand goes back
  and the next finer one comes out, and the scroll unrolls to the new size. One pluck per growth, pitch rises as the brush gets finer.
- Text: "N of 16,384 tokens" (`tokens(n)`), "step k of 50"; end: seal "5.6x", "5.6x faster than full resolution",
  "12.5 s vs 70.5 s" (`PROMPTS[50]`, measured).
