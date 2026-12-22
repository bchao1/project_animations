# Token-efficient generation teaser

This folder makes an 8 s teaser of four token-efficient diffusion papers in ten styles. The ground truth is `storyboard.md`. It has the brief, the exact text, the sources, and the beats.

- Environment: the conda env `anim`. Run `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH` first. It gives python with numpy, cv2, and Pillow, and ffmpeg.
- Engine: the clip is not manim. `te_common.py` composites each frame in numpy and `render.py` pipes the frames to ffmpeg. The brief fixes pixel sizes, 10 px diagonal dividers, and video panels clipped to slanted shapes. Numpy does this exactly and fast.
- Code: `te_common.py` holds the brief constants, text sprites with the soft shadow, and polygon masks with anti-aliasing. It also holds the four demo sources (`FovSource`, `LotSource`, `GrowSource` for SPEED and Spectral Tracing). Each style is one file in `styles/te_sNN_<name>.py` with a docstring that describes its look.
- Render: run `./render_styles.sh l [NN ...]` for 768x512 30 fps previews or `./render_styles.sh h` for 1536x1024 60 fps finals (exactly 480 frames, crf 14). All styles run in parallel in about 2 minutes. Logs go to `media/logs/`.
- One frame: run `python render.py styles/te_s01_slash_quad.py still 2.5 out.png`.
- Assets: run `python scratch/prep_assets.py`. It writes `data/` (not in git) from `~/slides/assets`, `~/bulk/spd_race/out`, and `../spectral_frontier_sampling/data/capture_v3`.
- QA: `scratch/qa.sh <video> <out.jpg>` makes a 12-frame contact sheet. Also look at the last frame (t = 7.95 s) of the styles that end on four columns.
- Site: run `python scratch/build_site.py`. To serve it, run `cd site && SLIDES_AUTH="$(cat ~/bulk/supp_auth)" python3 serve.py 8431`, then start a Cloudflare quick tunnel with `~/bulk/tools/cloudflared tunnel --no-autoupdate --url http://localhost:8431`. The tunnel URL is new on every restart.
- Fonts: `fonts/` holds Liberation Sans (SIL OFL), which has the same letter widths as Arial. If `Arial.ttf` and `Arial Bold.ttf` are in `fonts/`, the engine uses them first.
- Pitfall: in `draw_panel`, the frame offset and the pixel box must both use `floor`. A mix of `round` and `floor` made an empty slice and blank panels.
- Pitfall: during a wipe or a slide, pass `poly_local` for the full panel to `GrowSource`. If you do not, the SPEED and Spectral Tracing squares lay out inside the thin moving sliver.
