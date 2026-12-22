# Defense token clips

Manim clips that replace the JS token animations of the PhD defense deck (`~/slides`). Read `storyboard.md` first. It lists the scenes, the slide each one replaces, and the render and install steps.

- Environment: conda env `anim` (`/home/bchao/miniforge3/envs/anim/bin`), CPU rendering, `CAPTIONS=0`.
- Render: `./render.sh l animation_defense_tokens_v2.py` (480p check) or `./render.sh s animation_defense_tokens_v2.py` (1080p60 sections). Strip clips: `scratch/render_strip_v2.sh`.
- Install into the deck: `python install_clips_v2.py` (v2 renders, current). `install_clips.py` installs v1.
- Versioning: never edit a rendered version in place. Copy to `_v2.py` and add a docstring line that says what changed.
- `tokfield.py` is a copy of `../defense_intro/tokfield.py` with two additions (per-token alpha, plain colours). Do not edit the original in `../defense_intro/`.
- `tokfield_v2.py` is the v2 raster token engine (opaque tiles, edge slides, merges in place). The v2 scripts use only this engine.
