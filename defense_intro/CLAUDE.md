# Defense intro clips

Read [storyboard.md](storyboard.md) first. It names the current script, the beats and the data sources.

- Environment: conda env `anim` (manim 0.19.1). `render.sh` puts it on the PATH. No GPU.
- Render: `./render.sh l` for a preview, `./render.sh h` for the 1080p60 clips. `h` also copies the clips into `~/slides/assets/clips/defense_intro/`.
- Engine: `tokfield_v2.py` for v2 (a copy of `../defense_tokens/tokfield_v2.py`; extend this copy only), `tokfield.py` for v1. Every frame is a function of time. If the state at `T` equals the state at 0, the clip loops. Keep that true in every new version.
- The scenes keep all moving mobjects in one `Group` (`self.root`) and hand only that group to the renderer (`Loop.begin_animations`). Do not add mobjects to the scene directly: the Cairo renderer freezes them in the static background.
- Versioning: never edit a rendered version. Copy it to `_v2.py`, add a docstring line, and record the change in the storyboard.
- Images are not in git. Run `python prep_assets.py` to copy them into `data/`.
