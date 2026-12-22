# Defense token clips: storyboard

These clips replace the JS token animations in the PhD defense deck (`~/slides`, deck `decks/defense.deck`). Brian said on 2026-12-22 that the JS token animations were not smooth. Each scene redraws one JS slide in the house token look. A scene has one section per click, so the deck plays one section per click.

Current version: `animation_defense_tokens_v2.py` (slide clips) and `roadmap_strip_v2.py` (the roadmap strip), drawn with the token engine `tokfield_v2.py`. The deck has the v2 renders since 2026-12-22. The v1 scripts stay for reference.

## Rules for these clips

- The slide title and the TLDR stay HTML. Each clip keeps the top 110 px and the bottom 130 px of the 1920 x 1080 frame free.
- Positions copy the old JS slide. The helper `P(x, y)` converts a slide pixel to a manim point.
- Every frame is a pure function of time.
- v2 token look (`tokfield_v2.py`, the Spectral Tracing look): every frame is a tiling of opaque rounded tiles. A tile has the mean colour of the image under it, black gaps, and no outline. Tiles never overlap and are never see-through.
- A change from one uniform grid to another is an edge slide: new rows and columns open from zero width and every edge slides. A change between token layouts is a merge in place: the gaps between sibling tiles close and their colours become the parent colour. A split is the same move backwards.
- Plain blue and green tiles (extent colours) are only for layout masks: the LoT mask, the cost grid and the budget layouts.
- One gap for every token size (v1 rule, so edges line up). In each clip the gap in pixels equals the gap of its finest tokens: 0.94 px in spd_motiv, 2.1 px in spd_when, 3.9 px in cost, 1.1 px in lot_pipe, 1.75 px in lot_budget, and 2 px at render size (1 px on the slide) in the strip. During an edge slide, a narrow tile gets at most 0.2 of its width as gap, so new tiles still grow in cleanly. LoT tokens of 1 atom in the strip also get 0.2 of their width. The corner radius of every token size is capped at the radius of a fine token (0.4 x gap, at most 1.6 px). This is smaller than the v1 cap of min(10% of the side, 4 px), so coarse tokens have the same small corners as fine tokens and there are no black diamonds where 4 corners meet.
- Each section starts on the last frame of the section before it.
- Counts and labels change at once. Motion takes 0.3 s to 1.6 s.

## Scenes

| Scene | Slide id | Sections (one per click) | Seconds |
|---|---|---|---|
| S01_SpdMotiv | spd-motiv | full_res, cascaded, progressive | 4.6, 4.7, 4.7 |
| S02_SpdWhen | spd-when | step1, quarter, half, full | 1.0, 4.4, 4.0, 5.1 |
| S03_LotPipe | lot-pipeline | xt, mask, project, dit, heads, loop | 0.6, 1.0, 3.0, 1.0, 1.7, 1.8 |
| S04_Cost | cost | tokens_256, tokens_1024 | 0.6, 1.8 |
| S05_LotBudget | lot-budget | car_full, car_sweep, building_full, building_sweep | 0.6, 4.2, 1.0, 4.2 |
| R_* (roadmap_strip_v2.py) | roadmap strip | one clip per mode | 0.5 to 1.5 |

### S01_SpdMotiv

Three panels, one per click: full-resolution flow matching, cascaded and pyramid models, and the goal of SPEED. Each panel runs its 50 steps once when it shows (x_t = (1 − t) x0 + t ε on the house image). The cascade runs 25 steps on the small image, then 25 steps on the big one. The goal panel grows its image from 1/4 to 1/2 to full size at steps 10 and 18. In v2 the goal panel is a token grid drawn to scale: 16 tiles per side for steps 1 to 10, then one edge slide per step that follows the SPEED frontier, up to 64 tiles per side at step 28. Each tile keeps one fixed noise value, so the noise does not shimmer while the grid grows. The noise std is 0.33, so the house shows through at about the same time as in v1 (3 to 3.4 s into the beat). The question "Can we do progressive generation…" stays an HTML fragment on the third click.

### S02_SpdWhen

The plot shows image power (a power law), the noise level, the frontier and the band that each grid holds. The token grid is the SPEED corgi with noise equal to t. The 50-step bar fills by grid colour. Click 1 runs steps 1 to 10 and grows the grid at t = 0.93. Click 2 runs steps 11 to 18 and grows at t = 0.85. Click 3 runs steps 19 to 50. In v2 the grid has 8, 16 and 32 tiles per side (v1: 4, 8, 16), and each switch is an edge slide. The numbers are the same as `js/x_spd.js`: FLUX.1-dev, 50 steps, shift 1.15, latent fit A = 203.615 and β = 1.9155, δ = 0.01.

### S03_LotPipe

One LoT denoising step on the girl-and-corgi layout (1,546 of 4,096 tokens). The clicks show the mask, then the projection, the DiT, the per-size heads and the loop. For the projection, a copy of x_t slides right and merges per region. In the loop section, x_t gets a little cleaner. In v2 the projection is a merge in place, and the flow tiles grow in from their centres at full opacity (v1 faded them in).

### S04_Cost

A grid of 256 blue tokens splits into 1,024 tokens. The cost bar grows from 25% to 100%. The question stays an HTML fragment. In v2 the split is an edge slide.

### S05_LotBudget

This scene uses the data of the deck's budget slider (`~/slides/data/budget.js`). It shows two mask scenes, a car and a domed building, at 4,096, 3,328, 2,560, 1,792 and 1,024 tokens. Their layouts nest from one budget to the next, so token groups merge in place. The texture-variance scenes do not nest, so they are not used. In v2 each budget step is a merge in place. At the scene switch, the car layout at 1,024 tokens splits into the full grid of the building (v1 faded one token field over the other).

### Roadmap strip (roadmap_strip_v2.py)

The strip shows eight steps from noise to image as 64 x 64-cell grids of the girl-and-corgi image. Each clip starts on the uniform strip and morphs into one mode of `js/anims.js` (roadmap `apply()`). The modes are uniform, steps, cheap, merge, freq, sfs, fov, lot and all. The two chain clips merge_to_freq and freq_to_fov start where the clip before them ends. The factors slide needs them for its "merge, freq, fov" clicks. Render size: 2840 x 320 (the strip shows at 1420 x 160 px). v2 keeps the v1 token counts per cell (64 atoms per side, uniform 32 x 32) and uses the v2 motion. Every clip starts on the uniform strip, and each chain clip starts on the exact last frame of the clip before it.

## Render and install

1. Run `python prep_assets.py` once. It copies the images and layouts into `data/`.
2. Run `./render.sh l animation_defense_tokens_v2.py` for a 480p check of the S* scenes. Run `./render.sh s animation_defense_tokens_v2.py` for the 1080p60 sections (about 3 min on the pod).
3. Run `scratch/render_strip_v2.sh` to render every strip clip in parallel (about 1.5 min). One clip: `manim -qh -r 2840,320 --media_dir media/R_All_v2 roadmap_strip_v2.py R_All` (env `anim`, `CAPTIONS=0`).
4. Run `python install_clips_v2.py`. It copies every v2 clip to `~/slides/assets/clips/defense_tokens/` with faststart and writes `cues.json`. The deck filenames are the same as in v1. `install_clips.py` installs the v1 renders.

## Reused clips (no new render)

- fov-vision: `fov/S02_Vision_0000+0001` and `0002+0003` joined with ffmpeg into `fov_vision_00_gaze.mp4` and `fov_vision_01_blur.mp4`.
- spd-noise: `spd/S03_Noise_0000` as is, then `0001+0002` and `0003+0004` joined into `spd_noise_01_add_noise.mp4` and `spd_noise_02_sweep.mp4`.

## Open items

- The deck overrides are in `~/slides/decks/defense/<slide-id>.html`. The preview deck is `decks/defense_tokens.deck`. Brian has not reviewed the clips yet.

## Version history

- v2 (2026-12-22): every token grid uses `tokfield_v2.py`, because Brian said the v1 morphs looked janky (merging tokens overlapped and looked stacked and see-through). Same beats, timing, layout and filenames. Brian's choices: S01 goal grid 64 per side, S02 keeps 3 stages with an edge slide at each switch, strip keeps the v1 token counts, no outlines on colour tiles. Installed in the deck on 2026-12-22. Same day, second pass: Brian said the gaps between coarse tokens were far too big, so every clip now uses one constant gap for every token size (see the rules above). All clips were rendered again and installed again.
- v1 (2026-12-22): first version of S01 to S05 and the roadmap strip. Fixes made before the first review stay in v1: fitted panel heads in S01, a ramp on the opacity of model 2 in S01, and transparent unused pool items in `tokfield.py`. Make the next change in `_v3.py`.
