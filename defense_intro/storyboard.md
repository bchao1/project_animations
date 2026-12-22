# Defense intro clips: storyboard

Current version: `animation_defense_intro_v2.py` with the engine `tokfield_v2.py` (2026-12-22). The clips in the deck are v2.

These four clips replace two JavaScript token-grid animations in the PhD defense deck (`~/slides`, `decks/defense.deck`). The slides are `decks/defense/title.html` and `decks/defense/structure.html`. Brian said that the JS versions were not smooth.

## The one idea

Tokens follow structure. A diffusion model can spend fewer tokens where the image, the viewer or the input does not need detail.

## Look

v2 uses the token look of the Spectral Tracing (SFS) clips (reference: `../spectral_frontier_sampling/social/clips/M1G_AdaptiveGrid.mp4`):

- Each token is an opaque rounded square in the mean colour of the image under it. There are no outlines.
- Gaps are black and thin, with one constant gap in pixels for every token size (Brian, 2026-12-22): 0.4 cells (3.1 px) in T01 and 0.4 cells (5.6 px) in P01, the gap of their 32 x 32 grid. The 1-cell layouts (LoT, P02, P03) use 0.2 of the smallest token. During an edge slide, each tile gets the smaller of the constant gap and 0.2 of its width, so new tiles grow in from zero width with no black flash.
- Corner radius: 10 % of the token side, but at most 0.4 times the clip's constant gap, which is the radius of its fine tokens (Brian, 2026-12-22, as the defense_tokens clips). Coarse tokens have the same small corners as fine tokens, so no black diamonds show where four tokens meet. The cap is 1.25 px in T01, 2.2 px in P01 and 1.1 px in P02 and P03 at 1080p.
- No token ever overlaps another token, and no token is ever see-through. Every frame is a tiling of the field.
- A uniform grid change (16 to 64, 64 to 256, 256 to 1,024 tokens) uses the SFS edge slide. New rows and columns open as thin tiles and widen while the old edges slide to even spacing.
- A merge or split of a layout (fovea, LoT layout, merge back) works block by block. In a merge, the gaps between the children of a block close and each child grows to fill its own part of the block. The colour of each child is the mean over a window that grows from its own cell to the whole block. At the end the block is one token. A split is the same move backwards. Blocks start one after another, by distance from a focus point.
- The moving fovea merges or splits each block by itself when the edge of the fovea passes over it.
- Noise comes from one fixed noise field, with the same strength for every token size.
- Token counts are amber and name the total. The gaze is a red dot with a dashed white circle, as in the Foveated clips.

v1 (`animation_defense_intro_v1.py`, `tokfield.py`) moved each child into its parent. During a merge, the children overlapped and looked soft, stacked and see-through for about 1 s. Brian rejected this, so v2 replaces it.

## How the loop works

`tokfield_v2.py` (v1: `tokfield.py`) computes every frame from the time `t` alone. Each clip ends in the state that it starts in, so frame `T` equals frame 0. The video holds frames 0 to `T - 1/60`, and the browser loop continues with frame 0. Manim caching is off in `render.sh`, because the play-call hash does not see code changes in the updater.

## Clips

| Scene | Size | Length | Image | Beats (seconds) |
|---|---|---|---|---|
| `T01_TitleLoop` | 1920 x 1080 | 16 s | Girl riding a corgi (LoT demo result) | 0 to 5.8: 16 noisy tokens become 64, 256, then 1,024 tokens (edge slide) while the noise clears. Label "Spectral Progressive Diffusion · Spectral Tracing". 5.8 to 7.1: the periphery merges into 8-cell tokens around the gaze, far blocks first. 7.1 to 10.6: the gaze glides from the girl to the corgi, and blocks split or merge as the fovea passes. Label "Foveated Diffusion". 10.6 to 12.1: change to the real LoT layout (1,546 tokens). Label "Level-of-Token Diffusion". 14.1 to 15.2: merge back to 16 blocks while the noise returns. 15.1 to 15.6: the gap eases from the LoT gap (0.2 cells) to the constant gap (0.4 cells). |
| `P01_CoarseToFine` | 960 x 1080 | 8 s | SPEED corgi | 16, 64, 256, then 1,024 of 1,024 tokens (edge slide) while the noise clears. Hold. 6.9 to 7.7: the blocks merge back to 16 while the noise returns (as v1). |
| `P02_Fovea` | 960 x 1080 | 10 s | Camel and pyramid (Foveated Diffusion full-resolution output) | 1-cell tokens inside the fovea (radius 11 cells), 4-cell tokens outside. The gaze runs a closed loop: pyramid, camel head, saddle. Each block splits or merges as the edge of the fovea passes (ramp of 4 cells). The real count stays between 571 and 646 tokens, so the label says "about 600 of 4,096 tokens". |
| `P03_Control` | 960 x 1080 | 9 s | Girl riding a corgi | 0 to 1: 4,096 tokens. 1 to 1.6: the painted detail map (the control signal) fades in. 2.2 to 3.9: the far tokens merge first, down to the real LoT layout, 1,546 of 4,096. 4.1 to 4.7: the map fades out. 7.2 to 8.4: split back, near blocks first. |

The title clip has the grid and the project label in it, so the label is always in sync with the grid phase. The grid is 500 px wide at top 330 px and the label is centred at 887 px, where the master slide had them. The HTML title and name stay on the slide.

## Data

`prep_assets.py` copies the images into `data/` (not in git) and writes `data/corgi_layout.json` (the 64 x 64 LoT layout of the corgi demo, from `~/slides/data/corgi.js`). Sources:

- `corgi.png`: `spectral_progressive_diffusion/data/corgi_clean.png`
- `camel.jpg`: `~/slides/assets/fov/dist_base_full_6061.jpg`
- `girl_corgi.jpg`: `~/slides/assets/lot/agent/corgi_result.jpg`
- `girl_corgi_map.png`: `~/slides/assets/lot/agent/corgi_paint_map.png`, snapped to its four paint colours

## Render

```bash
cd ~/project_animations/defense_intro
./render.sh l      # quarter-size 15 fps preview, all scenes in parallel
./render.sh h      # 1080p 60 fps, faststart copies in media/final/ and ~/slides/assets/clips/defense_intro/
```

`./render.sh h` writes PNG frames to local `/tmp` and encodes them with x264 at crf 8, with one keyframe per clip and the same quality for every frame type (`CRF` and `X264P` change this). With crf 14 and the x264 defaults, the dense token grids pulsed at every 250th frame and at the loop point. The script also writes the poster frame `<scene>.jpg` (frame 0) next to each clip, and copies both into the deck folder. Then run `python3 build.py` in `~/slides`.

The v2 install of 2026-12-22 used these steps:

```bash
cd ~/project_animations/defense_intro
DECK=<scratch dir> CAPTIONS=0 ./render.sh h animation_defense_intro_v2.py T01_TitleLoop P01_CoarseToFine P02_Fovea P03_Control
# P02 is encoded with crf 4 (CRF=4 ./render.sh h ... P02_Fovea): at crf 8 its loop point was a little softer
D=~/slides/assets/clips/defense_intro
for S in T01_TitleLoop P01_CoarseToFine P02_Fovea P03_Control; do
  ffmpeg -y -i media/final/$S.mp4 -c copy -movflags +faststart $D/$S.mp4
  ffmpeg -y -i $D/$S.mp4 -frames:v 1 -q:v 2 $D/$S.jpg
done
```

Render time on the launcher CPU: about 100 s per clip, and all four in parallel take about 110 s.

## QA tools (scratch/, not in git)

- `python scratch/qa_v2_curve.py <Scene> <out>`: computes every raster frame without manim and plots the frame-difference curve. It reports spikes and the loop seam (frame `T` against frame 0, which must be 0).
- `python scratch/qa_v2_frames.py <Scene> <out.png> t0 t1 ...`: a sheet of raster frames at the given times.
- `python scratch/qa_v1v2.py v1.mp4 v2.mp4 <out.png> w:h:x:y t0 t1 ...`: v1 above v2 at the same times.
- `python scratch/qa_video_diff.py <clip.mp4> <out.png>`: the frame-difference curve of the encoded clip and the step from the last frame to the first.

## Version history

- v1 (2026-12-22): first version.
- v2 (2026-12-22): `animation_defense_intro_v2.py` and `tokfield_v2.py`. The engine is a copy of `../defense_tokens/tokfield_v2.py` with two additions: per-block progress for the moving fovea, and a token count. The clips use the SFS token look, with no overlapping or see-through tokens. Beats, timing, framing and labels are the same as v1. Changed parameters:
  - Noise comes from one fixed field.
  - Title fovea ramp: 6 cells while the gaze moves. At the start and end of the glide it is 0.5 and 1.9 cells, so the layout before and after the glide is crisp.
  - P02: fovea ramp 4 cells, count label "about 600 of 4,096 tokens".
  - P01 and T01 merge back by blocks.
  - Gap (second v2 render, 2026-12-22): one constant gap in pixels at every token size, not 0.2 of each tile. Brian found the gaps of the 16 coarse start tokens far too big. In an edge slide a tile's gap is min(constant gap, 0.2 x tile width). `tokfield_v2.py`: `raster_uniform` and `uniform_frame` take `gap_px`. P02 and P03 have no uniform grid change, so their frames did not change.
  - The raster's corner points are reset every frame. A float drift had moved the grid by 1 px at the loop point.
  - Corners (2026-12-22): every corner radius is capped at 0.4 x the clip's constant gap. `tokfield_v2.RMAX_PX` holds the cap, and `Loop.raster` sets it from the gap. A first try with the v1 cap (4 px) still showed black diamonds with 3 px gaps.
  - `render.sh`: crf 8, one keyframe per clip, ipratio = pbratio = 1.
