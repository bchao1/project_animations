# Defense intro clips: storyboard

Current version: `animation_defense_intro_v1.py` (2026-12-22).

These four clips replace two JavaScript token-grid animations in the PhD defense deck (`~/slides`, `decks/defense.deck`). The slides are `decks/defense/title.html` and `decks/defense/structure.html`. Brian said that the JS versions were not smooth.

## The one idea

Tokens follow structure. A diffusion model can spend fewer tokens where the image, the viewer or the input does not need detail.

## Look

The clips use the house token look of the SPEED, Foveated Diffusion and Level-of-Token (LoT) clips:

- Each token is a rounded square in the mean colour of the image under it.
- One constant gap for every token size, so the edges of 1x, 2x, 4x and 8x tokens line up.
- A thin outline in the extent colour: blue `#448AFF` for the finest token, then green `#00C853`, `#1B7F3B`, `#0E5A2A`.
- A merge moves the children into the parent. A split grows the children out of the parent. Outlines fade while a token moves, so overlapping outlines do not draw hatching.
- Token counts are amber and name the total. The gaze is a red dot with a dashed white circle, as in the Foveated clips.

## How the loop works

`tokfield.py` computes every frame from the time `t` alone. Each clip ends in the state that it starts in, so frame `T` equals frame 0. The video holds frames 0 to `T - 1/60`, and the browser loop continues with frame 0. Manim caching is off in `render.sh`, because the play-call hash does not see code changes in the updater.

## Clips

| Scene | Size | Length | Image | Beats (seconds) |
|---|---|---|---|---|
| `T01_TitleLoop` | 1920 x 1080 | 16 s | Girl riding a corgi (LoT demo result) | 0 to 5.8: 16 noisy tokens split to 64, 256, 1,024 while the noise clears. Label "Spectral Progressive Diffusion · Spectral Tracing". 5.8 to 10.6: the periphery merges into 8-cell tokens around the gaze, then the gaze glides from the girl to the corgi. Label "Foveated Diffusion". 10.6 to 14.1: morph to the real LoT layout (1,546 tokens). Label "Level-of-Token Diffusion". 14.1 to 16: merge back to 16 noisy tokens. |
| `P01_CoarseToFine` | 960 x 1080 | 8 s | SPEED corgi | 16, 64, 256, then 1,024 of 1,024 tokens while the noise clears. Hold. Merge back while the noise returns. |
| `P02_Fovea` | 960 x 1080 | 10 s | Camel and pyramid (Foveated Diffusion full-resolution output) | 1-cell tokens inside the fovea (radius 11 cells), 4-cell tokens outside. The gaze runs a closed loop: pyramid, camel head, saddle. About 600 of 4,096 tokens. |
| `P03_Control` | 960 x 1080 | 9 s | Girl riding a corgi | 0 to 1: 4,096 tokens. 1 to 1.6: the painted detail map (the control signal) fades in. 2.2 to 3.9: the far tokens merge first, down to the real LoT layout, 1,546 of 4,096. 4.1 to 4.7: the map fades out. 7.2 to 8.4: split back. |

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

`./render.sh h` writes PNG frames to local `/tmp` and encodes them with x264 at crf 14. The manim default (crf 23) made the keyframe at the loop point sharper than the frames before it. The script also writes the poster frame `<scene>.jpg` (frame 0) next to each clip. Then run `python3 build.py` in `~/slides`.

## Version history

- v1 (2026-12-22): first version.
