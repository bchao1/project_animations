# Token-efficient generation teaser: storyboard

This file is the ground truth for the clip. It is an 8 s summary teaser of four papers that cut the number of tokens a diffusion model processes. Ten style variants share the same beats, text, and demos. Brian picks one on the picker site.

## Brief (Brian, 2026-12-16)

```
Folder name:   token_efficient
Theme:         token-efficient generation
Length:        8 s (brief: 5 to 10 s), 1536 x 1024 (3:2), 60 fps, exactly 480 frames
Style variants: 10
Title:         Arial Bold 56 px, cardinal red #8C1515, on an off-white #F8F8F4 header
Paper labels:  Arial Regular 28 px, white #FFFFFF, soft dark shadow, at the bottom of each panel
Dividers:      diagonal, 10 px wide, off-white #F8F8F4
```

The font is Liberation Sans. It has the same letter widths as Arial, so the layout is the same. The pod has no Arial, and the build of the Microsoft font extractor (cabextract) was blocked. To use real Arial, put `Arial.ttf` and `Arial Bold.ttf` in `fonts/`. `te_common.font_path` uses them first.

## Exact on-screen text

Title: `Token-Efficient Generation`

Paper labels, in play order:

1. `Foveated Diffusion`
2. `Level-of-Token Diffusion`
3. `Spectral Progressive Diffusion`
4. `Spectral Tracing`

The labels carry no venue. Foveated, LoT, and Spectral Tracing are under review. When a panel is too narrow, its label wraps to two lines.

## Logic

The four papers come from the `cost = steps x cost per token x tokens per step` roadmap in `~/slides/build.py` (`ROADMAP_ROWS`). All four cut tokens per step:

| Paper | How it cuts tokens | Demo in the clip |
|---|---|---|
| Foveated Diffusion | Fewer tokens in space, away from the gaze | Generated cheetah video (ours) with the fovea circle. The crop follows the tracked circle. |
| Level-of-Token Diffusion | Fewer tokens in space, where detail is low | Generated night-street video (ours) with its level-of-token layout drawn on top |
| Spectral Progressive Diffusion | Fewer tokens over time: fixed 1/4, 1/2, 1 stages | FLUX.1-dev 1024 px x0-hat per step. Three samples jump size together. |
| Spectral Tracing | Fewer tokens over time, per image | FLUX.2 klein 2048 px x0-hat per step. Torii, astronaut dunes, and mountain lake grow on their own schedules. |

For SPEED and Spectral Tracing, the picture grows with the latent. The dashed square marks the full size. The token grid keeps a fixed cell size, so the picture grows with the token count. When its cells are smaller than about 3 px, the grid fades out.

SPEED reaches full size near step 8 of 50. The clip slows the early steps in display time (warp exponent 2.2 for SPEED, 1.25 for Spectral Tracing) so that the small stages are visible. Display time is not compute time.

SPEED and Spectral Tracing panels show their final images until their slot starts. Then they regrow (1.35 s growth, 0.6 s hold). A panel that is narrower than 0.29 of its height shows the image edge to edge instead of a small square.

## Sources

| Key | Source | Window |
|---|---|---|
| fov | `~/slides/assets/fov/s35_video_cheetah_ours.mp4` (project page), 1280x736, 15 fps, 5.4 s | Starts at 0.4 s, ping-pong loop |
| lot | `~/slides/assets/lot/web/base110_ours.mp4` and `base110_layout_cue.mp4` (supp. site), 1280x720, 15 fps | Starts at 0.6 s, ping-pong loop |
| spd | `~/bulk/spd_race/out/{lighthouse,canyon,buddha}_speed_haar/` (race_gen.py, FLUX.1-dev, SPEED-3, seed 10) | 50 steps, `res_px` per step |
| st | `~/project_animations/spectral_frontier_sampling/data/capture_v3/{12,35,50}/` (release sampler) | 50 steps, latent side per step |

`scratch/prep_assets.py` copies all of them into `data/`. It also tracks the fovea circle and extracts the LoT layout lines.

## Beats

Slots are equal. Transitions take 0.4 to 0.55 s. Every style starts with the title sliding in over 0.5 s.

| NN | Style | Beats |
|---|---|---|
| 01 | slash quad | 0.1 to 0.6 s: four slanted columns rise in. From 0.8 s: a spotlight walks the columns, 1.8 s each. Dimmed columns at 50 %. |
| 02 | slash wipe | One paper fills the frame per 1.75 s slot. A diagonal off-white divider wipes right to left at 1.75, 3.5, 5.25 s. At 7.0 s the wipe shows all four columns. |
| 03 | pairs | One diagonal divider, two panels. 0 to 3.85 s: Foveated and LoT. 3.85 to 4.3 s: vertical push. Then SPEED and Spectral Tracing. Centered title. |
| 04 | accordion | Four columns. From 0.7 s each paper widens to about half the frame for 1.7 s. The others narrow and dim. Back to equal columns at 7.5 s. |
| 05 | hero + strip | Large panel on the left, three thumbnails on the right. Every 2 s the next paper wipes into the large panel and the thumbnails crossfade. |
| 06 | build-up | One paper at 0 s. A new column slides in at 2, 4, and 6 s. Four columns from 6.5 s. |
| 07 | slanted 2x2 | Tilted cross of dividers. Panels appear one by one, then a spotlight with a 7 % push-in walks the four papers. Centered title. |
| 08 | venetian slashes | One paper fills the frame per 2 s. Each change runs as six diagonal stripes that flip one after another. |
| 09 | filmstrip | Opens as four columns. At 0.7 s the strip widens so that Foveated fills the frame. It pans to the next paper at 2.4, 4.05, 5.7 s and folds back to four columns at 7.25 s. |
| 10 | card stack | Each paper slides in as a slanted card every 1.8 s. Earlier papers stay as 92 px slivers. At 7.15 s the stack fans out into four equal columns. |

## Render and review

1. Run `python scratch/prep_assets.py` (anim env) once on a new machine.
2. Run `./render_styles.sh l` for 768x512 30 fps previews. Make sheets with `scratch/qa.sh <video> <out.jpg>`.
3. Run `./render_styles.sh h` for the finals in `media/final/TokenEfficient_sNN_<style>_1024p60.mp4`.
4. Run `python scratch/build_site.py`, then serve `site/` (see `CLAUDE.md`).

## Status

- 2026-12-16: v1 of all ten styles rendered at 1024p60, 480 frames each. The 480p sheets were checked. The picker site was served on a Cloudflare tunnel. Open step: Brian picks a style.
- 2026-12-16: the picker is an Artifact at https://claude.ai/artifact/3hs4ge11TPfUZangT6mJ8D (source `artifact/index.html`, posters in `artifact/posters/`). The videos go up in two publishes (01 to 06, then 07 to 10), because one publish holds at most 64 MB.
- Not used: posts by Gordon Wetzstein on X. The slide assets covered every paper.
