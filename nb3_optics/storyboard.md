# NB3 optics thread clips: storyboard (v1 approved by Brian 2026-12-09; current script x_clips_v12.py, final 2026-12-09 12:05 PM PT)

## Current state (2026-12-09 11:40 AM PT; earlier notes said 6:40 and 6:50 PM PT, which were UTC mistakes for about 10:40 and 10:50 AM PT)

- Script: `x_clips_v12.py` (manim, house style; v10 to v12 from Brian's editor comments, see the docstring; v12 = original 2 px normals in T and D), six scenes T_Teaser, A_Lens, B_Aperture, C_Focus, D_Geometry, E_Refocus.
  Data: `precompute.py` (T2 + T3 = teaser, B2, D2, E2 = v10+ data) writes `/home/bchao/bulk/wd/nb3_optics/anim/data/<clip>/` (not in git).
- Render: `SCRIPT=x_clips_v12.py ./render_clips.sh l` (480p15 check) or `h` (1080p60, copied to `clips/<Scene>.mp4`).
  QA sheets: `QA_GLOB="*.mp4" python qa_sheets.py media/videos/x_clips_v8/1080p60 scratch/qa_v8_1080 1`.
- 1080p60 finals in `clips/`, sheets checked 2026-12-09:

| Clip | Post | Length | Size | Frame |
|---|---|---|---|---|
| T_Teaser | 1 | 20.2 s | 8.0 MB | 1440x1080 (4:3) |
| A_Lens | 2 | 12.8 s | 3.3 MB | 1920x1080 |
| B_Aperture | 3 | 11.4 s | 2.3 MB | 1920x1080 |
| C_Focus | 4 | 11.2 s | 2.0 MB | 1920x1080 |
| D_Geometry | 5 | 17.7 s | 15.2 MB (editor copy crf 22, 14.4 MB) | 1920x1080 |
| E_Refocus | 6 | 20.7 s | 3.7 MB | 1920x1080 |

- Thread editor: https://claude.ai/artifact/YA4cNgk5kh2WiYF1hZP9pt (source
  `~/wavelet-diffusion/experiments/nb3_optics/social/editor/`). After a clip changes, copy it to that `editor/clips/` and
  republish the page with the clip in `files`.
- Versions: v1 numpy teaser (superseded); v2 all six in manim; v3 E argument order fix, T/C/E checked; v4 to v7 D slider tags
  (corners, bottom right, hide when covered, ride the divider); v8 D tags at 24 pt so one always fits; v9 teaser (Brian 2026-12-09): zigzag slider photo -> depth map -> normals from depth -> normal map, back and forth between the two normal maps, then refocus turning both knobs (1.5 m f/16 -> f/1.4, rack to 40 m, f/1.4 -> f/16, rack to 4 m opening to f/1.7); v10 (Brian's editor comments): theoretical/generated words, teaser back and forth at each focus then both knobs to 4 m f/2.8, normals at 8 px smoothing, A box tags, B 2x2 with FLUX.2 [klein] and band outlines, D lens count dropped, E ends with a focus sweep; v11 B legend moved. Souk depth-vs-normal median angle 23 deg (T2 meta, not shown in the clip; post 5 uses the hall's 14 deg). Black specks in the souk depth normals are pixels with no valid depth (open sky through the reed ceiling). Each script's
  docstring lists its changes.
- The table below is the approved v1 plan. Where it differs from the clips (T is manim now, lengths, numbers), the clips win.

## Approved plan (v1)

Status: clips A-E approved; clip T (teaser) added 2026-12-09 at Brian's request and rendered as v1. Thread text and numbers: `~/wavelet-diffusion/experiments/nb3_optics/social/thread_plan.md`.
Data (NB3 images, depth and normal maps, analysis): `/home/bchao/bulk/wd/nb3_optics/`. **This repo is public: do not commit
NB3 images or data here, and ask Brian before pushing anything in this folder.**

Takeaway of the series: Nano Banana 3 draws the scene well but ignores the camera (lens, aperture); its depth map is good
enough to put the camera back (a real focal stack from one image).

Style: X-thread clip rules (`project-animations/references/clips.md`): 16:9 1920x1080, black, CMU Serif, 10 to 20 s, no
captions or provenance text, only panel labels and counts. Amber = what the prompt asked; purple = what NB3 drew or what
we measure. Closest siblings: `fisheye_rectification/animation_fisheye_v3.py` (real lens maths on images, pixel-array
updaters) and `spectral_frontier_sampling/social/` (thread clips).

| Clip | Post | Length | Visual | Labels / counts (source) |
|---|---|---|---|---|
| T teaser | 1 | 10.5 s | Full frame 4:3 (1440x1080, 60 fps). 0-5 s: the souk photo; three dividers sweep right to left and reveal NB3's normal map, its depth map (inverse depth, magma), then the photo refocused at 1.5 m. 5-10.5 s: focus pull 1.5 m -> 40 m -> 4 m at f/1.7 from NB3 depth. First frame: photo | normals at 62%. Not manim: `precompute_teaser.py` (numpy + PIL labels in CMU Serif, ffmpeg). Output `/home/bchao/bulk/wd/nb3_optics/anim/teaser_v1.mp4` + `_sheet.jpg`. | "image", "normals", "depth", "focus 4.0 m · f/1.7" (camera of the prompt: GFX100 II, 80 mm, 43.8 mm sensor) |
| A lens | 2 | 15 s | Left: the 23 mm NB3 image; an amber frame shrinks to the box each lens should see (23, 35, 55, 80, 150 mm), and the box content zooms to fill a copy of the panel. Right: NB3's own image at that focal length, crossfading in step. Both panels change in sync. | "asked: 150 mm" / "drawn"; amber "zoom asked 6.5x", purple "zoom drawn 1.1x" (`fov.json`, fair rerun pending) |
| B aperture | 3 | 15 s | Left: NB3 at f/11, f/4, f/1.7 (focus 4 m), crossfading. Right: the same NB3 image blurred by the thin-lens law from NB3's own depth, at the same f-number. The right panel blurs, the left does not. | "NB3 at f/1.7" / "thin lens at f/1.7"; purple "edge blur 0.6 px" vs amber "13 px at 15 m" (`coc.json`) |
| C focus | 4 | 15 s | One plot: edge blur vs depth (log axes). The amber thin-lens V moves its tip to the prompted focus (1.5, 4, 15 m); the purple NB3 curve and its sharpest point update in step. | "focus asked 1.5 m / sharpest drawn 1.6 m" etc. (`coc.json`) |
| D geometry | 5 | 18 s | The palazzo image, then a vertical slider wipes between "normals from depth slope" and "NB3 normal map"; then the angle map; then a slow orbit of the point cloud from NB3 depth, coloured by the image. | purple "median 14 deg"; amber "focal length 28 mm asked, 32.5 mm implied" (`palazzo_s0_slope.json`) |
| E how refocus works | 6 | 15 s | Mechanism, not the teaser footage again (different image: palazzo or f1.7_z4_s1): the depth map slices into log-spaced layers that fan out in 3D; each layer's disk kernel grows with distance from the focus plane; the layers stack back to front into the refocused photo. | "focus 4.0 m", "f/1.7" (computed live) |

Build plan after approval: `precompute_*.py` writes frames (thin-lens renders, point-cloud orbit, slider) to
`/home/bchao/bulk/wd/nb3_optics/anim/`; manim scenes composite them with labels; `render.sh l` then `h`; qa sheets checked.
