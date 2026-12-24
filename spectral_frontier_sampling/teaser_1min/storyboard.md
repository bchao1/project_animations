# Spectral Tracing: 1-minute teaser

**Current version: v3.** The final video is `media/final/SpectralTracing_1min_v3_1080p60.mp4` (64.0 s, 1920 × 1080, 60 fps).

The scripts are `animation_st_1min_v3.py` (manim: title card, end card, caption images), `build_1min_v3.py` (ffmpeg: cuts the clips) and `captions_v3.json`.

To render, run `./render.sh`. The script renders the manim scenes at 1080p60 and then runs the build script. It uses the `anim` conda environment.

## Takeaway

Full resolution spends most of its compute on frequencies that are still noise. Spectral Tracing grows each latent along its own spectral frontier. The result is 4.7× faster at 2K and 6.75× faster at 4K, with no training.

## Source clips

The teaser reuses the picked X launch clips in `../social/clips/`. These are the clips of the final main thread (`../social/x_posts_final.md`). The clips are manim renders in the house style, so the teaser matches the other teasers. The manim script adds only the title card, the end card and the captions.

## Layout rules

- Each clip is moved (and scaled down when needed) so that its content fits between y = 30 px and y = 965 px. The caption sits at y = −3.5 (about 1012 px).
- The content boxes were measured with `scratch/extent.py`.
- The house caption style: CMU Serif, size 28, one line, shown at once (no fade-in). Each caption stays up for at least len/16 + 0.8 s.
- Each clip segment fades in and out over 0.3 s through black.

## Beats (v3, 64.0 s)

| Segment | Clip and cut | Speed | Length | Captions (output seconds in the segment) |
|---|---|---|---|---|
| Title | manim `T0_Title`: "Spectral Tracing for Fast Diffusion" (56, bold) and the subtitle (28, grey) | 1 | 3.5 s | none |
| Hook | `M0_RaceWall` 1.8 to 15.58 s (6 images: full resolution vs ours on one clock; 70.5 s vs 13.2 s) | 1.2× | 11.5 s | c1 0 to 4.6 s, c2 4.6 to 9.0 s. Then the clip's own "4.7× faster on average" label shows alone. |
| Spectrogram | `M2_Spectrogram` 0.5 to 20.6 s (spectrum, then the spectrogram fills, the frontier, smooth vs detailed) | 1.35× | 14.9 s | c3 0 to 6.8 s, c4 6.8 to 11.0 s, c5 11.0 s to the end |
| Waste | `M3_Waste` 9.5 to 17.2 s (full resolution, hatched waste, 83%) | 1× | 7.7 s | c6 0.3 s to the end |
| Trace | `M4_Trace` 1.3 to 19.5 s (keep-or-grow test, step by step) | 1.3× | 14.0 s | c7 0 to 7.0 s, c8 7.0 s to the end |
| Results | `M5_Results` 0.4 to 2.9 s (2K astronaut: ours 5.5×) and 8.6 to 12.9 s (4K rocket: the baselines break, ours 7.8×) | 1× | 6.8 s | c9 for the whole segment |
| End | manim `T9_End`: title, "4.7× faster at 2K · 6.75× at 4K · works on video · training-free" (yellow), arXiv 2612.12113 and the project URL, authors, Stanford University | 1 | 5.6 s | none |

## Captions (`captions_v3.json`)

- c1: Full resolution pays the same compute for every image.
- c2: Spectral Tracing grows each latent on its own schedule.
- c3: Diffusion builds an image coarse to fine, low frequencies first.
- c4: The spectral frontier splits clean signal from noise.
- c5: Every image has its own frontier.
- c6: Full resolution spends 83% of its compute on frequencies still buried in noise.
- c7: Each step, a closed-form test reads the spectrum: keep the latent, or grow it.
- c8: No training, no extra network calls, a couple of FFTs per step.
- c9: Beats TeaCache, Bottleneck and RALU at equal speed; clean at 4K.

## Numbers and their sources

All numbers come from the final X thread (`../social/x_posts_final.md`) and arXiv 2612.12113:

- 4.7× at 2K and 6.75× at 4K (FLUX.2 [klein])
- 83% of the compute spent on noise
- the 1.4× video speedup, shown as "works on video"
- the authors, from the arXiv `main.tex`

The clips print their own numbers.

## Version history

- v1 (2026-12-23): first cut, 64.0 s. The sheets showed three problems. c2 (two lines) covered the clip's "4.7× faster on average" label. c9 (two lines) covered the "2K / 4K" labels. The end-card author line was 1900 px wide.
- v2 (2026-12-23): c2 is shorter and ends before the 4.7× label. The authors and "Stanford University" are on two lines. c9 still wrapped to two lines.
- v3 (2026-12-23): c9 is shortened to one line. The sheets are clean.

## Open steps

- Brian has not reviewed the teaser yet.
