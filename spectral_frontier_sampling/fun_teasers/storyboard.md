# Spectral Tracing fun teasers: 10 styles (2026-12-06)

Brian asked for fun, illustrative teaser videos for the X launch, in the spirit of the LoT sandbox clips
(`../../lot_diffusion_sandbox`: arcade, F1, Lego, ...). They show the method, not the technical breakdown. Each style
must come from an idea of this paper, not a random theme.

## Shared rules
- 20 s each, 1920 x 1080, 60 fps, synthesized sound (numpy), faststart. No manim: numpy + PIL (+ cv2) frames piped
  to ffmpeg via `common.encode` / `common.cli`. Render: `python <style>/render_<style>_v1.py l|h|still t ...`.
  Env: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`. Finals: `<style>/media/final/ST_<style>_v1_1080p60.mp4`.
- Every number comes from `common.py` (real runs). No invented numbers. Seconds on screen only from measured runs
  (full res 70.5 s, ours 13.2 s on the climber; per-prompt `PROMPTS[idx]['t_ours'/'t_full']`). SPEED-3 is shown as
  compute share (34.7%) or schedule, never as measured seconds.
- Images are real model output: x0-hat per step (`x0`), the climber's real noisy x_t (`xt`), finals (`final`).
  Grids are real schedules (`OURS`, `SPEED3`); token counts name the total ("N of 16,384 tokens").
- Speedups only after the moment that earns them. First frame already looks good (poster frame).
- Name on screen: "Spectral Tracing". Ours = amber `#FFCA28` where the style allows; speedups purple `#E040FB`
  where the style allows (a style may restyle these, but keep one colour per meaning).
- Original designs only: no real brands, logos, shows, game characters or album art.
- Fonts in `fonts/` (OFL). Never overwrite a version shown to Brian: fix rounds are `_v2.py`.

## The method in one line (what every clip must get across)
Low frequencies come out of the noise first, high ones last. Spectral Tracing watches where this sample's detail
has emerged (the spectral frontier) and grows the latent grid in small steps right behind it, so it never pays for
tokens that are still noise. Fixed 2x stages (SPEED) jump a whole octave early; full res pays 16,384 tokens from step 1.

## The 10 styles

| # | Folder | Style | Paper idea it plays on | Prompt | End numbers |
|---|---|---|---|---|---|
| 1 | `dj_drop` | Neon DJ booth / club VJ screen | Frontier = a low-pass filter opening: the track comes out of hiss bass first, hats last, and the LOW-PASS knob (grid n/2) turns in 11 small notches right behind it. The drop = full size. | climber 14 (real x_t) | 5.3x faster, 13.2 s vs 70.5 s |
| 2 | `sonar` | Submarine sonar scope, green phosphor | The 2D spectrum is radial: frequency rings echo back as they rise above the noise; the range circle (n/2) widens just past the last echo. Periscope shows the jellyfish on its token grid. | jellyfish 54 | 7.4x |
| 3 | `weather` | TV weather broadcast | The spectrogram is a temperature map (blue = cold noise, red = warm signal) and the frontier is literally a weather front. Our coverage line tracks it; the fixed 2x rule's line does not. Then a 7-city forecast: each image gets its own front and its own speedup. | 14 + all 7 | 2.9x to 7.7x per image |
| 4 | `csi_enhance` | Crime-lab "ENHANCE!" | The enhance meme, made honest: the lab refuses to enhance while the detail is still noise ("NOT YET: NOISE"), and enhances 10 times exactly when the frontier says so, until the gate's sign is readable. | Kyoto torii 12 | 3.8x, 18.6 s vs 70.6 s |
| 5 | `platformer` | Original 8-bit platformer "SPECTRAL TRACER" | Paper Fig. 2 as a level: the level's height is compute per step; the hero climbs the frontier in small steps; the fixed 2x rival leaps into the noise zone early and spends coins on noise. Coins = compute. | climber 14 | 17.2% vs 34.7% vs 100% compute |
| 6 | `ink` | Sumi-e ink painting on rice paper | Coarse-to-fine: broad wash first, fine brush last. The brush rack switches to a finer brush, and the paper unrolls a little wider, at each of the real growth steps. Red seal stamp at the end. | mountain lake 50 | 5.6x |
| 7 | `matryoshka` | Folk-art nesting dolls | The schedule as dolls: 12 dolls (64, 66, ..., 256), each a little bigger, each painted with x0-hat at that size; vs 3 dolls of the fixed 2x stages with big empty gaps. | astronaut in dunes 35 | 7.7x |
| 8 | `speed_climb` | Sports broadcast: speed-climbing final | Per-step cost grows with tokens. Each climber carries a backpack of tokens up a 50-hold wall (one hold = one step): full res carries 16,384 from hold 1; Spectral Tracing picks up tokens only as detail emerges. Real step times. | climber 14 | 13.2 s vs 70.5 s |
| 9 | `orchestra` | Concert stage seen from above, warm gold | A semicircle stage whose rows are frequency rings (row r has ~r seats, so seats up to row R = tokens). Musicians wake row by row from the bass; full res pays every seat from bar 1 (83% of its pay to sleeping players); we add rows just behind the waking edge. The sound: the piece enters bass first. | climber 14 | 83% vs our share |
| 10 | `crt_tv` | 1970s CRT TV with rabbit ears | Scan lines = latent rows. The set starts on snow (the real x_t noise), and the line count clicks 64 -> 74 -> ... -> 256 only when the picture has detail for more lines. The full-res set burns 256 lines of snow from the start. | climber 14 (real x_t) | 5.3x |

## Status (2026-12-06)

All ten v1 clips are rendered (20.0 s, 1080p60, AAC sound). Masters: `<style>/media/final/ST_<style>_v1_1080p60.mp4`.
Each folder has a `CLAUDE.md` with the timeline, the numbers and their sources. Side-by-side sheet:
`style_compare/fun_teasers_v1_sheet.jpg` (one frame per style), list of finals: `style_compare/finals.txt`.

In the thread editor (Clip library) as F1_DJDrop, F2_Sonar, F3_Weather, F4_Enhance, F5_Platformer, F6_Ink, F7_Dolls,
F8_SpeedClimb, F9_Orchestra, F10_CRT (`../social/clips/F*.mp4`). The editor holds at most 256 MiB per version, so
F1, F2, F4, F5 and F10 are re-encoded for the page at 3.5 Mb/s (still 1080p60 with sound). Post from the masters.

Known, shared by several clips: on the last growth steps the frontier (computed from the FINAL image's power) runs a
little ahead of our grid edge (climber steps 41 to 46, jellyfish 38 to 47). That is the real run: the rule tests
residual power, not total power. The clips draw it as it is.

Open review points (Claude, before Brian's feedback): orchestra poster frame is all grey sleeping chairs; CRT TV is
snow on both sets for the first ~9 s (real x_t); ink scroll is small from 3 to 7 s (drawn to scale); CSI terminal text
is small for a phone.

## Vague teaser post (Brian, 2026-12-06)

For a teaser post on the day before the launch, Brian picked the dolls and asked for a new cut with no text, no method
name, no 2x comparison and no numbers: cute, mysterious, elevated 3D, keep the row of dolls and the tune. This is
`matryoshka/v2_3d/` (Blender Cycles, 18 s). Details and commands: `matryoshka/CLAUDE.md`. Master:
`matryoshka/media/final/ST_matryoshka_v2_3d_1080p60.mp4`.

Brian then judged F1 to F10 not good and had them removed from the editor (masters stay here). The dolls v3 3D cut
(`matryoshka/media/final/ST_matryoshka_v3_3d_1080p60.mp4`) is the current vague post. Ten more vague posts in the same
spirit are in `vague/` (shared brief `vague/BRIEF.md`).

Versions: v1 (2026-12-06) first build of all ten. Dolls v2 3D, then v3 (music on the beat, real ending), 2026-12-06.
