# stacking_cups: the baby toy (idx 14, cut c1)

Source: section C of [../STORYBOARDS_2.md](../STORYBOARDS_2.md). Shared rules: [../BRIEF.md](../BRIEF.md).

Soft pastel stacking cups on a sunny play mat. Each new cup flips over in the air and lands upside down over the old
one, so the bigger cup keeps the smaller one inside. At the end the cups pop out and stack into a tower: the tower is
the schedule. No text, no numbers.

## Real data

- Schedule: `OURS[14]` (climber on a ridge) from `../../common.py`. Its distinct latent sides are 64 74 78 84 92 102
  110 132 156 180 214 256, so there are 12 cups and 11 growths.
- Cup k is `SIZES[k] / 64` units tall, and its radius scales the same way (smallest cup = 1 unit tall).
- The sticker on cup k shows the real x0-hat `x0(14, s_k)` as a mosaic of (n/2)^2 tokens with a faint grid. s_k is the
  step where that size starts: 20 35 36 37 38 41 42 43 44 45 46. The smallest cup runs steps 0 to 19 in the intro and
  keeps step 19. Its first 1.4 s blend in the real noisy state `xt(0)` of the same run, so the sticker comes out of
  noise. The biggest cup shows `final(14)` after the reveal (no grid).

## Timeline (120 bpm, beat 0.5 s, eighth 0.25 s)

| Time (s) | Picture | Sound |
|---|---|---|
| 0 to 6.0 | The tiny lilac cup alone on the mat in morning sun. Its sticker clears from noise (0 to 1.4 s), then runs steps 0 to 19. It rocks onto its rim and back on 1, 2, 3, 4 and 5 s, and blinks at 3.5 s. | A noise swell clears with the sticker. Music box, one note per beat. A small tick as it rocks back. A blip on the blink. Pickup eighths G, B at 5.5 and 5.75. |
| 6.0 to 11.0 | 11 growths, one per beat. Each flight starts on the beat before: the next cup tumbles in from the side (alternating right and left), flips over and drops over the old cup. It lands on the beat with a small squash. The old cup is hidden once covered. The camera follows the size with a 0.45 s lag. The dust stays fixed in the world. | The tune starts on the downbeat (marimba + plucked string, bass on every other beat). An air swell rises into each landing, and a plastic tock lands on the beat, lower as the cups grow. |
| 11.0 to 13.5 | The biggest cup spins once with a little hop (11.5 to 12.5). Its sticker turns into the final picture at 12.0 while its back faces us. It blinks at 13.0. | A whoosh for the spin, a tock as it lands, a bell sparkle at 12.0, a blip at 13.0. The phrase ends on G at 13.5. |
| 13.5 to 17.0 | The ladder as a tower. The big cup hops from the nest to the tower spot (lands 14.0). Then one cup lifts per eighth (14.0 to 16.5), biggest first, twirls up and lands on top of the tower two eighths later (14.5 to 17.0). The camera pulls back to the whole tower. | A pop on each lift, a tock and a bell on each landing: a rising C major run C5 to F6. Chords C, F, C, F on the beats. |
| 17.5 to 18.25 | The tower sways once, tipping on the base rim. | A wobbly boing, a G chord, then G and B eighths. |
| 18.5 | The last big moment. A squash wave runs up the tower. The tiny top cup hops and winks. | The tune resolves on C with a strum and a bell chord. |
| 18.5 to 20.5 | Rest on the tower in sunlight with a slow push-in. Cosine fade from 19.5 s. | 2 s of ring-out and a cosine fade. |

## Files

- `timeline.py`: the times above, the sizes, the cup shape and the tower heights.
- `make_textures.py`: the 40 cup textures in `data/tex/` (env anim, about 6 s).
- `scene.py`: the Blender scene, the per-frame animation and the render.
- `audio.py`: the sound in numpy. `render_job.sh`: the GPU batch render. `encode.sh`: frames and sound to the mp4.
- `scratch/check.py`: checks every frame for cups that pass through each other or the floor, and for framing.

## Status

- c1 (2026-12-07): rendered and encoded to `media/final/ST_stacking_cups_c1_1080p60.mp4`. See `CLAUDE.md`.
