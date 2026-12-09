# sunflower: ring by ring (idx 14, cut c1)

Source: section 6 of [../STORYBOARDS.md](../STORYBOARDS.md). Shared rules: [../BRIEF.md](../BRIEF.md).

A sunflower head grows out ring by ring on the golden-angle spiral. The newest seeds at the rim are smaller and finer
than the coarse center. Nothing is on screen but the flower, a bee and the field.

## Real data

The schedule is `OURS[14]` (climber on a ridge) from `../../common.py`. Its distinct latent sides are 64 74 78 84 92
102 110 132 156 180 214 256, so the head grows 11 times. The head radius is the side divided by 64 (1.0 to 4.0 scene
units). Seed n sits at radius `C * sqrt(n + 0.5)` and angle `n * 137.508` degrees. So the seed count at a stage is
proportional to the side squared: 120, 160, 178, 207, 248, 305, 354, 510, 713, 949, 1342, 1920.

## Timeline (120 bpm, beat 0.5 s, eighth 0.25 s)

| Time (s) | Picture | Sound |
|---|---|---|
| 0 to 6.0 | The tiny green bud alone at dusk. Bracts curl around it. The bee drifts in at 0.6 s, hovers left, above and right of the bud, and leaves at 6.3 s. Dew beads glint at 1.5, 2.5, 3.5 and 4.5 s. | Drone and a music box, one note per beat. A glass ting on each glint. A soft buzz that pans with the bee. A pickup triplet at 5.5 s. |
| 6.0 to 11.0 | 11 growths, one per beat (6.0 + 0.5 j). In the last 0.22 s before each beat, a new ring of seeds ripples out at the rim. Each seed pops in with a small overshoot and a warm glint, and a ring of sparkles marks the rim. The camera follows the size with a 0.45 s lag. The bracts open back as the head grows. | The plucked tune starts on the downbeat at 6.0 s. A shaker swell leads into each beat, and a seed pop sits on the beat. The pop is a little lower each time. |
| 11.0 to 13.5 | Reveal. 42 petals swing out from behind the head in a wave around the rim (11.5 to 12.5 s). The bee comes back at 11.6 s and lands on the face on the beat at 13.0 s. The head nods. | A harp run up on sixteenths from 11.5 s. The buzz comes back. A boop on the landing. The phrase ends on D (half cadence) at 13.5 s. |
| 13.5 to 17.5 | The ladder. The camera turns face-on (13.5 to 14.5 s). The 12 stages light up from the center out, one per eighth (14.5 to 17.25 s). Each stage flashes gold, then keeps a soft glow. | A soft whoosh. One bell per stage on the eighths, a rising G major run. The closing phrase starts at 14.0 s. |
| 17.5 to 18.5 | The camera pulls back to the whole flower against the sunset and the field. | A and F# eighths lead into the tonic. |
| 18.5 | The last big moment. The face flashes gold once, a pollen puff rises, the petals flutter and the bee flaps its wings. | The tune resolves on G with a strum and a bell chord. |
| 18.5 to 20.5 | Rest on the full flower with a slow push-in. Cosine fade from 19.5 s. | 2 s of ring-out and a cosine fade. |

## Files

- `timeline.py`: the times above and the seed counts.
- `scene.py`: the Blender scene, the per-frame animation and the render.
- `audio.py`: the sound in numpy.
- `render_job.sh`: the GPU batch render. `encode.sh`: frames and sound to the mp4.

## Status

- c1 (2026-12-07): built, rendered on the GPU job `vc-sunflower`, encoded to
  `media/final/ST_sunflower_c1_1080p60.mp4`.
