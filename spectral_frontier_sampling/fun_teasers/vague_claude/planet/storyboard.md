# 9. `planet`: from dust to city lights (idx 35)

A planet grows by gathering dust. Its detail comes coarse to fine: a lump, then seas and big continents, then green
land, mountains and clouds, then city lights. Shared rules: [../BRIEF.md](../BRIEF.md). Lead storyboard:
[../STORYBOARDS.md](../STORYBOARDS.md), section 9.

## Real data

- Schedule `OURS[35]` (astronaut in dunes). Its 12 distinct latent sides are the 12 stages:
  64 66 68 72 74 86 90 112 126 160 214 256. 11 growths.
- Planet radius is proportional to the side. The smallest planet has radius 1 (scene unit), the last has radius 4.
- Stage j has detail level j. The terrain noise gets more octaves with each stage (0.4 + 1.25 j), so the coastlines
  get finer as the planet grows.

## Detail level by stage

| Stage | Side | Look |
|---|---|---|
| 0 | 64 | grey lump, faint warm cracks |
| 1 to 3 | 66 to 72 | the lump gets rounder, warm cracks glow, then cool |
| 4 | 74 | round rock, first water in the low basins, a thin blue air rim |
| 5 | 86 | seas and big bare continents |
| 6 | 90 | the land turns green |
| 7 | 112 | finer coasts, mountains, snow on the peaks and poles |
| 8 to 9 | 126 to 160 | clouds come in |
| 10 to 11 | 214 to 256 | finest coasts and clouds; city lights on the night side (switched on in the reveal) |

## Timeline (120 bpm, beat 0.5 s)

| Time (s) | What happens |
|---|---|
| 0 to 6.0 | The small dusty rock tumbles in deep space. Dust drifts in toward it. A small moon circles it. Music box. |
| 6.0 to 11.0 | 11 growths, one per beat. Over the beat before, a puff of dust falls in. On the beat it lands: a warm flash behind the planet, a ring of glints, and the planet grows one step (radius eases with a small overshoot, 0.24 s). The detail level rises over 0.4 s. The camera follows the size with a 0.45 s lag. |
| 11.5 to 13.5 | Reveal. The star swings behind the planet (day turns to night). The star comes into view at the upper left with a soft flare. The air rim glows warm on the star side. |
| 12.0 to 13.5 | The city lights switch on in random order, with a glass sparkle on every eighth. |
| 13.5 | The moon crosses in front of the night side. |
| 14.0 to 15.25 | The camera pulls back. The star swings to the left side, so all planets in the row are half lit. |
| 14.5 to 17.0 | The 11 earlier stages pop up in a row, one per eighth, small to big, left of the big planet. |
| 18.5 | The tune resolves on F with a strum. A soft glow wave runs small to big; the cities flare. |
| 18.5 to 20.5 | Rest on the row. Cosine fade from 19.5 to 20.5. |

## Files

- `timeline.py`: times and sizes. `scene.py`: Blender scene and per-frame animation. `audio.py`: sound.
- `make_bg.py`: nebula and star backdrop (`data/bg.png`).
- `render_job.sh`: GPU render (batch job `vc-planet`). `encode.py`: frames + sound to the mp4.
- Output: `media/final/ST_planet_c1_1080p60.mp4`.
