# snowglobes: a little world in a little world (c1, 2026-12-07)

This is section B of [../STORYBOARDS_2.md](../STORYBOARDS_2.md), with the exact times of this cut. The shared rules
are in [../BRIEF.md](../BRIEF.md). The code is `timeline.py`, `scene.py`, `make_textures.py` and `audio.py`.

## Data

The prompt is the mountain lake (cinematic 50). The schedule `OURS[50]` stays at side 64 until step 28. Then it grows
at steps 29, 31, 35, 36, 37 ... 46. The 15 sizes are 64 66 68 72 82 92 102 112 114 122 144 164 172 194 256. The
globe scale is the side divided by 64 (1.0 to 4.0). The backdrop card of globe k shows the real x0-hat at the step
where that size starts. The smallest globe runs steps 0 to 28 in the intro. The biggest globe shows steps 46 to 49,
then the real final image.

## Look

The place is a windowsill at night. A warm lamp light comes from the left. Behind the globe is a cold blue window
with blurred bars, far houses and snow that falls outside as soft bokeh. Warm fairy lights hang along the top.

A globe is a walnut base with a gold band and a bell-jar glass dome. Inside is a snow mound, a curved backdrop card
with the picture, a snowman, and snow flakes. The snowman gets more detail as the globes grow. Globe 0 has eyes, a
carrot nose, blush and a smile. Twig arms come at globe 2, a red scarf at globe 4 and buttons at globe 7. A knit hat
comes at globe 10. One pine tree comes at globe 12, and a second tree at globe 13.

The glass is a cheap thin-glass shader: transparent plus a fresnel gloss, with no refraction and no shadow. At most
three domes show at one time: the outer dome, the dome just inside it, and a dome that comes down.

## Beats (120 bpm, beat 0.5 s)

| Time (s) | What happens | Sound |
|---|---|---|
| 0 to 6.0 | The small globe on the sill. Its snow settles. Its picture comes out of noise (steps 0 to 28). The snowman blinks at 1.75 and 4.25. | Music box, one note per beat, a soft drone, a harp pickup at 5.5 |
| 6.0 to 12.5 | 14 growths, one per beat. A bigger dome comes down over the old globe like a bell jar and lands. The base grows to the new size. A puff of snow goes up. The world inside grows to the new size and shows the next, sharper picture. The camera follows each growth 0.45 s late. | Phrase 1 of the lullaby (G major). A glass clink on each landing, lower as the globes grow, with a wood tock and a snow puff |
| 12.5 to 13.25 | The big picture sharpens on the eighths (steps 46, 47, 48, 49). | |
| 13.0 to 14.0 | The shake: the big globe rocks at 4 Hz, the snow swirls up. The final picture shows at 13.5. | Sleigh bells on 13.0, 13.25, 13.5. A bell chord at 13.5 |
| 13.75 to 14.25 | The snowman waves. | A boop at 13.75 |
| 14.5 to 18.0 | The ladder. The stack of inner globes hops left out of the big globe. It leaves one globe on the sill at each eighth (14.75 to 18.0), from big to small. The camera pulls back to the full row. | Closing phrase. A glass tink on each landing, a rising run |
| 18.5 | All globes hop, small to big. The snow swirls in every globe. | A5 and F#5 on the last eighths resolve to G with a harp strum and a chime shimmer |
| 19.0 to 19.3 | The snowman in the big globe winks. | A boop and a music-box arpeggio |
| 19.5 to 20.5 | Rest on the row, fade to black. | Ring-out with a cosine fade |

The clip is 20.5 s, 1920 x 1080, 60 fps.
