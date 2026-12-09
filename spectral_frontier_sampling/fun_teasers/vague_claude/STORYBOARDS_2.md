# Vague teasers (Claude build), round 2: three nesting ideas

Written by the lead session on 2026-12-07. Shared rules in [BRIEF.md](BRIEF.md) (they all still apply). Round 1 in
`STORYBOARDS.md` was stopped: Brian chose these three instead.

Why the dolls work, and what every clip here must keep (Brian agreed this is the bar):

1. **The new, bigger one closes around the old one and keeps it inside** (the bigger grid keeps what is already made).
2. **The real picture is on it and sharpens**, from noise to sharp (it is image generation).
3. **The ending row of all stages is the schedule**: the small steps and their sizes at a glance.
4. **It has a face** (wink, blink, hop): cute, shareable.
5. **A known object** that already means "small inside big".

Times are on the 120 bpm grid. Growth j lands at 6.0 + 0.5 j s. Sizes are the distinct values of `OURS[idx]`.
The picture on stage k is the real `x0(idx, s_k)`, where s_k is the step where that size starts (`growth_steps` /
the schedule in `../common.py`); the smallest stage runs steps 0 up to its last step during the intro; the biggest
shows `final(idx)` after the reveal.

---

## A. `lanterns`: paper lanterns at night (idx 12, Kyoto torii)

Sizes 64 92 110 114 122 134 144 156 166 200 256 (10 growths). The torii fits the lantern world.

- Place: a calm night by still water (a garden pond), deep blue-black, warm fireflies and far lights as soft bokeh,
  reflections in the water. Mysterious and elevated.
- Lantern: a round, cute paper lantern (accordion ribs, soft warm paper, a thin wooden top and bottom ring). A painted
  face on the paper: closed happy eyes, small blush, tiny smile. The candle light inside shines **the picture through the
  paper** as a soft glowing print on the front panel (an emission texture through translucent paper), so the picture
  is literally made by the light.
- 0 to 6.0: the tiny lantern floats above the water and lights up; its picture comes out of noise (steps 0 to 27).
- 6.0 to 11.0: on each beat a slightly bigger lantern comes down from above, folded flat, unfolds its ribs (accordion
  opening) and closes around the old one. The old light now shines through both; the new paper shows the next, sharper
  picture. Soft paper rustle plus a wooden tock on each landing. Hide fully enclosed inner lanterns from render.
  Camera follows the size with a lag; fireflies stay fixed in the world, so the growth reads.
- 11.0 to 13.0: the big lantern turns gently, the picture is the final sharp torii; the face winks (eyes open, wink).
- 13.0 to end: the ladder. The lanterns float up out of each other, smallest first, and hang along a string over the
  water in a row, small to big, each glowing with its own picture, reflections below. Resolve on the last lantern
  lighting fully, on a beat; rest 2 s; fade.

## B. `snowglobes`: a little world in a little world (idx 50, mountain lake)

Sizes 64 66 68 72 82 92 102 112 114 122 144 164 172 194 256 (14 growths). The mountain lake is a natural snow-globe scene.

- Place: a cozy windowsill at night, warm room light from the side, cold blue window with snow falling outside as
  bokeh, dust and snow sparkle. Cute and magical.
- Globe: a glass dome on a round wooden base. Inside, a tiny snowman with a face (coal eyes, carrot nose, blush) stands
  in front of a curved backdrop card that shows the picture (the real image, so the "world" inside the globe is our
  image). Snow flakes float inside. Glass cost: only the outermost globe and the one just inside it are visible; hide
  globes further in. Glass with transmission bounces 8, no caustics.
- 0 to 6.0: the tiny globe on the sill, the snow inside settles, the backdrop picture comes out of noise.
- 6.0 to 12.5: on each beat a slightly bigger globe lowers over the old one like a bell jar and settles on its base
  (a soft glass clink); a puff of snow swirls inside; the backdrop of the new globe shows the next, sharper picture and
  its snowman is a bit bigger and more detailed (scarf, buttons, then a hat).
- 12.5 to 14.5: a little shake: the big globe wobbles, snow swirls up, the snowman waves; the picture is the final image.
- 14.5 to end: the ladder. The globes slide out and line up along the windowsill, small to big, snow swirling in all of
  them on the resolving strum; the snowman in the biggest winks. Rest 2 s; fade.

## C. `stacking_cups`: the baby toy (idx 14, climber on a ridge)

Sizes 64 74 78 84 92 102 110 132 156 180 214 256 (11 growths).

- Place: a soft, sunny play mat in the morning, pastel colors, shallow depth of field, a few toy blocks as bokeh.
  Bright and cute (a contrast to the other two).
- Cups: rounded, soft plastic stacking cups in pastel rainbow colors, a slight gloss. Each cup has a cute face (dot
  eyes, rosy cheeks) and a round picture sticker on its side with the real image at that stage.
- 0 to 6.0: the tiny cup sits upright and wobbles; its sticker picture comes out of noise.
- 6.0 to 11.5: on each beat a slightly bigger cup flips over in the air and lands upside down over the old one,
  covering it (a satisfying plastic "tock"); it is now the new outer cup, showing the next, sharper picture. Hide covered
  cups from render.
- 11.5 to 13.5: the big cup spins once, the face blinks; the picture is the final image.
- 13.5 to end: the ladder as a **tower**. The cups pop out one by one, biggest first, and stack upside down into a
  tower: the biggest at the bottom, the smallest on top. Each landing is an eighth-note tock rising in pitch. The tiny
  cup on top winks on the resolving strum. Rest 2 s on the tower in sunlight; fade.
