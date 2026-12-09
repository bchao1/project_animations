# Vague teasers (Claude build): 10 storyboards

Written by the lead session on 2026-12-07. Shared rules in [BRIEF.md](BRIEF.md). Times are on the 120 bpm grid. "G" is
the number of growths (distinct sizes minus 1). Growth j lands at 6.0 + 0.5 j s. L is the last landing.

Real schedules used (distinct latent sides of `OURS[idx]`):

| idx | Prompt | Sizes | G |
|---|---|---|---|
| 99 | beach umbrella | 64 68 76 90 104 120 138 180 214 256 | 9 |
| 54 | deep-sea jellyfish | 64 72 80 104 112 144 188 222 256 | 8 |
| 50 | mountain lake | 64 66 68 72 82 92 102 112 114 122 144 164 172 194 256 | 14 |
| 12 | Kyoto torii | 64 92 110 114 122 134 144 156 166 200 256 | 10 |
| 14 | climber on a ridge | 64 74 78 84 92 102 110 132 156 180 214 256 | 11 |
| 35 | astronaut in dunes | 64 66 68 72 74 86 90 112 126 160 214 256 | 11 |

(The koi pond, idx 58, jumps 64 to 128 at once, a 2x step, so no clip uses it.)

---

## 1. `hermit_crab`: the crab that moves house (idx 99)

Why: a hermit crab moves to a slightly bigger shell only when its shell gets tight. Small steps, only when needed.
Shell patterns get finer as shells get bigger.

- Place: wet sand at golden hour, low camera, shallow depth of field, soft sea glints as bokeh, gentle foam far back.
- Crab design (cute, chunky): a round orange body, two big glossy black eyes on short stalks, one big round claw and one
  small one, four short legs made of rounded capsule segments (never thin sticks). Its size is tied to its shell.
- Shells: turban spiral shells (a lathe or spiral mesh) in soft pastel colors. Each shell has stripes; the number of
  stripes grows with the size and the stripes get thinner (coarse to fine). Shell height is proportional to the size.
- 0 to 6.0: the tiny crab peeks out of the tiny shell, blinks, looks around. The next shell lies ready on its right.
- 6.0 to L: on each beat, a growth. On the eighth before the beat the old shell squeezes (a small squash wiggle: "too
  tight"). On the beat the crab hops out, and backs into the next shell with a little bounce, sand puff. The camera
  trucks right with a lag. A new empty shell rolls in from the right for the next move.
- L to L+2.5: in the big final shell the crab waves its big claw at the camera, a blink.
- Then the ladder: the camera pulls back and turns, showing the trail of empty shells in a row, small to big, the crab
  at the end. Foam washes in softly on the resolving strum. Rest 2 s, fade.

## 2. `nautilus`: chamber by chamber (idx 54)

Why: a nautilus adds one chamber at a time, each a little bigger than the last, on a log spiral. The chambers nest.

- Place: deep blue ocean, soft god rays faked with emissive planes, drifting particles, dim bokeh.
- Shell: a log-spiral shell built from G+1 chamber segments, made once, shown by growing visibility or a shape key.
  Aperture size follows the real sizes. Tiger stripes (cream and rust) that get finer toward the newest part. Pearly
  inner glow. A cute animal with a big soft eye and a few short tentacles at the opening.
- 0 to 6.0: the tiny shell drifts in the dark, a slow turn, one gentle glow.
- 6.0 to L: on each beat a new chamber extrudes at the opening, the animal moves forward into it, a soft pulse of light
  along the new septum. Camera lag so each step reads.
- L to L+2.5: the shell turns slowly to show the full spiral, the eye blinks.
- Ladder: a clean cut-away (cross-section) view. The chambers light up one by one, smallest first, on eighth notes,
  so the nested spiral glows from inside. Resolve on the last, largest chamber. Rest, fade.

## 3. `snowflake`: arms, branches, frost (idx 50)

Why: a snow crystal grows from a tiny hexagon, and its detail is literally coarse first, fine last.

- Place: deep blue night macro, very soft bokeh of other flakes, faint stars, a cool rim light.
- Flake: six-fold symmetric, clear ice look (glossy, light transmission, no caustics). Build stage meshes once
  (procedural, 2D outline extruded thin with a bevel), then switch or scale. Stage 0: a hexagon plate. Next stages add
  the six main arms, then side branches, then finer branches, then frost dots at the tips. Overall radius follows the
  real sizes.
- 0 to 6.0: the tiny hexagon floats and turns, a twinkle.
- Growth: 14 growths, one per eighth note from 6.0 s (lands 6.0 to 9.25), each adding the next level of detail with a
  small sparkle at the new tips. Then 9.5 to 11.5 a slow turn that catches the light.
- Ladder: the 15 stages float in a gentle arc or row, small to big, each turning slowly. Resolve on the largest. Fade.

## 4. `darkroom`: the print comes up (idx 12, real images)

Why: a photo print develops coarse to fine; the enlarger goes up one notch only when the picture is ready for a
bigger print.

- Place: darkroom under red safelight, glossy trays, liquid ripples, wooden clothespins, a drying line.
- The picture on each print is the real x0-hat of the torii at the step where that size starts (`x0(12, step)`), shown
  as a photo, the last one `final(12)`. Print size is proportional to the real sizes.
- 0 to 6.0: the smallest print in the developer tray; the picture slowly appears (fade from paper white to the step-0
  to step-27 images), liquid shimmer.
- Growth: on each beat the enlarger head clicks up one notch (short click), and the next, slightly bigger print slides
  into the tray already showing the picture at the previous level, then sharpens to its own level within the beat. Never
  show a long blank white print. Camera slowly rises with the enlarger.
- Reveal: tongs lift the last print, drips, the picture is sharp.
- Ladder: all prints, small to big, pinned with clothespins on a drying line, lit softly. The red light warms to a soft
  amber on the resolving strum. Rest, fade.

## 5. `pearl`: layer by layer (idx 35)

Why: a pearl grows one thin nacre layer at a time, and its luster gets finer as it grows.

- Place: underwater, an oyster slightly open on a soft sandy bed, caustic-like light faked with an animated texture on
  a light or the sand (no real caustics), particles, bokeh.
- Pearl: a sphere whose radius follows the real sizes. Roughness steps down each layer (dull and rough bead first,
  then satin, then a mirror-like orient with a sharp highlight); a faint iridescent sheen appears at the end.
- 0 to 6.0: the oyster breathes slightly open; inside, a tiny dull grain catches a ray of light.
- Growth: on each beat a thin translucent shell of light wraps the pearl and settles: it is a bit bigger and smoother.
- Reveal: the oyster opens wide, the pearl shines.
- Ladder: a clean cut-away of the pearl showing its onion layers, small to big, like nested dolls, each ring lighting up
  on eighth notes from the centre. Resolve. Rest, fade.

## 6. `sunflower`: ring by ring (idx 14)

Why: a sunflower head grows outward ring by ring in the golden-angle spiral; the newest seeds at the rim are smaller and
finer than the coarse centre.

- Place: late-summer golden light, soft field bokeh, one cute round bee.
- Head: phyllotaxis, seed n at radius c*sqrt(n) and angle n*137.508 degrees. Build all seeds once as instances; show the
  first N(t). Head radius follows the real sizes (so N is proportional to the size squared). Seed scale shrinks a little
  toward the rim.
- 0 to 6.0: a tiny green bud head, the bee floats by, dew glints.
- Growth: on each beat a new ring of seeds pops in at the rim (a ripple), the head grows.
- Reveal: the petals unfold around the full head, the bee lands.
- Ladder: a top-down view of the full spiral, then a pull-back to the flower against the sunset on the resolving strum.
  Rest, fade.

## 7. `glassblowing`: breath by breath (idx 50)

Why: a gather of hot glass grows one small breath at a time, and the cane pattern inside sharpens from fuzzy bands to
fine lines as it stretches and cools.

- Place: a dark studio lit by the furnace glow, sparks, heat shimmer, no person (at most a hint of a gloved hand).
- The glass on the end of a slowly turning blowpipe. Its radius follows the real sizes. Color: hot orange (emission)
  cooling toward clear with color threads. The threads are a texture whose stripe count grows and whose blur shrinks
  with each step.
- 0 to 6.0: the small gather glows on the pipe, turning, sparks.
- Growth: 14 growths, one per eighth from 6.0 s (one breath each, a soft "puff" sound on each), the bubble swells.
- Reveal: it is shaped into a vase and cools, the orange glow fades to clear glass with fine colored lines.
- Ladder: on a shelf by a window, the finished vase with the earlier practice pieces in a row, small to big, light
  passing through the glass. Resolve. Rest, fade.

## 8. `goldfish`: bowl to bowl (idx 99)

Why: a goldfish moves to a slightly bigger bowl only when it has outgrown its bowl.

- Place: a sunny windowsill, soft curtain light, plants as bokeh. Bowls are simple glass (transmission, 8 bounces, no
  caustics) with water; keep it cheap.
- Fish (original, cute): round body, big eyes, flowing tail. Its detail grows with size: first a simple orange blob, then
  fins, then scale pattern and a shimmering tail (texture and shape keys). Bowl size follows the real sizes.
- 0 to 6.0: the tiny fish in a tiny bowl, bubbles, it bumps the glass gently.
- Growth: on each beat the fish hops in a small arc of water drops into the next bowl on its right, a splash.
- Reveal: in the big bowl it swirls and blows a bubble at the camera.
- Ladder: pull back to the row of bowls along the sill, small to big, empty ones sparkling, the fish in the last one.
  Resolve. Rest, fade.

## 9. `planet`: from dust to city lights (idx 35)

Why: a planet grows by gathering dust, and its detail is coarse to fine: a lump, then continents, then mountains and
clouds, then city lights.

- Place: deep space, a soft nebula glow plane, dust, a distant star as the key light.
- Planet radius follows the real sizes. Detail levels by step: rough grey lump, then oceans and big continents, then
  mountains and clouds, then the night side with small city lights. A small moon orbits for cuteness.
- 0 to 6.0: a small dusty rock tumbling, dust drifting toward it.
- Growth: on each beat a puff of dust falls in and the planet grows a step, the detail level rising.
- Reveal: the planet turns from day to night and the city lights switch on, the moon passes.
- Ladder: the growth stages lined up as a row of planets, small to big. Resolve. Rest, fade.

## 10. `doorframe`: how tall this year (idx 14, real images)

Why: height marks on a doorframe climb in small steps, and the drawings taped beside them get more detailed each time.

- Place: a sunlit wooden doorframe in a warm home, window light moving slowly, dust in the light. No people, no writing.
- Marks: short pencil lines on the frame, heights proportional to the real sizes. Each mark has a drawing taped right
  next to it at the same height, drawn as a paper picture with tape: the real `x0(14, step)` at the step where that
  size starts, the last one `final(14)`. Drawings are large enough to read on a phone (the camera stays close).
- 0 to 6.0: close on the lowest mark and a blurry first drawing, a pencil drifts in and draws the mark.
- Growth: on each beat the camera tilts up a bit, a pencil draws the next mark (scratch sound) and the next, more
  detailed drawing is taped up.
- Reveal: the last mark near the top and the sharp final drawing.
- Ladder: pull back to the whole doorframe: all marks and drawings climbing, small to big, in afternoon light. Resolve.
  Rest, fade.
