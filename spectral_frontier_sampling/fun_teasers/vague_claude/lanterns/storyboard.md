# Lanterns: storyboard (c1, 2026-12-07)

Source idea: section A of `../STORYBOARDS_2.md`. Shared rules are in `../BRIEF.md`. The times below are the ones that
the code uses (`timeline.py`).

## Data

The prompt is the Kyoto torii (cinematic 12). The real schedule `OURS[12]` keeps side 64 for steps 0 to 26. Then it
grows at steps 27, 29, 33, 34, 35, 36, 38, 39, 41 and 42. The 11 sizes are 64, 92, 110, 114, 122, 134, 144, 156, 166,
200 and 256. The height of each lantern is proportional to its size (the smallest lantern is 1 scene unit high).

Each lantern shows the real x0-hat of the step where its size starts, as a mosaic of (n/2)² tokens with thin lattice
lines. The tiny lantern runs through steps 0 to 26 in the intro. After the reveal, the big lantern shows `final(12)`.

## Place and object

A calm night by still water. The sky is deep blue-black. Far warm lights sit low on the horizon as soft bokeh, and
the water reflects them as long streaks. Fireflies stay fixed in the world, so the growth reads against them.

Each lantern is a round paper lantern with 18 bamboo hoops, a dark wooden ring at the top and the bottom, and a wire
bail. A painted face sits on the upper part: closed happy eyes, blush and a small smile. The picture panel sits below
the face. The paper is the light source (emission), so the candle light makes the picture.

## Beats (120 bpm, beat 0.5 s)

| Time (s) | What happens | Sound |
|---|---|---|
| 0 to 6.0 | The tiny lantern floats over the water. Its candle catches at 0.5 s. The picture comes out of noise (steps 0 to 26). | Night air, a soft whoomph at 0.5, a music box one note per beat, a pickup into 6.0 |
| 6.0 to 10.5 | 10 growths, one per beat. Two folded halves of the next lantern come in at the top and the bottom rings. They unfold their ribs toward the middle and close around the old lantern. The new paper lights up and shows the next picture. The old lantern is then hidden. | The koto tune, a paper rustle into each landing, a wooden tock on the beat |
| 11.0 to 12.0 | The big lantern turns once. At 11.5 its back faces us and the picture becomes the final image. | A whoosh, a bell ting at 11.5 |
| 12.0 to 12.75 | Its eyes are open. A wink at 12.5. | A boop at 12.5 |
| 13.0 to 13.5 | The big lantern sinks to the row height. The camera pulls back. | A tock at 13.5 |
| 13.5 to 17.0 | The top half lifts. A string draws in to the left. The 10 inner lanterns float out, largest first, one per eighth from 13.75. Each one hangs on the string 0.75 s later, swings, and dims to a soft rest glow. The lid closes at 17.0. | A falling bell run, a tick per hang, the closing phrase, a tock at 17.0 |
| 17.25 to 18.5 | A light wave runs from the smallest lantern to the biggest, one lantern per sixteenth. The big lantern lights fully at 18.5 and closes its eyes happily. | A rising bell run into the D strum at 18.5 |
| 18.5 to 20.5 | Rest on the row of lanterns over the water. Cosine fade from 19.5. | Ring-out |

## Changes from the lead's storyboard

- The new lantern comes as two halves (top and bottom), not as one piece. A single paper shell cannot unfold around an
  older lantern, because its ring is narrower than the old belly.
- In the ladder the inner lanterns leave largest first, as in the dolls. With smallest first, they must pass through
  the paper of the lanterns around them.
- The lanterns hang with their bottoms on one line, so their tops climb from left to right like the schedule.
