# Nautilus teaser: storyboard

## The object

A small glowing nautilus floats in a deep, dark blue ocean. Its shell grows one chamber at a time.

Why it matches the method:

1. **Small steps.** A nautilus adds one chamber at a time. Each chamber is a little bigger than the last. The shell never
   doubles in one jump.
2. **Coarse first, fine last.** The surface starts smooth with soft color bands. Growth ridges come in later, from
   wide to fine, and the pearly sheen gets finer too.
3. **Only when needed.** The animal moves forward and builds a new wall only when its body has outgrown the chamber.

## Real data

- Jellyfish prompt (index 54), schedule `OURS[54]`. The latent side stays 64 for steps 0 to 40. Then it grows once per
  step at steps 41 to 48: 72, 80, 104, 112, 144, 188, 222, 256.
- The shell is a true logarithmic spiral, r = exp(B theta). The radius grows 3 times per turn (a real nautilus value).
- The aperture (the shell opening) radius is proportional to the latent side. So growth j turns the spiral by
  ln(n_j+1 / n_j) / B. The real rhythm gives chambers of 39, 35, 86, 24, 82, 87, 54 and 47 degrees.
- The ridge detail follows the real frontier of the same run (the last frequency ring that has appeared,
  `frontier(54)`). Ridge octave k appears when log2(frontier) passes 2 + k. The last two octaves appear during the
  growth beats.
- The hatchling has 7 inner chambers (real hatchlings have about 7). The final shell has 16 chambers.

## Beats (120 bpm, beat 0.5 s, eighth 0.25 s)

| Time (s) | Beat | What happens | Camera |
|---|---|---|---|
| 0.0 to 5.5 | 0 to 11 | The hatchling wakes up in the dark. Its surface goes from smooth to ridged (steps 0 to 40). A music box plays slowly. | Slow push in, 3/4 view |
| 6.0 to 9.5 | 12 to 19 | 8 growths, one per beat. The aperture moves forward along the spiral, the shell gets bigger, a new wall is laid. A bubble "bloop" on each beat, lower each time. | Follows the size with a 0.45 s lag. Snow is fixed in the world, so each step reads. |
| 10.0 to 14.0 | 20 to 27 | Slow turn to the side view. From 11.5 to 13.5 the near half of the shell dissolves from the rim inward, with a gold edge. | Orbits to face the shell |
| 14.0 to 17.75 | 28 to 35 | Cut-away view. The 16 chambers light up from the inside, small to big, one per eighth. | Slow push in |
| 18.0 | 36 | The tune resolves on the tonic. All chambers swell. | Rest |
| 18.0 to 20.5 | | 2 s ring-out, fade with the picture from 19.5. | Rest |

## Final view

The spiral of all 16 chambers seen from the side, cut open, nested small to big like the dolls, each one lit softly in
warm gold against the dark blue water.
