"""Timeline of the pearl teaser (shared by scene.py, make_textures.py and audio.py). No text on screen.

Koi pond (cinematic 58), real schedule OURS[58]: 64 for steps 0..10, 128 from step 11, then 144 (34), 160 (36),
170 (37), 196 (38), 202 (39), 256 (40). The pearl's cross-section area is proportional to the latent side.
120 bpm (beat 0.5 s, eighth 0.25 s). Every layer lands on a beat, and every sound sits on the grid.
"""
from math import sqrt

FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 128, 144, 160, 170, 196, 202, 256]
STEP_OF = [0, 11, 34, 36, 37, 38, 39, 40]          # step at which each size starts (layer j is born at STEP_OF[j])
R_MAX = 0.36                                        # pearl radius at n = 256 (scene units)
RADII = [R_MAX * sqrt(n / SIZES[-1]) for n in SIZES]

# step clock: step k is shown at time T_STEP(k); landings are where the size changes
#   A  0.0 .. 4.0   steps 0..10, the grain alone (dull, rough)
#   B  4.0          layer 1 lands (step 11, 64 -> 128); 4.0 .. 8.0 the long wait, steps 11..33
#   C  8.0 .. 11.0  steps 34..40, one step per beat: layers land on 8.0, 9.0, 9.5, 10.0, 10.5, 11.0 (no layer at 35)
#   D  11.0 .. 13.0 steps 40..49, the reflection comes into focus; final image at 13.0
_KNOTS = [(0.25, 0), (4.0, 11), (8.0, 34), (11.0, 40), (13.0, 49)]


def step_at(t):
    """step (float) shown at time t."""
    if t <= _KNOTS[0][0]:
        return 0.0
    for (ta, ka), (tb, kb) in zip(_KNOTS, _KNOTS[1:]):
        if t < tb:
            return ka + (kb - ka) * (t - ta) / (tb - ta)
    return 49.0


def time_of_step(k):
    for (ta, ka), (tb, kb) in zip(_KNOTS, _KNOTS[1:]):
        if ka <= k <= kb:
            return ta + (tb - ta) * (k - ka) / (kb - ka)
    return _KNOTS[-1][0]


T_LAND = [time_of_step(k) for k in STEP_OF[1:]]    # 4.0, 8.0, 9.0, 9.5, 10.0, 10.5, 11.0
G_DUR = 0.42                                        # the new nacre skin wraps on in the 0.42 s before the beat
T_GROW = [t - G_DUR for t in T_LAND]
T_FINAL = 13.0                                      # reflection = final image (beat 26)

# E: the oyster opens wide, the pearl glows
T_OPEN0, T_OPEN1 = 13.0, 14.0
T_GLOW = 14.0
# F: cut-away. An eighth of the pearl lifts out (15.0 .. 15.75); the rings light up small to big on the eighths
T_CUT0, T_CUT1 = 15.0, 15.75
T_RING = [16.0 + 0.25 * k for k in range(8)]       # ring 0 (the grain) .. ring 7 (the last layer)
T_RESOLVE = 18.5                                    # the tune resolves, the whole pearl pulses
T_FADE0, T_FADE1 = 19.5, 20.5


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)


def luster(t):
    """0 = dull rough bead, 1 = mirror. Follows the step: slow during the wait, fast once the layers come."""
    k = step_at(t)
    return min(1.0, max(0.0, (k - 3) / 44.0)) ** 1.25
