"""Timeline of the planet teaser (shared by scene.py and audio.py). All times in seconds, on the 120 bpm grid.

No text on screen. Astronaut in the dunes (cinematic 35), real schedule OURS[35]: side 64 until step 37, then one growth
per step at steps 38..48 (66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256). Planet radius is proportional to the side.
Surface detail (noise octaves) follows the band limit of the side: a latent of side n holds rings up to n/2, so the
octave count is D0 + K * log2(n / 64). In part A (side 64) it rises with the real frontier ring of steps 0..37.
"""
import math

FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256]
R = [s / 64.0 for s in SIZES]                                   # planet radius per stage (scene units)
# frontier ring of OURS[35] at steps 0..37 (common.frontier(35), checked 2026-12-06)
FRONTIER_A = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 8, 8, 8, 9, 10, 11, 13, 13, 14, 15, 16,
              17, 20, 21, 24, 26, 29]
D0, K = 2.6, 3.5                                                # octaves at side 64, octaves per doubling of the side

# A: a small dusty rock in a dust swirl, deep space (steps 0..37)
T_A0, T_A1 = 0.0, 5.6
# B: 11 growths, one per beat. A shell of dust falls in over G_DUR, the radius pops on the beat.
G_DUR = 0.42
POP = 0.24
T_LAND = [6.0 + BEAT * j for j in range(11)]                    # 6.0 .. 11.0
T_MOON = 9.25                                                   # the little moon forms (an eighth after landing 6)
# C: the finished planet turns from day to night; city lights come on in 8 waves, one per eighth
T_C0 = 11.0
T_SUN0, T_SUN1 = 11.5, 13.5
T_CITY = [12.5 + 0.25 * k for k in range(8)]                    # 12.5 .. 14.25
# D: the ladder. The 11 earlier stages slide out from behind the planet into a row, one per eighth
T_D0, T_D1 = 14.5, 16.5                                         # camera pull-back
T_OUT = [15.0 + 0.25 * k for k in range(11)]                    # k = 0 -> stage 10 ... k = 10 -> stage 0
OUT_DUR = 0.75
T_HOP = 18.5                                                    # the tune resolves, everything twinkles
T_FADE0, T_FADE1 = 19.5, 20.5


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def back_out(x, s=1.4):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def step_A(t):
    """denoising step shown during A (0..37), eased so the first blobs pass quickly."""
    x = clamp((t - T_A0 - 0.3) / (T_A1 - T_A0 - 0.3))
    return int(round(37 * x ** 0.85))


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)


def radius(t):
    """planet radius: pops up on each beat with a small overshoot."""
    r = R[0]
    for j, tl in enumerate(T_LAND):
        r += (R[j + 1] - R[j]) * back_out((t - tl) / POP, 1.2) if t >= tl else 0.0
    return r


def stage(t):
    """continuous stage g in 0..11: each growth's detail fills in over the half beat around its landing."""
    return sum(ease((t - tl + 0.2) / 0.45) for tl in T_LAND)


def side_of(g):
    i = int(math.floor(clamp(g, 0, 11)))
    if i >= 11:
        return SIZES[11]
    w = g - i
    return SIZES[i] * (1 - w) + SIZES[i + 1] * w


def detail_of(g, t=None):
    """noise octaves. In A (t given, g = 0) it follows the real frontier ring up to the band limit of side 64."""
    if t is not None and g < 1e-6:
        fr = FRONTIER_A[step_A(t)]
        return 0.6 + (D0 - 0.6) * min(1.0, fr / 29.0)
    return D0 + K * math.log2(side_of(g) / 64.0)


def params(g, t=None):
    """look of the planet at stage g: detail, lumpiness, and the features that switch on coarse to fine."""
    def sm(a, b):
        return ease((g - a) / (b - a))
    n = side_of(g)
    return {
        "detail": detail_of(g, t),
        "lump": 0.22 * (64.0 / n) ** 2.4,                        # small bodies are lumpy, big ones round
        "life": sm(3.6, 5.4),                                    # dusty rock -> land colours
        "ocean": sm(3.8, 5.6),                                   # oceans fill the low basins
        "atm": sm(4.0, 7.0),
        "mount": sm(5.8, 7.6),                                   # mountain ranges
        "snow": sm(6.8, 8.6),
        "cloud": sm(7.6, 9.8),
    }
