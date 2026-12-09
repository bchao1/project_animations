"""Timeline and lantern shape of the `lanterns` vague teaser (shared by make_textures.py, scene.py and audio.py).

No text on screen. Kyoto torii (cinematic 12), real schedule OURS[12]: side 64 for steps 0..26, then one growth at
steps 27, 29, 33, 34, 35, 36, 38, 39, 41, 42 (92, 110, 114, 122, 134, 144, 156, 166, 200, 256).
Lantern height is proportional to the latent side (smallest = 1 scene unit). 120 bpm grid: beat 0.5 s, eighth 0.25 s.
"""
import math

FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5
IDX = 12

SIZES = [64, 92, 110, 114, 122, 134, 144, 156, 166, 200, 256]
BORN = [26, 27, 29, 33, 34, 35, 36, 38, 39, 41, 42]      # step whose x0-hat the lantern shows (lantern 0: 0..26)
H = [s / 64.0 for s in SIZES]
NL = len(SIZES)

# A: the tiny lantern alone over the pond, it lights up, its picture comes out of noise (steps 0..26)
T_LIGHT = 0.5                                            # candle catches on beat 1
T_A0, T_A1 = 0.5, 5.5
# B: 10 growths, one per beat. Two folded halves appear at the top and bottom rings and unfold toward the middle
G_DUR = 0.45
T_LAND = [6.0 + BEAT * j for j in range(10)]            # 6.0 .. 10.5
T_GROW = [t - G_DUR for t in T_LAND]
# C: the big lantern turns once; the picture becomes the final image while its back faces us; eyes open; a wink
T_TURN0, T_TURN1 = 11.0, 12.0
T_SWAP = 11.5
T_WINK0, T_WINK1 = 12.5, 12.75
# D: the ladder. The big lantern sinks to the row height, its top half lifts, the 10 inner lanterns float out
# (largest first, one per eighth) and hang on a string in a row, small to big
T_D0, T_D1 = 13.0, 13.5
T_LID0, T_LID1 = 13.5, 13.75
T_STR0, T_STR1 = 13.5, 14.5                             # the string draws in
T_OUT = [13.75 + 0.25 * k for k in range(10)]           # k = 0 -> lantern 9 ... k = 9 -> lantern 0
OUT_DUR = 0.75                                          # lands 3 eighths later, on the grid
T_CLOSE0, T_CLOSE1 = 16.75, 17.0                        # lid shuts on beat 34
T_WAVE = [18.5 - 0.125 * (NL - 1 - i) for i in range(NL)]   # light wave on sixteenths, lantern 0 at 17.25
T_STRUM = 18.5                                          # the big lantern lights fully, tune resolves
T_FADE0, T_FADE1 = 19.5, 20.5

# lantern shape (lantern height 1, y = 0 at the top ring, 1 at the bottom ring)
RB = 0.50            # belly radius
RO = 0.23            # opening radius (rings)
NRIB = 18            # bamboo hoops
KSH = 1 - (RO / RB) ** 2


def prof(y, ribs=True):
    """paper radius at row y in [0, 1] (from the top)."""
    base = RB * math.sqrt(max(0.0, 1 - KSH * (2 * y - 1) ** 2))
    if not ribs:
        return base
    f = (y * NRIB) % 1.0
    return base * (1 + 0.011 * math.sin(math.pi * f) ** 0.6)


def step_lantern0(t):
    """picture step of the tiny lantern during A (0..26), eased so the early blobs pass quickly."""
    x = min(1.0, max(0.0, (t - T_A0) / (T_A1 - T_A0)))
    return int(round(26 * x ** 0.85))


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)
