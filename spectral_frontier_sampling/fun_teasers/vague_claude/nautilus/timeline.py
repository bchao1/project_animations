"""Timeline of the nautilus teaser (shared by scene.py and audio.py). No text on screen.

Real schedule: deep-sea jellyfish (cinematic 54), OURS[54]. Latent side 64 until step 40, then one growth per step at
steps 41..48: 72, 80, 104, 112, 144, 188, 222, 256. The shell is a log spiral. The aperture size of chamber j is
proportional to SIZES[j], so chamber j ends at spiral angle ln(SIZES[j] / 64) / B_SPIRAL.
120 bpm: beat 0.5 s, eighth 0.25 s. Every event below sits on that grid.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5

try:
    from common import OURS                                   # noqa: E402
    SIZES = sorted(set(int(x) for x in OURS[54]))
except Exception:                                             # bpy venv has no scipy: fall back to the stored values
    SIZES = [64, 72, 80, 104, 112, 144, 188, 222, 256]
assert SIZES == [64, 72, 80, 104, 112, 144, 188, 222, 256], SIZES
G = len(SIZES) - 1                                            # 8 growths

W_WHORL = 3.0                                                 # radius grows 3x per turn (a real nautilus is about 3)
B_SPIRAL = math.log(W_WHORL) / (2 * math.pi)
TH = [math.log(s / SIZES[0]) / B_SPIRAL for s in SIZES]       # aperture angle after growth j (TH[0] = 0)
R_AP = [s / SIZES[0] for s in SIZES]                          # aperture radius after growth j (1 .. 4)

# A: the tiny shell drifts in the dark, a slow turn, one gentle glow (beat 6), a blink (beat 9)
T_GLOW = 3.0
T_BLINK0 = 4.5
# B: one growth per beat. Chamber j (1..8) extrudes over G_DUR and lands on its beat.
G_DUR = 0.42
T_LAND = [6.0 + BEAT * j for j in range(G)]                   # 6.0 .. 9.5
T_GROW = [t - G_DUR for t in T_LAND]
L = T_LAND[-1]
# C: the finished shell turns to show the full spiral; the eye blinks on beat 23
T_C0, T_C1 = L, 12.5
T_BLINK1 = 11.5
# D: the cut-away. The near half lifts off on beat 25, the camera settles in a side view.
T_CUT0, T_CUT1 = 12.5, 14.0
T_SIDE = 14.5
# chambers light up from the inside, smallest first: chamber 0 (the first small shell) on beat 30, chambers 1..7 on the
# eighths after it, then a three-eighth breath, and the last, largest chamber (the animal's) on beat 35 with the strum
T_LIGHT = [15.0 + 0.25 * k for k in range(G)] + [17.5]        # chamber 0..8
T_END = T_LIGHT[-1]
T_FADE0, T_FADE1 = 19.5, 20.5


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=0.9):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def grow_progress(t):
    """(index of the chamber now growing or last grown, progress 0..1 of its extrusion). Chamber 0 = the start."""
    j, p = 0, 1.0
    for k in range(G):
        if t >= T_GROW[k]:
            j = k + 1
            p = back_out((t - T_GROW[k]) / G_DUR, 0.7) if t < T_LAND[k] else 1.0
    return j, p


def aperture_theta(t):
    """spiral angle of the aperture at time t."""
    j, p = grow_progress(t)
    if j == 0:
        return 0.0
    return TH[j - 1] + p * (TH[j] - TH[j - 1])


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)
