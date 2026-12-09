"""Timeline of the planet teaser (shared by scene.py and audio.py). No text on screen. 120 bpm grid (beat 0.5 s).

Real schedule: OURS[35] (astronaut in dunes). Its 12 distinct latent sides are the 12 planet stages. Planet radius is
proportional to the side (smallest = 1 scene unit). Stage j also has detail level j (coarse to fine).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
IDX = 35


def _sizes():
    try:
        sys.path.insert(0, FT)
        from common import OURS                                   # noqa: E402
        out = []
        for n in OURS[IDX]:
            if not out or int(n) != out[-1]:
                out.append(int(n))
        return out
    except Exception:                                             # bpy venv has no scipy: use the stored copy
        return [64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256]


SIZES = _sizes()                                                  # 64 66 68 72 74 86 90 112 126 160 214 256
assert SIZES == [64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256], SIZES
R = [s / 64.0 for s in SIZES]
NST = len(SIZES)                                                  # 12 stages, 11 growths

FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5

# A: 0 .. 6.0  the small dusty rock tumbles, dust drifts toward it (music box)
# B: one growth per beat; a puff of dust falls in and lands on the beat, the planet grows a step
T_LAND = [6.0 + BEAT * j for j in range(NST - 1)]                # 6.0 .. 11.0; stage j+1 appears at T_LAND[j]
PUFF = 0.5                                                        # the puff falls for one beat before it lands
GROW = 0.24                                                       # radius eases to the new size (with overshoot)
LVL = 0.40                                                        # detail level eases up over this time
# C: reveal. Day turns to night (the star swings behind the planet), the city lights switch on, the moon passes
T_SUN0, T_SUN1 = 11.5, 13.5
T_CITY0, T_CITY1 = 12.0, 13.5                                     # cities switch on, one sparkle per eighth
T_MOON = 13.5                                                     # the moon crosses in front of the planet
# D: the ladder. Pull back; the 11 earlier stages pop up in a row, small to big, one per eighth
T_D0, T_D1 = 14.0, 15.25                                          # camera pull back, the star swings to the side
T_POP = [14.5 + 0.25 * k for k in range(NST - 1)]                 # stage k pops at T_POP[k] (14.5 .. 17.0)
POP = 0.32
T_RES = 18.5                                                      # last strum: a glow wave runs small to big
T_FADE0, T_FADE1 = 19.5, 20.5


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)
