"""Timeline of the hermit crab teaser (shared by scene.py and audio.py). 120 bpm: beat 0.5 s, eighth 0.25 s.

No text on screen. Real schedule OURS[99] (beach umbrella): latent side 64 until step 40, then one growth per step at
steps 40..48 (68, 76, 90, 104, 120, 138, 180, 214, 256). There are 10 shells, one per distinct size. Shell height is
proportional to the latent side, and the crab is scaled with its shell.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5
EIGHTH = 0.25

SIZES = [64, 68, 76, 90, 104, 120, 138, 180, 214, 256]
H = [s / 64.0 for s in SIZES]
G = len(SIZES) - 1                                     # 9 growths

# A: intro, the tiny crab in the tiny shell (12 beats)
T_RISE0, T_RISE1 = 0.55, 1.0                           # the crab climbs out of its shell, lands on beat 2
T_BLINKS = [2.0, 4.5, 12.0]                            # blinks (beats 4, 9 and after the wave)
T_LOOK_L = (2.5, 3.0)                                  # eyes swivel to the left (beat 5 .. 6)
T_LOOK_R = (3.5, 4.0)                                  # then to the right, at the next shell (beat 7 .. 8)
T_SNIP = [5.0, 5.25]                                   # two claw snips (beat 10 and its eighth)
# B: growths. Growth j moves the crab from shell j to shell j + 1 and lands on beat 12 + j.
T_LAND = [6.0 + BEAT * j for j in range(G)]           # 6.0 .. 10.0
T_SQ = [t - EIGHTH for t in T_LAND]                    # the old shell squeezes on the eighth before ("too tight")
HOP = 0.22                                             # hop out, fly, back into the next shell
T_HOP = [t - HOP for t in T_LAND]
# shell i (i >= 2) rolls in from the right and stops on the eighth before the crab jumps into it
ROLL = 0.5
T_ROLL_END = {i: T_SQ[i - 1] for i in range(2, G + 1)}
L = T_LAND[-1]                                         # 10.0
# C: in the big shell the crab waves its big claw (eighths 10.5 .. 11.5), then a blink at 12.0
T_WAVE0, T_WAVE1 = 10.5, 12.0
# D: the ladder. The camera pulls back and turns to show the trail of shells, small to big, the crab at the end.
T_PULL0, T_PULL1 = 12.5, 14.5
T_GLINT = [14.5 + EIGHTH * k for k in range(G + 1)]    # each shell glints in turn, small to big (14.5 .. 16.75)
T_CHEER = 17.0                                         # the crab raises both claws (beat 34)
T_STRUM = 18.0                                         # resolving strum, a little hop, foam washes in (beat 36)
T_FOAM0, T_FOAM1 = 16.5, 18.0
T_FADE0, T_FADE1 = 19.5, 20.5


def landed(t):
    """number of growths that have landed at time t."""
    return sum(1 for tl in T_LAND if t >= tl)
