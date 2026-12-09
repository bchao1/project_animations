"""Timeline of the glassblowing teaser (shared by make_textures.py, scene.py and audio.py). No text on screen.

Astronaut in the dunes (cinematic 35), real schedule OURS[35]: side 64 until step 37, then one growth per step at
steps 38..48 (66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256). Bubble diameter is proportional to the latent side.
The pattern in the glass keeps detail only up to the real spectral frontier of each step (common.frontier(35)).
Music at 120 bpm (beat 0.5 s, eighth 0.25 s); every event sits on that grid.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5
IDX = 35

SIZES = [64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256]
BORN = [37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48]          # step whose pattern each size shows
S = [s / 64.0 for s in SIZES]                                    # bubble diameter in scene units (smallest = 1)

# A: the hot gather alone on the pipe end, its pattern runs steps 0..37 (size stays 64)
T_A0, T_A1 = 0.0, 5.6
# B: 11 breaths, one per beat; the bubble swells over G_DUR and lands on the beat
G_DUR = 0.42
T_LAND = [6.0 + BEAT * j for j in range(11)]                   # 6.0 .. 11.0
T_GROW = [t - G_DUR for t in T_LAND]
# C: the pipe swings down, gravity draws the bubble into a vase, it cools to clear; crack-off onto the table
T_C0 = 11.0
T_SW0, T_SW1 = 11.5, 12.5                                     # swing to vertical (beats 23..25)
T_MO0, T_MO1 = 11.75, 13.0                                    # bubble -> vase shape
T_COOL1 = 13.25                                               # fully cool (clear) by here
T_LOW0, T_LOW1 = 12.25, 13.25                                 # the hanging vase lowers to just above the table
T_CRACK = 13.5                                                # tap: crack-off (beat 27)
T_DROP = 13.75                                                # vase lands on the table (eighth)
T_LIFT0, T_LIFT1 = 13.75, 14.6                                # the pipe lifts away
# D: the ladder. The 11 earlier pieces appear on the table to the left, smallest first, one per eighth
T_D0 = 14.0
T_SHOW = [14.5 + 0.25 * k for k in range(11)]                  # piece k (size SIZES[k]) appears; last at 17.0
SHOW_DUR = 0.25
T_GLINT = 18.5                                                 # last chord: a glint runs along the row, small to big
T_FADE0, T_FADE1 = 19.5, 20.5


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def pattern_step(t):
    """pattern step of the main piece: 0..37 eased over A, then BORN[j] after each landing, final (49) from C on."""
    if t < T_LAND[0]:
        x = clamp((t - T_A0 - 0.3) / (T_A1 - T_A0 - 0.3))
        return int(round(37 * x ** 0.85))
    if t < T_C0 + 0.25:
        return BORN[landed(t)]
    return 49


def landed(t):
    """number of growths that have landed at time t."""
    return sum(1 for tl in T_LAND if t >= tl)
