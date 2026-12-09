"""Timeline of the 3D snowflake teaser (c1), shared by make_flakes.py, scene.py and audio.py.

No text on screen. Mountain lake (cinematic 50), real schedule OURS[50]: 64 until step 28, then 14 growths at steps
29, 31, 35..46 (66, 68, 72, 82, 92, 102, 112, 114, 122, 144, 164, 172, 194, 256). The flake radius is proportional to
the latent side (stage 0 = radius 1). Music at 120 bpm (beat 0.5 s, eighth 0.25 s); every event sits on that grid.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))          # 1230
BEAT, EIGHTH = 0.5, 0.25

SIZES = [64, 66, 68, 72, 82, 92, 102, 112, 114, 122, 144, 164, 172, 194, 256]
STEPS = [0, 29, 31, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]   # sampler step at which each size starts
R = [s / 64.0 for s in SIZES]           # flake radius per stage (scene units)
NST = len(SIZES)                         # 15 stages, 14 growths

# A: the tiny hexagon floats and turns in the night (12 beats); twinkles on beats
T_TWINKLE = [2.0, 4.0, 5.5]
# B: 14 growths, one per eighth; growth j (stage j -> j+1) lands at T_LAND[j]
T_LAND = [6.0 + EIGHTH * j for j in range(NST - 1)]   # 6.0 .. 9.25
G_DUR = 0.22                                           # the new stage eases out from the old radius over this time
# C: a slow turn that catches the light (4 beats); the glint peaks on beat 21 (10.5 s)
T_TURN0, T_TURN1 = 9.5, 11.5
T_GLINT = 10.5
# D: the ladder. 11.5..13.0 the big flake drifts to the right end of the row while the camera widens;
#    from 13.0 the 14 inner stages leave its centre one per eighth (largest first) and land 3 eighths later
T_D0, T_D1 = 11.5, 13.0
T_OUT = [13.0 + EIGHTH * k for k in range(NST - 1)]   # k = 0 -> stage 13 ... k = 13 -> stage 0
OUT_DUR = 0.75                                         # lands on the grid (13.75 .. 17.0)
T_FINAL = 18.5                                         # last big moment: the tune resolves, the largest flake flashes
T_FADE0, T_FADE1 = 19.5, 20.5


def landed(t):
    """number of growths that have landed at time t (= current stage in A..C)."""
    return sum(1 for tl in T_LAND if t >= tl)
