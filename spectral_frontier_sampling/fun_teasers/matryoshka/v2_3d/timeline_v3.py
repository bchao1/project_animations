"""Timeline of the v3 3D nesting-doll teaser (v3 = v2 with every event on the 120 bpm beat grid, a closing phrase and a
2 s tail; frames before 11.0 s are the same as v2) (shared by scene_v2.py, make_textures.py and audio_v2.py).

No text on screen. Astronaut in the dunes (cinematic 35), real schedule OURS[35]: 64 until step 37, then one growth per
step at steps 38..48 (66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256). Doll height is proportional to the latent side.
The music runs at 120 bpm (beat 0.5 s); every doll lands on a beat.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256]
BORN = [37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48]          # step whose x0-hat the doll's belly shows

# A: the small doll alone in the dark, its belly runs steps 0..37
T_A0, T_A1 = 0.0, 5.6
# B: 11 growths (doll j+1 closes around doll j), one per beat
G_DUR = 0.42
T_LAND = [6.0 + BEAT * j for j in range(11)]                   # 6.0 .. 11.0
T_GROW = [t - G_DUR for t in T_LAND]
# C: the finished doll twirls; the belly turns into the final image while its back faces us; a wink
T_C0 = 11.0
T_TW0, T_TW1 = 11.5, 12.5                                     # twirl over beats 23..25
T_SWAP = 0.5 * (T_TW0 + T_TW1)
T_WINK0, T_WINK1 = 12.95, 13.2                                # wink on beat 26
# D: the ladder. The big doll lands on the floor, opens, the 11 inner dolls pop out one by one into a row
T_D0, T_D1 = 13.5, 14.0                                        # descend, land on the downbeat 14.0
T_LID0, T_LID1 = 14.0, 14.4                                    # lid opens
T_OUT = [14.5 + 0.25 * k for k in range(11)]                   # one per eighth; k = 0 -> doll 10 ... k = 10 -> doll 0
OUT_DUR = 0.75                                                 # lands 3 eighths later, on the grid
T_CLOSE0, T_CLOSE1 = 17.8, 18.0                                # lid shuts on beat 36
T_HOP = 18.5                                                   # last strum, the tune resolves
T_FADE0, T_FADE1 = 19.5, 20.5


def belly_step_doll0(t):
    """belly step of the small doll during A (0..37), eased so the early blobs pass quickly."""
    x = min(1.0, max(0.0, (t - T_A0 - 0.3) / (T_A1 - T_A0 - 0.3)))
    return int(round(37 * x ** 0.85))


def landed(t):
    """number of growths that have landed at time t."""
    return sum(1 for tl in T_LAND if t >= tl)
