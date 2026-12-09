"""Timeline of the snowglobes teaser (shared by make_textures.py, scene.py and audio.py). No text on screen.

Mountain lake (cinematic 50), real schedule OURS[50]: 64 until step 28, then growths at steps 29, 31, 35, 36 ... 46
to the 15 sizes 64 66 68 72 82 92 102 112 114 122 144 164 172 194 256. Globe size is proportional to the latent side.
120 bpm grid (beat 0.5 s, eighth 0.25 s). Every event below sits on that grid.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 66, 68, 72, 82, 92, 102, 112, 114, 122, 144, 164, 172, 194, 256]
BORN = [0, 29, 31, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]     # step where each size starts (OURS[50])
NG = len(SIZES)                                                         # 15 globes, 14 growths
S = [n / 64.0 for n in SIZES]                                           # globe scale (smallest = 1)

# A: the small globe alone on the sill; its snow settles, its picture comes out of noise (steps 0..28)
T_A0, T_A1 = 0.0, 5.6
# B: 14 growths, one per beat; a bigger dome lowers over the old globe like a bell jar
G_DUR = 0.42
T_LAND = [6.0 + BEAT * j for j in range(NG - 1)]                       # 6.0 .. 12.5
T_GROW = [t - G_DUR for t in T_LAND]
# C: the big globe: picture keeps sharpening on the eighths (steps 46 -> 49), a shake, the final picture, a wave
T_C0 = 12.5
T_STEP = [(12.5, 46), (12.75, 47), (13.0, 48), (13.25, 49)]             # (time, x0 step) on the big backdrop
T_SHAKE0, T_SHAKE1 = 13.0, 13.75                                        # wobble at 4 Hz (eighths)
T_FINAL = 13.5                                                          # final picture under the flurry, a bell ting
T_WAVE0, T_WAVE1 = 13.75, 14.25                                         # snowman waves (two eighth swings)
# D: the ladder. The nested stack hops left out of the big globe, leaving one globe per eighth on the sill
T_HOP = [14.5 + 0.25 * k for k in range(NG - 1)]                         # hop k: stack 0..13-k leaves globe 14-k
HOP_DUR = 0.25                                                          # lands on the next eighth (14.75 .. 18.0)
T_STRUM = 18.5                                                          # snow swirls in every globe, the tune resolves
T_WINK0, T_WINK1 = 19.0, 19.3                                           # the big snowman winks on beat 38
T_FADE0, T_FADE1 = 19.5, 20.5


def picture_step0(t):
    """backdrop step of the smallest globe during A (0..28), eased so the early blobs pass quickly."""
    x = min(1.0, max(0.0, (t - T_A0 - 0.3) / (T_A1 - T_A0 - 0.3)))
    return int(round(28 * x ** 0.85))


def landed(t):
    """number of growths that have landed at time t (= index of the outer globe in A..C)."""
    return sum(1 for tl in T_LAND if t >= tl)
