"""Timeline + shell plan of the nautilus teaser (shared by scene.py and audio.py). No text on screen.

Jellyfish prompt (54), real schedule OURS[54]: side 64 for steps 0..40, then one growth per step at steps 41..48
(72, 80, 104, 112, 144, 188, 222, 256). The shell is a logarithmic spiral r = exp(B * theta). The aperture radius is
proportional to the latent side, so growth j moves the aperture by d_theta = ln(n_{j+1} / n_j) / B.
Ridge detail follows the real frontier (last emerged ring) of the same run: coarse first, fine last.
Music: 120 bpm (beat 0.5 s, eighth 0.25 s). Every event sits on that grid.
"""
import math

FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 72, 80, 104, 112, 144, 188, 222, 256]          # OURS[54] distinct sides
STEPS = [40, 41, 42, 43, 44, 45, 46, 47, 48]                 # step where each size is first used (64 = 0..40)
FRONTIER = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 6, 7, 7, 7, 9, 10, 10, 12, 13, 15, 17, 20,
            21, 24, 29, 32, 34, 38, 44, 48, 54, 62, 71, 83, 97, 128, 128, 128, 128]   # frontier(54), common.py

# ---- shell geometry (units: aperture radius of the hatchling = 1)
W = 3.0                                     # whorl expansion: radius x3 per turn (real nautilus ~ 3)
B = math.log(W) / (2 * math.pi)
K, KZ = 0.62, 0.56                          # tube cross-section: radial and lateral semi-axes / R
TAU = 0.035                                 # wall thickness / R
TH0 = 0.0                                   # aperture of the hatchling (R = 1)
TH = [TH0 + math.log(n / 64) / B for n in SIZES]              # aperture angle after growth j (TH[0] = start)
THS = TH0 - 13.0                            # start of the spiral (tiny protoconch, R = 0.10)
SEPTA_H = [TH0 - 0.8 - 0.87 * (6 - i) for i in range(7)]      # 7 hatchling septa (real hatchlings have about 7)
SEPTA = SEPTA_H + TH[:8]                    # + one new septum at each old aperture
CHAMBERS = [(THS, SEPTA[0])] + [(SEPTA[i], SEPTA[i + 1]) for i in range(len(SEPTA) - 1)] + [(SEPTA[-1], TH[8])]

# ---- times
# A: the hatchling alone in the dark ocean; its surface detail grows in (steps 0..40)
T_A0, T_A1 = 0.0, 5.5
# B: 8 growths, one per beat; growth j lands on beat 12 + j
G_DUR = 0.42
T_LAND = [6.0 + BEAT * j for j in range(8)]                   # 6.0 .. 9.5
T_GROW = [t - G_DUR for t in T_LAND]
# C: the slow turn; the near half of the shell dissolves (from the rim inward)
T_C0 = 10.0
T_TURN0, T_TURN1 = 10.0, 14.0
T_DIS0, T_DIS1 = 11.5, 13.5
# D: the cut-away. Chambers light up from the inside, small to big, one per eighth
T_LIT = [14.0 + 0.25 * k for k in range(len(CHAMBERS))]      # 16 chambers: 14.0 .. 17.75
T_RES = 18.0                                                 # the tune resolves, all chambers swell
T_FADE0, T_FADE1 = 19.5, 20.5


def step_at(t):
    """denoising step shown at time t (float): 0..40 during A, 40 + j at landing j."""
    if t < T_A1:
        x = min(1.0, max(0.0, (t - 0.3) / (T_A1 - 0.3)))
        return 40.0 * x ** 0.85
    if t < T_LAND[0]:
        return 40.0 + (t - T_A1) / (T_LAND[0] - T_A1)      # step 41 arrives with growth 0
    for j in range(1, 8):
        if t < T_LAND[j]:
            return 41 + (j - 1) + (t - T_LAND[j - 1]) / BEAT
    return min(49.0, 48 + (t - T_LAND[7]) / BEAT)


def detail(t):
    """log2(frontier) at time t, 0..7 (ring 128 = 7)."""
    s = step_at(t)
    i = int(math.floor(s))
    f = s - i
    a = math.log2(max(1, FRONTIER[min(i, 49)]))
    b = math.log2(max(1, FRONTIER[min(i + 1, 49)]))
    return a + (b - a) * f


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)
