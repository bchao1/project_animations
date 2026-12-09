"""Timeline of the 3D sunflower teaser (shared by scene.py and audio.py). No text on screen.

Real schedule: OURS[14] (climber on a ridge), latent side per step. Distinct sides:
64 74 78 84 92 102 110 132 156 180 214 256 (11 growths, at steps 20, 35..38, 41..46).
The sunflower head radius is proportional to the side (side 64 = radius 1). Seeds sit on the golden-angle spiral,
seed n at radius C_SEED * sqrt(n + 0.5), so the seed count at a stage is proportional to the side squared.
Grid: 120 bpm (beat 0.5 s, eighth 0.25 s). Every event below sits on that grid.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5
EIGHTH = 0.25

SIZES = [64, 74, 78, 84, 92, 102, 110, 132, 156, 180, 214, 256]
R = [s / 64.0 for s in SIZES]                   # head radius per stage (scene units)
N0 = 120                                         # seeds in the bud (stage 0)
NSEED = [int(round(N0 * r * r)) for r in R]      # seeds shown at each stage: 120 ... 1920
C_SEED = 1.0 / N0 ** 0.5                         # spiral constant: seed n at radius C_SEED * sqrt(n + 0.5)

# A: the tiny green bud alone, the bee floats by, dew glints (12 beats)
T_A0, T_A1 = 0.0, 6.0
T_BEE_IN, T_BEE_OUT = 1.0, 5.5                   # bee drifts in on beat 2, leaves on beat 11
# B: 11 growths, one per beat; a new ring of seeds ripples out at the rim and lands on the beat
T_LAND = [6.0 + BEAT * j for j in range(11)]     # 6.0 .. 11.0
RIPPLE = 0.22                                    # the ring sweeps out over the last 0.22 s before the beat
# C: reveal. Petals unfold around the full head (beats 23..25), the bee comes back and lands on beat 26
T_PET0, T_PET1 = 11.5, 12.5
PET_DUR = 0.6
T_BEE2_IN, T_BEE_LAND = 12.0, 13.0
# D: the ladder. Camera turns face-on; the 12 stages light up from the centre out, one per eighth
T_FACE0, T_FACE1 = 13.5, 14.5
T_BAND = [14.5 + EIGHTH * k for k in range(12)]  # 14.5 .. 17.25
T_PULL0, T_PULL1 = 17.5, 18.5                    # pull back to the flower against the sunset
T_HIT = 18.5                                     # last strum, the tune resolves on the tonic
T_FADE0, T_FADE1 = 19.5, 20.5                    # cosine fade


def landed(t):
    """number of growths that have landed at time t."""
    return sum(1 for tl in T_LAND if t >= tl)


def seed_birth(n):
    """time seed n pops in (-1 for the bud). Within a growth the ring sweeps out from its inner edge to its rim."""
    if n < NSEED[0]:
        return -1.0
    for j in range(11):
        if n < NSEED[j + 1]:
            u = (n - NSEED[j]) / (NSEED[j + 1] - NSEED[j])
            return T_LAND[j] - RIPPLE + RIPPLE * u
    return 1e9


def band(n):
    """stage index of seed n (0 = bud ... 11 = last ring)."""
    for k, m in enumerate(NSEED):
        if n < m:
            return k
    return 11
