"""Timeline of the sunflower teaser (shared by scene.py and audio.py). All times sit on the 120 bpm grid.

No text on screen. Climber (cinematic 14), real schedule OURS[14]: 64 until step 19, then growths at steps
20, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46 (sides 74, 78, 84, 92, 102, 110, 132, 156, 180, 214, 256).
The seed-head radius is proportional to the latent side (side 64 = radius 1). The long wait between step 20 and
step 35, and the short rest between step 38 and step 41, become musical rests.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 74, 78, 84, 92, 102, 110, 132, 156, 180, 214, 256]
STEPS = [0, 20, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46]          # step at which each size starts
R = [s / 64.0 for s in SIZES]                                  # head radius per stage (1 .. 4)

# A: the first coarse disc forms, seed by seed, in golden-angle order. A bee flies in and lands.
T_SEED0, T_SEED1 = 0.5, 3.0
T_BEE_LAND = 3.5
# B: 11 growths. Each ring of new seeds sweeps out and lands on a beat.
T_LAND = [4.0, 6.0, 6.5, 7.0, 7.5, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0]
G_LEAD = 0.32                                                  # the ring starts this long before its beat
# C: petals unfold in 8 groups, one group per eighth. The bee takes off.
T_PETAL = [11.5 + 0.25 * k for k in range(8)]                  # 11.5 .. 13.25
PETAL_DUR = 0.75
T_BEE_OFF = 12.5
# D: top-down view of the full spiral
T_C0 = 11.0
T_TOP0, T_TOP1 = 13.5, 15.5
# E: pull back to the full flower in a field at golden hour; the tune resolves at T_HOP
T_E0, T_E1 = 15.5, 18.5
T_HOP = 18.5
T_FADE0, T_FADE1 = 19.5, 20.5


def landed(t):
    """number of growths that have landed at time t."""
    return sum(1 for tl in T_LAND if t >= tl)
