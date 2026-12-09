"""Timeline of the goldfish teaser (shared by scene.py and audio.py). All events on the 120 bpm grid.

Real schedule OURS[58] (koi pond): sizes 64, 128, 144, 160, 170, 196, 202, 256, hops at steps 11, 34, 36..40.
Bowl cross-section area is proportional to the latent side. Fish detail = sqrt(frontier(58)[step] / 128).
"""
import math

FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5

SIZES = [64, 128, 144, 160, 170, 196, 202, 256]
HOP_STEP = [11, 34, 36, 37, 38, 39, 40]
FRONTIER = [0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 5, 6, 6, 7, 7, 7, 9, 11, 12, 17, 18, 19, 24, 26, 31, 33,
            36, 40, 42, 47, 53, 57, 64, 69, 77, 89, 111, 128, 128, 128, 128, 128, 128]   # frontier(58), checked
R_MAX = 2.0
RB = [R_MAX * math.sqrt(s / SIZES[-1]) for s in SIZES]

T_LAND = [3.5, 7.0, 8.5, 9.5, 10.5, 11.5, 12.5]   # fish enters bowl j+1
FLIGHT = 0.5
T_LEAP = [t - FLIGHT for t in T_LAND]
T_BUMP = [[2.0, 2.5], [5.5, 6.0], [8.0], [9.0], [10.0], [11.0], [12.0]]   # glass tinks (fast hops: bump = leap)
T_PUSH0, T_PUSH1 = 13.0, 15.0                     # camera moves in on the finished fish
T_TURN0, T_TURN1 = 14.0, 15.0                     # happy turn in the big bowl
T_BACK0, T_BACK1 = 15.5, 17.25                    # pull back to the row
T_WAVE = [16.75 + 0.25 * k for k in range(8)]     # ripple across the bowls, small to big; last = 18.5 (tonic)
T_END = T_WAVE[-1]
T_FADE0, T_FADE1 = 19.5, 20.5

# time -> diffusion step (piecewise linear through the hops)
_TS = [(0.0, 0.0), (T_LAND[0], 11)] + [(T_LAND[j], HOP_STEP[j]) for j in range(1, 7)] + [(14.0, 46), (15.0, 49)]


def step_at(t):
    if t <= 0:
        return 0.0
    for (a, sa), (b, sb) in zip(_TS, _TS[1:]):
        if t <= b:
            return sa + (sb - sa) * (t - a) / (b - a)
    return 49.0


def detail(t):
    """0 (blob) .. 1 (finished fish) from the real frontier, interpolated between steps."""
    s = min(49.0, step_at(t))
    k = int(s)
    f = FRONTIER[k] + (FRONTIER[min(49, k + 1)] - FRONTIER[k]) * (s - k)
    return math.sqrt(f / 128.0)


def bowl_at(t):
    """index of the bowl the fish is in (or flying out of) at time t."""
    return sum(1 for tl in T_LAND if t >= tl)


if __name__ == "__main__":
    for t in (0, 1, 2, 3, 3.5, 5, 7, 8.5, 10.5, 12.5, 13.5, 14, 15):
        print(t, round(step_at(t), 1), round(detail(t), 3), bowl_at(t))
