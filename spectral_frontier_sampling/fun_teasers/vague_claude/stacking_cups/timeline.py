"""Timeline and cup shape of the stacking-cups teaser (shared by make_textures.py, scene.py and audio.py).

No text on screen. Climber on a ridge (cinematic 14), real schedule OURS[14]: 64 for steps 0..19, then
74 (step 20), 78 (35), 84 (36), 92 (37), 102 (38), 110 (41), 132 (42), 156 (43), 180 (44), 214 (45), 256 (46..49).
Cup k has height and radius proportional to its latent side SIZES[k] (smallest cup = 1 unit tall).
120 bpm grid: beat 0.5 s, eighth 0.25 s. Every event sits on the grid.
"""
import math

FPS = 60
DUR = 20.5
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5

IDX = 14
SIZES = [64, 74, 78, 84, 92, 102, 110, 132, 156, 180, 214, 256]
H = [s / 64.0 for s in SIZES]                        # cup heights in scene units
NC = len(SIZES)
# sticker step of each cup: cup 0 runs steps 0..19 in the intro and keeps step 19; cup k >= 1 shows the step where
# its size starts; cup 11 shows the final image after the reveal
BORN = [19, 20, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46]

# A: the tiny cup alone on the mat; its sticker comes out of noise (steps 0..19). It rocks on every other beat.
T_A0, T_A1 = 0.0, 5.75
T_ROCK = [1.0, 2.0, 3.0, 4.0, 5.0]                   # a rock (tilt and back) starts on these beats
T_BLINK_A = 3.5                                       # blink on beat 7 (0.15 s)
# B: 11 growths, one per beat. Cup j+1 flies in, flips over in the air and lands upside down over cup j.
G_DUR = 0.5                                           # each flight starts on the beat before its landing
T_LAND = [6.0 + BEAT * j for j in range(11)]          # 6.0 .. 11.0
T_GROW = [t - G_DUR for t in T_LAND]
# C: the big cup spins once; the sticker turns into the final image while it faces away; a blink on beat 26
T_SP0, T_SP1 = 11.5, 12.5
T_SWAP = 12.0
T_BLINK_C = 13.0
# D: the ladder as a tower. The big cup hops from the nest spot to the tower spot (13.5 -> 14.0). Then the cups pop
# out one by one, biggest first, one lift per eighth, and land on top of the tower 2 eighths later.
T_D0, T_BASE = 13.5, 14.0
FLY = 0.5
T_LIFT = {k: 14.0 + 0.25 * (10 - k) for k in range(11)}   # cup 10 lifts at 14.0 ... cup 0 at 16.5
T_TOP = {k: T_LIFT[k] + FLY for k in range(11)}            # lands on the tower: 14.5 ... 17.0
T_TOP[11] = T_BASE
T_SWAY0, T_SWAY1 = 17.5, 18.25                        # the tower sways once (beat 35)
T_STRUM = 18.5                                         # last strum: the tiny top cup winks, a squash wave
T_FADE0, T_FADE1 = 19.5, 20.5

XN = 7.0                                               # nest spot (A..C); the tower is built at x = 0


def sticker_step0(t):
    """sticker step of cup 0 during A (0..19), eased so the early near-identical blurs pass quickly."""
    x = min(1.0, max(0.0, (t - 1.2) / (T_A1 - 0.4 - 1.2)))
    return int(round(19 * x ** 0.8))


def noise_mix0(t):
    """0 = the real noisy x_t at step 0, 1 = clean x0-hat (the sticker comes out of noise over 0..1.4 s)."""
    x = min(1.0, max(0.0, t / 1.4))
    return 0.3 + 0.7 * x * x * (3 - 2 * x)


def landed(t):
    return sum(1 for tl in T_LAND if t >= tl)


# ------------------------------------------------------------------ cup shape (unit height, upside down: rim at z=0)
A_RIM = 0.68          # rim radius (open end, on the floor)
TAPER = math.radians(2.5)
RC = 0.085            # corner radius at the closed top
WALL = 0.018          # wall thickness


def _shape():
    s = math.tan(TAPER)
    ca, sa = math.cos(TAPER), math.sin(TAPER)
    cz = 1.0 - RC
    cx = A_RIM - s * (cz + RC * sa) - RC * ca
    return s, ca, sa, cx, cz


def profile(n=160):
    """outer profile from the rim (r = A_RIM, z = 0) up the side, round the corner, to the top centre (0, 1).
    Returns a list of (arc fraction, r, z), arc fraction 0 at the rim and 1 at the top centre."""
    s, ca, sa, cx, cz = _shape()
    jr, jz = cx + RC * ca, cz + RC * sa                 # junction of the side and the corner arc
    L1 = math.hypot(A_RIM - jr, jz)
    L2 = RC * (math.pi / 2 - TAPER)
    L3 = cx
    L = L1 + L2 + L3
    pts = []
    for i in range(n + 1):
        d = L * i / n
        if d <= L1:
            f = d / L1
            r, z = A_RIM + (jr - A_RIM) * f, jz * f
        elif d <= L1 + L2:
            a = TAPER + (d - L1) / RC
            r, z = cx + RC * math.cos(a), cz + RC * math.sin(a)
        else:
            r, z = max(0.0, cx - (d - L1 - L2)), 1.0
        pts.append((d / L, r, z))
    return pts


def radius_at(z):
    """outer radius at height z in [0, 1] (unit cup)."""
    s, ca, sa, cx, cz = _shape()
    jz = cz + RC * sa
    if z <= jz:
        return A_RIM - s * z
    z = min(z, 1.0)
    return cx + math.sqrt(max(0.0, RC * RC - (z - cz) ** 2))


def rest_height(k):
    """height above the top of cup k+1's base where upside-down cup k rests on cup k+1's closed top. The inner rim
    of cup k (radius (A_RIM - WALL) H[k]) sits on cup k+1's rounded corner if it is wider than the flat top."""
    rin = (A_RIM - WALL) * H[k]
    s, ca, sa, cx, cz = _shape()
    Hb = H[k + 1]
    if rin <= cx * Hb:
        return Hb
    lo, hi = cz + RC * sa - 0.2, 1.0                     # radius falls as z rises on the upper part
    lo = max(0.0, lo)
    for _ in range(50):
        m = 0.5 * (lo + hi)
        if radius_at(m) * Hb > rin:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi) * Hb


def tower_z():
    """base height of each cup in the finished tower (cup 11 at 0)."""
    z = [0.0] * NC
    for k in range(NC - 2, -1, -1):
        z[k] = z[k + 1] + rest_height(k)
    return z


TZ = tower_z()
TOWER_H = TZ[0] + H[0]

if __name__ == "__main__":
    print("tower base heights", [round(v, 2) for v in TZ], "height", round(TOWER_H, 2))
    print("rest sinks", [round(H[k + 1] - rest_height(k), 3) for k in range(NC - 1)])
    for k in range(NC - 1):
        s = SIZES[k] / SIZES[k + 1]
        print(k, "nest gap side", round((1 - s) * A_RIM - WALL, 3), "top", round(1 - s - WALL, 3))
