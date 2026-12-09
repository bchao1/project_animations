"""Timeline of the hermit crab teaser (shared by make_textures.py, scene.py and audio.py). All times in seconds.

No text on screen. Beach prompt (cinematic 99), real schedule OURS[99]: 64 until step 39, then one growth per step at
steps 40..48 (68, 76, 90, 104, 120, 138, 180, 214, 256). Shell size is proportional to the latent side.
Music: 120 bpm (beat 0.5 s, eighth 0.25 s). Every event below sits on the eighth grid.
"""
FPS = 60
DUR = 20.0
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5
IDX = 99

SIZES = [64, 68, 76, 90, 104, 120, 138, 180, 214, 256]
BORN = [39, 40, 41, 42, 43, 44, 45, 46, 47, 48]         # step whose x0-hat the shell's little painting shows
NSH = len(SIZES)
H = [s / 64.0 for s in SIZES]                             # shell size in scene units (smallest = 1)

# A: the tiny shell on the wet sand; the crab peeks out; the painting on its shell comes out of the blur (steps 0..39)
T_EYES = 1.0                                              # eye stalks pop up
T_PEEK = 1.5                                              # claws and legs come out
T_BLINK = (2.5, 3.25)
T_LOOK = 3.0                                              # looks at the next shell
# B: 9 moves, one per 2 beats. Move j (shell j -> j+1) starts at T_MOVE[j]:
#   +0.00 tell (the shell is too tight: the shell rocks, the crab squeezes)   +0.25 pops out and scuttles sideways
#   +0.75 backs into the bigger shell (landing)
T_MOVE = [4.0 + 1.0 * j for j in range(NSH - 1)]          # 4.0 .. 12.0
TELL, OUT, LAND = 0.0, 0.25, 0.75
T_OUT = [t + OUT for t in T_MOVE]
T_LAND = [t + LAND for t in T_MOVE]                       # 4.75 .. 12.75
# C: pull back to the row of left-behind shells, small to big; a glint runs along them, one per eighth
T_PULL0, T_PULL1 = 13.0, 15.0
T_GLINT = [15.0 + 0.25 * k for k in range(NSH)]           # 15.0 .. 17.25
T_WAVE = 18.0                                             # the crab waves its big claw; the tune resolves
T_FADE0, T_FADE1 = 19.0, 20.0


def paint_step0(t):
    """painting step of the first shell during A (0..39), eased so the early blobs pass quickly."""
    x = min(1.0, max(0.0, (t - 0.3) / (T_MOVE[0] - 0.3)))
    return int(round(39 * x ** 0.8))


def home(t):
    """index of the shell the crab is in (or last left) at time t."""
    return sum(1 for tl in T_LAND if t >= tl)


def moving(t):
    """move index j if the crab is between shells at time t, else None."""
    for j, t0 in enumerate(T_OUT):
        if t0 <= t < T_LAND[j]:
            return j
    return None


def crab_size(t):
    """crab size (scene units, 1 = fits the first shell). It grows all the time: from 0.92 x its shell when it lands to
    the size of the next shell when it must move (a little too big for the old one: the tell)."""
    keys = [(0.0, 0.92 * H[0]), (T_MOVE[0], H[1])]
    for j in range(NSH - 1):
        keys.append((T_LAND[j], max(keys[-1][1], 0.92 * H[j + 1])))
        if j + 1 < NSH - 1:
            keys.append((T_MOVE[j + 1], H[j + 2]))
    keys.append((T_PULL1, 0.97 * H[-1]))
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, sa), (tb, sb) in zip(keys, keys[1:]):
        if t < tb:
            return sa + (sb - sa) * (t - ta) / (tb - ta)
    return keys[-1][1]
