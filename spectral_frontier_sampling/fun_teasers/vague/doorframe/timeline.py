"""Timeline of the doorframe teaser (shared by make_textures.py, scene.py and audio.py). No text on screen.

Climber on a ridge (cinematic 14), real schedule OURS[14]: 64 for steps 0..19, 74 for 20..34, then 78, 84, 92, 102 at
steps 35..38, a hold at 39..40, then 110, 132, 156, 180, 214, 256 at steps 41..46. One pencil mark per size; its height
is proportional to the latent side. Next to each mark a taped drawing shows the real x0-hat of the step the mark was
made (the last one shows the real final image). While the size holds, the drawing is redone at the same mark (a new
paper taped over the old one) and no new mark comes. 120 bpm: beat 0.5 s, every event on the eighth grid.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5

SIZES = [64, 74, 78, 84, 92, 102, 110, 132, 156, 180, 214, 256]
MARK_STEP = [0, 20, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46]


def step_time(k):
    """time of sampler step k from step 35 on: one step per beat (steps 0..34 are compressed into the intro)."""
    return 8.5 + BEAT * (k - 35)


T_MARK = [1.0, 5.5] + [step_time(k) for k in MARK_STEP[2:]]      # 1.0, 5.5, 8.5, 9.0, 9.5, 10.0, 11.5 .. 14.0
MARK_DUR = 0.2                                                 # the pencil line draws in 0.2 s

# papers: (mark index, sampler step or "final", time it lands). Re-tapes at the same mark during the holds.
PAPERS = [
    (0, 0, 1.5), (0, 7, 2.5), (0, 13, 3.5), (0, 19, 4.5),
    (1, 20, 6.0), (1, 27, 7.0), (1, 34, 8.0),
    (2, 35, 8.75), (3, 36, 9.25), (4, 37, 9.75), (5, 38, 10.25),
    (5, 40, 11.0),                                             # hold at 102 (steps 39, 40): redone, no new mark
    (6, 41, 11.75), (7, 42, 12.25), (8, 43, 12.75), (9, 44, 13.25), (10, 45, 13.75),
    (11, "final", 14.25),
]
PAPER_DUR = 0.22                                               # swing-in time; it lands at the given time

# ending: pull back to the whole doorframe, afternoon light, a glint runs over the drawings small to big
T_PULL0, T_PULL1 = 14.5, 17.5
T_GLINT = [15.0 + 0.25 * k for k in range(12)]                 # 15.0 .. 17.75, one per eighth
T_RESOLVE = 18.5
T_FADE0, T_FADE1 = 19.5, 20.5

# geometry (metres). Mark height = 1.68 m * side / 256 (64 -> 0.42 m). Paper side = 7 cm * side / 64.
MARK_H = [1.68 * s / 256 for s in SIZES]
PAPER_W = [0.07 * s / 64 for s in SIZES]
CASING_X0, CASING_X1 = 0.0, 0.09                               # front casing of the right jamb
PAPER_X0, PAPER_GAP = 0.15, 0.035


def paper_x():
    xs, x = [], PAPER_X0
    for w in PAPER_W:
        xs.append(x + w / 2)
        x += w + PAPER_GAP
    return xs


PAPER_XC = paper_x()


def marks_drawn(t):
    return sum(1 for tm in T_MARK if t >= tm)
