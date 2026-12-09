"""Timeline of the snowflake teaser (shared by flake.py, scene.py and audio.py). No text on screen.

Real schedule: OURS[50] (mountain lake), latent side per step. It stays at 64 for steps 0..28, then grows at steps
29, 31, 35, 36, ..., 46 to 66, 68, 72, 82, 92, 102, 112, 114, 122, 144, 164, 172, 194, 256 (checked against
../../common.py by check_schedule()). Flake radius is proportional to the latent side (64 -> radius 1).
Music: 120 bpm, beat 0.5 s. From 4.0 s on, one denoising step per beat: step s sits on t = 4.0 + 0.5 (s - 28),
so each growth lands on its own step's beat and the steps with no growth (30, 32, 33, 34) are quiet beats.
"""
FPS = 60
DUR = 20.0
NFRAMES = int(round(DUR * FPS))
BEAT = 0.5

OURS50 = [64] * 29 + [66, 66, 68, 68, 68, 68, 72, 82, 92, 102, 112, 114, 122, 144, 164, 172, 194, 256, 256, 256, 256]
GROW_STEPS = [k for k in range(1, 50) if OURS50[k] != OURS50[k - 1]]           # 29, 31, 35..46
SIZES = [64] + [OURS50[k] for k in GROW_STEPS]                                  # 15 sizes, 64 .. 256

# A: the tiny hexagon in the dark; it sharpens from a soft disc into a crisp plate (steps 0..28)
T_A0, T_A1 = 0.0, 4.0
# B: one step per beat; each growth starts one eighth before its beat and lands on it
T_STEP0 = 4.0


def t_step(s):
    return T_STEP0 + BEAT * (s - 28)


G_DUR = 0.25
T_LAND = [t_step(s) for s in GROW_STEPS]                  # 4.5, 5.5, 7.5, 8.0, ..., 13.0
T_FROST1 = t_step(49) - 0.5                                # finest frost done by step 48 (14.0 s)
# C: the finished flake slowly turns and catches the light
T_TURN0, T_TURN1 = 13.5, 16.0
T_GLINT = [14.5, 15.5]                                     # big light catches during the turn (on beats)
# D: the ladder. Earlier stages drift down into a row on the left, small to big, one per beat
LADDER = [64, 82, 112, 164]                                # + the main flake (256) on the right
T_CAM0, T_CAM1 = 15.5, 17.25
T_LADDER = [16.5, 17.0, 17.5, 18.0]                       # landing beats
FALL = 1.0                                                 # each one drifts in for 2 beats
T_RESOLVE = 18.0                                           # tune resolves on the tonic; glint wave over the row
T_FADE0, T_FADE1 = 19.0, 20.0


def check_schedule():
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from common import OURS
    assert list(map(int, OURS[50])) == OURS50, "OURS[50] changed"
    return True


if __name__ == "__main__":
    print(check_schedule(), GROW_STEPS, SIZES, T_LAND)
