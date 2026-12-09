"""Timeline of the darkroom teaser (shared by make_textures.py, scene.py and audio.py). No text on screen.

Kyoto torii (cinematic 12), real schedule OURS[12]: 64 until step 26, then growths at steps 27, 29, 33, 34, 35, 36, 38,
39, 41, 42 to sides 92, 110, 114, 122, 134, 144, 156, 166, 200, 256. Print side is proportional to the latent side.
The print in the tray shows the real x0-hat of its step. Music at 120 bpm (beat 0.5 s, eighth 0.25 s); every event
sits on that grid. In B one diffusion step = one beat, so the gaps between growths are the real ones.
"""
FPS = 60
DUR = 20.5
NFRAMES = int(DUR * FPS)
BEAT = 0.5
EIGHTH = 0.25

SIZES = [64, 92, 110, 114, 122, 134, 144, 156, 166, 200, 256]
K = [0, 27, 29, 33, 34, 35, 36, 38, 39, 41, 42]                 # step at which print j is made
P = [s / 64.0 for s in SIZES]                                   # paper side in scene units (smallest = 1)
LAST = [26, 28, 32, 33, 34, 35, 37, 38, 40, 41, 49]             # last step print j shows in the tray

# A: the small print in the tray; the picture comes up out of blank paper (steps 0..26)
T_A0, T_A1 = 0.0, 6.0
T_DEV0, T_DEV1 = 0.5, 3.5                                       # blank paper -> picture
T_TONG_IN0, T_TONG_IN1 = 0.75, 1.75                             # tongs come in and hover
T_DRIPS_A = [2.0, 2.75]                                         # drips from the tongs tip
T_NUDGE = 3.5                                                   # tongs touch the print (rock it)
T_TONG_OUT0, T_TONG_OUT1 = 4.25, 5.25                           # tongs go back to the tray edge
# B: one growth per needed step. Head rises one notch an eighth before, the new sheet lands + flash on the beat
T_LAND = [None] + [6.0 + BEAT * (k - 27) for k in K[1:]]        # 6.0, 7.0, 9.0, 9.5, 10.0, 10.5, 11.5, 12.0, 13.0, 13.5
RISE = 0.15                                                     # head rise duration (starts an eighth before landing)
DROP = 0.18                                                     # sheet drop duration (ends on the beat)
DEV_B = 0.32                                                    # new sheet: blank -> picture after the flash
# C: the big print sharpens, steps 43..49 on eighths
T_STEP_C = {k: 13.5 + EIGHTH * (k - 42) for k in range(43, 50)}   # 13.75 .. 15.25
T_DRIPS_C = [14.0, 14.5, 15.0]
# D: crane up to the drying line, the prints drop into their clips one per eighth (small to big), the last one sharp
T_CRANE0, T_CRANE1 = 15.25, 16.5
T_HANG = [16.0 + EIGHTH * j for j in range(11)]                 # clip snaps; 16.0 .. 18.5
HANG_DUR = 0.5                                                  # each print falls for 2 eighths into its clip
T_WARM0, T_WARM1 = 17.5, 19.0                                   # red safelight -> warm light, colours come in
T_RESOLVE = 18.5
T_FADE0, T_FADE1 = 19.5, 20.5


def tray_step(t):
    """diffusion step shown by the print in the tray at time t."""
    if t < T_A1:
        x = min(1.0, max(0.0, (t - 0.3) / (T_A1 - 0.5)))
        return int(round(26 * x ** 0.8))
    if t < 13.5:
        return min(42, 27 + int((t - 6.0 + 1e-6) // BEAT))
    return min(49, 42 + int((t - 13.5 + 1e-6) // EIGHTH))


def tray_print(t):
    """index of the newest print in the tray (it has landed or is dropping)."""
    j = 0
    for i in range(1, 11):
        if t >= T_LAND[i] - DROP:
            j = i
    return j
