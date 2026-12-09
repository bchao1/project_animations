"""Sound for the snowglobes teaser (env anim): python audio.py [out.wav]

An original lullaby in G major at 120 bpm. Every event sits on the beat grid (beat 0.5 s, eighth 0.25 s).
A (0 to 6 s): a music box alone, one note per beat, over a soft drone; a harp pickup into 6.0.
B (6 to 13.5 s): phrase 1 on harp + bells (16 beats), ends on the dominant (half cadence). Each dome landing is a
   glass clink (lower as the globes grow) with a soft wood tock and a puff of snow.
C: sleigh-bell jingles on the shake eighths (13.0, 13.25, 13.5), a bell chord when the final picture shows (13.5),
   a boop for the wave (13.75).
D (14 to 18.5 s): the closing phrase; each globe that lands in the row is a glass tink, a rising pentatonic run
   (the smallest globe last, highest). A5, F#5 on the last eighths resolve to G on the strum at 18.5, a chime
   shimmer as the snow swirls, a boop on the wink (19.0), a music-box arpeggio, 2 s ring-out with a cosine fade.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import SR, Track, note, pluck  # noqa: E402
import timeline as TL  # noqa: E402

PHRASE1 = ["B4", "D5", "G5", "F#5", "E5", "G5", "B4", "D5", "C5", "E5", "A5", "G5", "F#5", "E5", "D5", "A4"]
BASS1 = ["G2", "D3", "E2", "B2", "C3", "A2", "D3", "D2"]                 # every other beat: G G Em Em C Am D D
CLOSE = ["E5", "G5", "D5", "G5", "C5", "E5", "F#5", "D5"]                # 14.0 .. 17.5 over C G/B Am D
BASS_CLOSE = ["C3", "B2", "A2", "D3"]                                    # 14.0, 15.0, 16.0, 17.0
INTRO = ["G6", "B6", "D7", "B6", "C7", "B6", "A6", "G6", "F#6", "A6", "D6"]   # music box, 0.5 .. 5.5
RUN = ["G4", "A4", "B4", "D5", "E5", "G5", "A5", "B5", "D6", "E6", "G6", "A6", "B6", "D7"]   # row landings


def bell(freq, dur=2.2, vol=0.2):
    """music-box tine: a few inharmonic partials with fast decay on the high ones."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def glass(freq, dur=0.9, vol=0.2, seed=0):
    """glass clink: bright inharmonic partials, a short ring, a tiny click."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.32), (2.32, 0.55, 0.16), (4.25, 0.30, 0.08), (6.63, 0.18, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * (1 + rng.uniform(-0.002, 0.002)) * t) * np.exp(-t / dec)
    n = int(0.004 * SR)
    y[:n] += rng.normal(0, 0.6, n) * np.linspace(1, 0, n)
    y *= np.minimum(1, t / 0.0008)
    return vol * y / 2.0


def clack(pitch=1.0, vol=0.5, seed=0):
    """soft wooden tock."""
    rng = np.random.default_rng(seed)
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.010)
    b = np.convolve(noise, np.ones(3) / 3, "same") - np.convolve(noise, np.ones(18) / 18, "same")
    body = np.sin(2 * np.pi * 330 * pitch * t) * np.exp(-t / 0.04) + 0.5 * np.sin(2 * np.pi * 760 * pitch * t) * \
        np.exp(-t / 0.02)
    y = 0.5 * b / (np.abs(b).max() + 1e-6) + 0.9 * body
    return vol * y / np.abs(y).max()


def puff(dur=0.35, vol=0.05, seed=0):
    """a puff of snow: soft band-passed noise, fast attack, slow fade."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    lo = np.convolve(x, np.ones(6) / 6, "same") - np.convolve(x, np.ones(40) / 40, "same")
    env = np.minimum(1, t / 0.015) * np.exp(-t / (dur / 3))
    return vol * lo * env / (np.abs(lo).max() + 1e-9)


def jingle(vol=0.12, seed=0):
    """sleigh bells: a few small bells struck within 20 ms, high metallic partials."""
    rng = np.random.default_rng(seed)
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(6):
        f0 = rng.uniform(2600, 4200)
        d = int(rng.uniform(0, 0.02) * SR)
        tt = t[: n - d]
        part = sum(a * np.sin(2 * np.pi * f0 * m * tt + rng.uniform(0, 6.28)) * np.exp(-tt / dc)
                   for m, a, dc in ((1.0, 1.0, 0.09), (1.51, 0.6, 0.06), (2.27, 0.4, 0.04)))
        y[d:] += part
    y += rng.normal(0, 0.3, n) * np.exp(-t / 0.015)
    return vol * y / np.abs(y).max()


def boop(vol=0.25):
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    f = 520 + 900 * (t / t[-1]) ** 1.5
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 0.6
    return vol * y


def drone(dur, vol=0.05):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * note(nm) * t + p) for nm, a, p in (("G2", 1.0, 0), ("D3", 0.5, 1), ("G3", 0.3, 2)))
    y *= (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    env = np.minimum(1, t / 2.0) * np.minimum(1, (dur - t) / 1.0)
    return vol * y * env


def reverb(buf, sec=1.8, wet=0.35, seed=11):
    """convolution with decaying stereo noise (FFT)."""
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    t = np.arange(n) / SR
    out = buf.copy()
    for c in range(2):
        ir = rng.normal(0, 1, n) * np.exp(-t / (sec / 5))
        ir[: int(0.012 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        m = len(buf[:, c]) + n
        nf = 1 << (m - 1).bit_length()
        y = np.fft.irfft(np.fft.rfft(buf[:, c], nf) * np.fft.rfft(ir, nf), nf)[: len(buf)]
        out[:, c] = buf[:, c] + wet * y
    return out


def up(nm, k=1):
    return nm[:-1] + str(int(nm[-1]) + k)


def build(path):
    dry, wetbus = Track(TL.DUR), Track(TL.DUR)
    B = TL.BEAT
    # A: music box, one note per beat, over a soft drone
    dry.add(drone(TL.T_LAND[0] + 0.6, 0.032), 0.0)
    for b, nm in enumerate(INTRO):
        wetbus.add(bell(note(nm), vol=0.040), 0.5 + b * B, pan=0.2 * np.sin(b))
    for k, nm in enumerate(["F#4", "G4", "A4"]):                     # pickup triplet into the downbeat at 6.0
        dry.add(pluck(note(nm), 0.35, vol=0.07, damp=0.994, seed=50 + k), 5.5 + k * B / 3, pan=0.2)

    def play(nm, t, b, vol=1.0, bell_vol=0.032, trem=True):
        dry.add(pluck(note(nm), 0.6, vol=0.10 * vol, damp=0.995, seed=b), t, pan=0.25)
        if trem:
            dry.add(pluck(note(nm), 0.4, vol=0.045 * vol, damp=0.995, seed=b + 500), t + B / 2, pan=0.25)
        wetbus.add(bell(note(up(nm)), dur=1.2, vol=bell_vol), t)

    # B: phrase 1 (16 beats from 6.0), ducked under the shake
    for b, nm in enumerate(PHRASE1):
        t = 6.0 + b * B
        play(nm, t, b, vol=0.55 if TL.T_SHAKE0 <= t < TL.T_WAVE1 else 1.0)
        if b % 2 == 0:
            dry.add(pluck(note(BASS1[b // 2]), 1.0, vol=0.11, damp=0.997, seed=b + 900), t, pan=-0.25)
    # landings: glass clink (lower as the globes grow) + wood tock + snow puff, exactly on the beats
    for j, tl in enumerate(TL.T_LAND):
        f = 2350 * (TL.S[0] / TL.S[j + 1]) ** 0.55
        dry.add(glass(f, vol=0.10, seed=j), tl, pan=0.1)
        wetbus.add(glass(f, vol=0.05, seed=j + 40), tl)
        dry.add(clack(0.9 - 0.02 * j, 0.10, j), tl)
        dry.add(puff(0.4, 0.035, j), tl)
    # C: sleigh bells on the shake eighths, the final picture (bell chord), the wave
    for k, tt in enumerate((TL.T_SHAKE0, TL.T_SHAKE0 + 0.25, TL.T_SHAKE0 + 0.5)):
        dry.add(jingle(0.10 - 0.02 * k, 70 + k), tt, pan=0.3 * (-1) ** k)
        dry.add(puff(0.3, 0.03, 80 + k), tt)
    for k, (nm, v) in enumerate((("G6", 0.055), ("D7", 0.035), ("G7", 0.02))):
        wetbus.add(bell(note(nm), dur=2.5, vol=v), TL.T_FINAL + 0.01 * k)
    dry.add(boop(0.07), TL.T_WAVE0 - 0.06)
    # D: closing phrase 14.0 .. 17.5, softer so the tinks read; A5 F#5 on the last eighths lead into G at 18.5
    for b, nm in enumerate(CLOSE):
        play(nm, 14.0 + b * B, 100 + b, vol=0.7, bell_vol=0.018)
    play("A5", 18.0, 120, vol=0.8, trem=False)
    play("F#5", 18.25, 121, vol=0.8, trem=False)
    for b, nm in enumerate(BASS_CLOSE):
        dry.add(pluck(note(nm), 1.0, vol=0.11, damp=0.997, seed=950 + b), 14.0 + b * 1.0, pan=-0.25)
    for k, t0 in enumerate(TL.T_HOP):                                 # a globe lands in the row on each eighth
        tl = t0 + TL.HOP_DUR
        wetbus.add(bell(note(RUN[k]), dur=1.0, vol=0.045), tl, pan=0.5 - 0.07 * k)
        dry.add(glass(note(up(RUN[k], 2)) * 0.5, dur=0.4, vol=0.05, seed=300 + k), tl, pan=0.5 - 0.07 * k)
        dry.add(clack(1.0 + 0.03 * k, 0.05, 330 + k), tl, pan=0.5 - 0.07 * k)
    # the resolve: harp strum + bell chord, a chime shimmer as the snow swirls, then let it ring
    for i, nm in enumerate(["G2", "D3", "G3", "B3", "D4", "G4", "B4"]):
        dry.add(pluck(note(nm), 2.4, vol=0.09, damp=0.9985, seed=2000 + i), TL.T_STRUM + 0.02 * i)
        wetbus.add(bell(note(up(nm)), dur=2.0, vol=0.04), TL.T_STRUM + 0.02 * i)
    dry.add(pluck(note("G5"), 2.0, vol=0.08, damp=0.998, seed=2050), TL.T_STRUM)
    dry.add(pluck(note("G1"), 2.4, vol=0.06, damp=0.999, seed=2100), TL.T_STRUM)
    for k, nm in enumerate(["D7", "B6", "G6", "D7", "G7", "B6", "D7", "G6"]):   # shimmer on the 32nds
        wetbus.add(bell(note(nm), dur=1.4, vol=0.016), TL.T_STRUM + 0.0625 * k, pan=0.4 * np.sin(k))
    dry.add(puff(0.8, 0.03, 99), TL.T_STRUM)
    dry.add(boop(0.07), TL.T_WINK0 - 0.06)
    for k, nm in enumerate(["G6", "B6", "D7", "G7"]):
        wetbus.add(bell(note(nm), dur=2.2, vol=0.032 - 0.005 * k), TL.T_WINK0 + 0.25 + 0.25 * k)
    mix = reverb(dry.buf, 1.4, 0.22) + reverb(wetbus.buf, 2.4, 0.9)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "media"), exist_ok=True)
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
