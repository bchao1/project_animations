"""Sound for the planet teaser (env anim): python audio.py [out.wav]. 120 bpm, F major, every event on the grid.

A (0 to 6): a music box plays the tune slowly over a soft space drone; two plucked eighths lead into 6.0.
B (6 to 11): the plucked tune starts; each growth: a dust "whoosh" rises over one beat, then a tuned thump lands on the
   beat (one step lower each time: F3 down the scale to C2, bigger planet = lower note) with a soft chime.
C (11 to 14): a warm swell as the star swings behind; a glass sparkle on every eighth as the cities switch on
   (12.0 to 13.5, rising); a soft whoosh as the moon crosses at 13.5. The first phrase ends on C (half cadence).
D (14 to 20.5): the closing phrase; each planet in the row pops with a bell on its eighth (14.5 to 17.0, falling from
   small to big); the phrase resolves on F with a strum and a bell chord at 18.5, then 2 s of ring-out, cosine fade.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import SR, Track, note, pluck  # noqa: E402
import timeline as TL  # noqa: E402

B = TL.BEAT


def bell(freq, dur=2.2, vol=0.2):
    """music-box tine: a few inharmonic partials, the high ones decay fast."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def glass(freq, vol=0.05):
    """tiny glass sparkle: two close sines (shimmer) with a fast attack."""
    t = np.arange(int(0.9 * SR)) / SR
    y = (np.sin(2 * np.pi * freq * t) + 0.6 * np.sin(2 * np.pi * freq * 1.003 * t) +
         0.25 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t / 0.08)) * np.exp(-t / 0.28)
    return vol * y * np.minimum(1, t / 0.001)


def thump(freq, vol=0.4, seed=0):
    """tuned soft thump: a sine with a short pitch drop, a body that rings, and a puff of low noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(1.2 * SR)) / SR
    f = freq * (1 + 0.7 * np.exp(-t / 0.025))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.42)
    body += 0.35 * np.sin(2 * np.pi * 2 * np.cumsum(f) / SR) * np.exp(-t / 0.12)
    n = rng.normal(0, 1, len(t))
    n = np.convolve(n, np.ones(40) / 40, "same") * np.exp(-t / 0.05)
    y = body + 1.2 * n / (np.abs(n).max() + 1e-9)
    return vol * y / np.abs(y).max() * np.minimum(1, t / 0.002)


def rise(dur, vol=0.08, seed=1):
    """dust falling in: low-passed noise whose cutoff and level rise toward the end (stereo)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for c in range(2):
        x = rng.normal(0, 1, n)
        a = 0.01 + 0.22 * (t / dur) ** 2
        s, y = 0.0, np.empty(n)
        for i in range(n):
            s += a[i] * (x[i] - s)
            y[i] = s
        out[:, c] = y
    env = (t / dur) ** 2.2 * np.minimum(1, (dur - t) / 0.01)
    return vol * out * env[:, None] / (np.abs(out).max() + 1e-9)


def whoosh(dur, vol=0.08, seed=3):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    env = np.sin(np.pi * t / dur) ** 1.5
    a = 0.02 + 0.2 * env
    s, out = 0.0, np.empty(n)
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    pan = np.cos(np.pi * t / dur)
    st = np.stack([out * (0.6 + 0.4 * pan), out * (0.6 - 0.4 * pan)], 1)
    return vol * st * env[:, None] / (np.abs(out).max() + 1e-9)


def pad(notes, dur, vol=0.05, att=1.5, rel=1.0):
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for k, nm in enumerate(notes):
        f = note(nm)
        for det in (0.997, 1.0, 1.003):
            y += np.sin(2 * np.pi * f * det * t + k) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.2 * t + k))
    env = np.minimum(1, t / att) * np.minimum(1, (dur - t) / rel)
    return vol * y * env / (3 * len(notes))


def pop(pitch=1.0, vol=0.3):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f = 900 * pitch * np.exp(-t / 0.03) + 220 * pitch
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.025)
    y[:40] += np.linspace(1, 0, 40)
    return vol * y / np.abs(y).max()


def reverb(buf, sec=1.8, wet=0.35, seed=11):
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


MEL = ["F5", "A5", "C6", "A5", "G5", "F5", "G5", "A5", "F5", "A5", "C6", "D6", "C6", "A5", "G5", "C5"]
BASS = ["F2", "A2", "C3", "E2", "F2", "A#2", "C3", "C3"]
BOX = ["F6", "A6", "C7", "A6", "G6", "F6", "E6", "G6", "F6", "C6"]
THUMP = ["F3", "E3", "D3", "C3", "A#2", "A2", "G2", "F2", "E2", "D2", "C2"]
SPARK = ["F6", "G6", "A6", "C7", "D7", "F7", "G7"]
RUN = ["F7", "D7", "C7", "A6", "G6", "F6", "D6", "C6", "A5", "G5", "F5"]


def build(path):
    dry, wet = Track(TL.DUR), Track(TL.DUR)
    # A: drone + music box, one note per beat from 0.5 to 5.0, two plucked eighths (C5, E5) lead into 6.0
    dry.add(pad(["F2", "C3", "F3"], 12.0, 0.05, att=2.0, rel=2.0), 0.0)
    wet.add(bell(note("C6"), vol=0.035), 0.0, pan=-0.2)                # a first soft tine on frame 0
    for k, nm in enumerate(BOX):
        wet.add(bell(note(nm), vol=0.045), 0.5 + k * B, pan=0.25 * np.sin(1.3 * k))
    for k, nm in enumerate(["C5", "E5"]):
        dry.add(pluck(note(nm), 0.4, vol=0.08, damp=0.994, seed=50 + k), 5.5 + k * 0.25, pan=0.2)

    def play(nm, t, b, vol=1.0, bell_vol=0.03, trem=True):
        dry.add(pluck(note(nm), 0.5, vol=0.10 * vol, damp=0.994, seed=b), t, pan=0.25)
        if trem:
            dry.add(pluck(note(nm), 0.4, vol=0.05 * vol, damp=0.994, seed=b + 500), t + B / 2, pan=0.25)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=1.0, vol=bell_vol), t)

    # phrase 1: 16 beats from 6.0 (growths, then the reveal), ducked under the city sparkles
    for b in range(16):
        t = 6.0 + b * B
        play(MEL[b], t, b, vol=0.55 if t >= TL.T_CITY0 else 1.0, bell_vol=0.015 if t >= TL.T_CITY0 else 0.03)
        if b % 2 == 0:
            dry.add(pluck(note(BASS[b // 2]), 0.9, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    # growths: a rising whoosh over the beat before, a tuned thump and a chime on the beat
    for j, tl in enumerate(TL.T_LAND):
        dry.add(rise(TL.PUFF, 0.05, seed=10 + j), tl - TL.PUFF, pan=0.0)
        dry.add(thump(note(THUMP[j]), 0.30, seed=j), tl)
        wet.add(bell(note(THUMP[j][:-1] + "6"), dur=1.2, vol=0.022), tl, pan=-0.2 + 0.04 * j)
    # C: warm swell under the star swing, sparkles as the cities switch on, moon whoosh
    dry.add(pad(["F3", "A3", "C4", "E4"], TL.T_D1 - TL.T_SUN0 + 0.8, 0.045, att=1.2, rel=0.8), TL.T_SUN0)
    for k, nm in enumerate(SPARK):
        t = TL.T_CITY0 + 0.25 * k
        wet.add(glass(note(nm), 0.05), t, pan=-0.5 + 0.17 * k)
    dry.add(whoosh(0.8, 0.06), TL.T_MOON - 0.4)
    # D: closing phrase 14.0 .. 18.25, resolving on F5 at 18.5
    close = ["D6", "C6", "A5", "F5", "G5", "A5", "A#5", "A5"]
    for b, nm in enumerate(close):
        play(nm, 14.0 + b * B, 100 + b, vol=0.85, bell_vol=0.014)
    play("G5", 18.0, 120, vol=0.8, trem=False)
    play("E5", 18.25, 121, vol=0.8, trem=False)
    play("F5", TL.T_RES, 122, vol=1.0, bell_vol=0.03, trem=False)
    for b, nm in enumerate(["A#2", "F2", "G2", "C3"]):
        dry.add(pluck(note(nm), 1.0, vol=0.12, damp=0.997, seed=950 + b), 14.0 + b * 1.0, pan=-0.25)
    dry.add(thump(note("F2"), 0.22, seed=77), TL.T_D0)
    for k, t_ in enumerate(TL.T_POP):
        wet.add(bell(note(RUN[k]), dur=1.2, vol=0.045), t_, pan=-0.6 + 0.12 * k)
        dry.add(pop(1.3 - 0.04 * k, 0.07), t_, pan=-0.6 + 0.12 * k)
    # the resolve: strum + bell chord, a last music-box arpeggio, then let it ring
    for i, nm in enumerate(["F2", "C3", "F3", "A3", "C4", "F4", "A4"]):
        dry.add(pluck(note(nm), 2.0, vol=0.09, damp=0.9985, seed=2000 + i), TL.T_RES + 0.02 * i)
    for i, nm in enumerate(["F5", "A5", "C6", "F6"]):
        wet.add(bell(note(nm), dur=2.0, vol=0.045), TL.T_RES + 0.02 * i)
    dry.add(thump(note("F2"), 0.25, seed=78), TL.T_RES)
    for k, nm in enumerate(["F6", "A6", "C7", "F7"]):
        wet.add(bell(note(nm), dur=2.0, vol=0.03 - 0.004 * k), TL.T_RES + 0.5 + 0.25 * k)
    dry.add(pad(["F2", "C3", "F3", "A3"], TL.DUR - TL.T_RES, 0.04, att=0.3, rel=1.5), TL.T_RES)
    mix = reverb(dry.buf, 1.4, 0.22) + reverb(wet.buf, 2.6, 0.9)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
