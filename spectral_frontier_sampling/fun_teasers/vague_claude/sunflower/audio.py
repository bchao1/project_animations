"""Sound for the 3D sunflower teaser (env anim): python audio.py [out.wav]
Every event sits on the 120 bpm grid (beat 0.5 s, eighth 0.25 s, sixteenth 0.125 s). Key: G major.

A 0-6 s: a music box plays the tune slowly over a soft drone; a glass "ting" on each dew glint (1.5, 2.5, 3.5, 4.5);
  a soft bee buzz that pans with the bee.
B 6-11 s: the plucked tune starts on the downbeat 6.0; a seed "pop" (wood + bell) on each growth, a little lower as the
  head grows, with a short shaker swell into each beat (the ring rippling out).
C 11-13.5 s: a harp run up on sixteenths as the petals unfold (11.5), the buzz comes back (12.0), a boop as the bee
  lands (13.0). Phrase 1 ends on D (half cadence) at 13.5.
D 13.5-18.5 s: a soft whoosh into the face-on view, one bell per stage lighting up on the eighths (a rising G major run),
  the closing phrase resolves on G with a strum and a bell chord at 18.5; 2 s of ring-out and a cosine fade.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # fun_teasers/common.py
sys.path.insert(0, HERE)
from common import SR, Track, note, pluck  # noqa: E402
import timeline as TL  # noqa: E402

MEL = ["G5", "A5", "B5", "D6", "C6", "B5", "A5", "G5", "E5", "G5", "A5", "B5", "A5", "G5", "F#5", "D5"]
BASS = ["G2", "D3", "G2", "B2", "C3", "G2", "A2", "D3"]


def bell(freq, dur=2.2, vol=0.2):
    """music-box tine: a few inharmonic partials, the high ones decay fast."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def seedpop(pitch=1.0, vol=0.3, seed=0):
    """a soft wooden pop: a short downward chirp with a hollow body."""
    rng = np.random.default_rng(seed)
    n = int(0.14 * SR)
    t = np.arange(n) / SR
    f = 700 * pitch * np.exp(-t / 0.02) + 260 * pitch
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.04)
    y += 0.5 * np.sin(2 * np.pi * 520 * pitch * t) * np.exp(-t / 0.05)
    nz = rng.normal(0, 1, n) * np.exp(-t / 0.004)
    y += 0.3 * (nz - np.convolve(nz, np.ones(12) / 12, "same"))
    return vol * y / np.abs(y).max()


def shaker(dur, vol=0.05, seed=0):
    """high noise that swells into the beat (the ring sweeping out), cut on the beat."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    x = x - np.convolve(x, np.ones(6) / 6, "same")
    env = (t / dur) ** 2.2 * np.minimum(1, (dur - t) / 0.004)
    return vol * x * env / (np.abs(x).max() + 1e-9)


def harp(freq, dur=1.6, vol=0.1, seed=0):
    return pluck(freq, dur, vol=vol, damp=0.9975, seed=seed)


def boop(vol=0.25):
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    f = 520 + 900 * (t / t[-1]) ** 1.5
    return vol * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 0.6


def whoosh(dur, vol=0.10, seed=3):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    out = np.zeros(n)
    env = np.sin(np.pi * t / dur) ** 1.5
    a = 0.02 + 0.25 * env
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    st = np.stack([out * (0.6 + 0.4 * np.cos(2 * np.pi * t / dur)), out * (0.6 - 0.4 * np.cos(2 * np.pi * t / dur))], 1)
    return vol * st * env[:, None] / (np.abs(out).max() + 1e-9)


def buzz(dur, pan0, pan1, vol=0.03, seed=5):
    """soft bee buzz: a filtered saw near 200 Hz with wing-beat tremolo, panned from pan0 to pan1, fades in and out."""
    t = np.arange(int(dur * SR)) / SR
    f = 205 + 12 * np.sin(2 * np.pi * 0.7 * t) + 6 * np.sin(2 * np.pi * 2.3 * t + 1)
    ph = np.cumsum(f) / SR
    y = 2 * (ph % 1) - 1
    k = 24
    y = np.convolve(y, np.ones(k) / k, "same")
    y *= 0.75 + 0.25 * np.sin(2 * np.pi * 26 * t)
    env = np.minimum(1, t / 0.5) * np.minimum(1, (dur - t) / 0.6)
    y = vol * y * env / (np.abs(y).max() + 1e-9)
    p = np.linspace(pan0, pan1, len(t))
    return np.stack([y * np.sqrt((1 - p) / 2), y * np.sqrt((1 + p) / 2)], 1) * np.sqrt(2)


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


def build(path):
    dry, wetbus = Track(TL.DUR), Track(TL.DUR)
    B = TL.BEAT
    # A: drone + music box, one note per beat, glass tings on the dew glints, the bee buzz
    dry.add(drone(TL.T_LAND[0] + 0.6, 0.035), 0.0)
    for b in range(11):
        wetbus.add(bell(note(MEL[b][:-1] + "6"), vol=0.042), 0.5 + b * B, pan=0.2 * np.sin(b))
    for k in range(4):
        wetbus.add(bell(note(["D7", "G7", "B6", "D7"][k]), dur=1.4, vol=0.022), 1.5 + 1.0 * k, pan=0.3 - 0.2 * k)
    dry.add(buzz(5.6, -0.8, 0.85, 0.028), 0.6)
    for k, nm in enumerate(["D5", "F#5", "A5"]):                   # pickup triplet into the downbeat at 6.0
        dry.add(pluck(note(nm), 0.35, vol=0.08, damp=0.994, seed=50 + k), 5.5 + k * B / 3, pan=0.2)

    def play(nm, t, b, vol=1.0, bell_vol=0.035, trem=True):
        dry.add(pluck(note(nm), 0.5, vol=0.11 * vol, damp=0.994, seed=b), t, pan=0.25)
        if trem:
            dry.add(pluck(note(nm), 0.4, vol=0.06 * vol, damp=0.994, seed=b + 500), t + B / 2, pan=0.25)
        wetbus.add(bell(note(nm[:-1] + "6"), dur=1.0, vol=bell_vol), t)

    # phrase 1: 16 beats from 6.0, softer under the harp run
    for b in range(16):
        t = 6.0 + b * B
        play(MEL[b], t, b, vol=0.65 if TL.T_PET0 <= t < TL.T_BEE_LAND else 1.0)
        if b % 2 == 0:
            dry.add(pluck(note(BASS[(b // 2) % len(BASS)]), 0.9, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    # growths: shaker swell into each beat, a seed pop on the beat (lower as the head grows)
    for j, tl in enumerate(TL.T_LAND):
        dry.add(shaker(TL.RIPPLE, 0.045, 30 + j), tl - TL.RIPPLE, pan=0.3 * np.sin(j))
        dry.add(seedpop(1.5 - 0.06 * j, 0.12, j), tl)
        wetbus.add(seedpop(1.5 - 0.06 * j, 0.05, j + 40), tl)
    # C: harp run up on sixteenths as the petals open; the bee comes back and lands
    for k, nm in enumerate(["G4", "B4", "D5", "G5", "B5", "D6", "G6", "B6"]):
        dry.add(harp(note(nm), 1.6, 0.075, 700 + k), TL.T_PET0 + 0.125 * k, pan=-0.5 + 0.14 * k)
    dry.add(buzz(1.3, 0.9, 0.2, 0.024, 6), TL.T_BEE2_IN - 0.3)
    dry.add(boop(0.09), TL.T_BEE_LAND - 0.06)
    # D: whoosh into the face-on view; one bell per stage on the eighths
    dry.add(whoosh(TL.T_FACE1 - TL.T_FACE0 + 0.1, 0.07), TL.T_FACE0 - 0.05)
    run = ["G5", "A5", "B5", "C6", "D6", "E6", "F#6", "G6", "A6", "B6", "C7", "D7"]
    for k, t_ in enumerate(TL.T_BAND):
        wetbus.add(bell(note(run[k]), dur=1.2, vol=0.05), t_, pan=-0.4 + 0.07 * k)
        dry.add(pluck(note(run[k][:-1] + str(int(run[k][-1]) - 1)), 0.4, vol=0.04, damp=0.993, seed=600 + k), t_)
    # closing phrase 14.0 .. 17.5, then A and F# eighths lead into G at 18.5
    close = ["G5", "A5", "B5", "D6", "C6", "B5", "A5", "B5"]
    for b, nm in enumerate(close):
        play(nm, 14.0 + b * B, 100 + b, vol=0.85, bell_vol=0.02)
    play("A5", 18.0, 120, vol=0.8, trem=False)
    play("F#5", 18.25, 121, vol=0.8, trem=False)
    for b, nm in enumerate(["G2", "E2", "C3", "D3"]):
        dry.add(pluck(note(nm), 1.0, vol=0.12, damp=0.997, seed=950 + b), 14.0 + b * 1.0, pan=-0.25)
    dry.add(pluck(note("D3"), 0.6, vol=0.09, damp=0.996, seed=960), 18.0, pan=-0.25)
    # the resolve on G: strum + bell chord, a last music-box arpeggio, then let it ring
    for i, nm in enumerate(["G2", "D3", "G3", "B3", "D4", "G4"]):
        dry.add(pluck(note(nm), 2.2, vol=0.14, damp=0.9985, seed=2000 + i), TL.T_HIT + 0.02 * i)
        wetbus.add(bell(note(nm[:-1] + str(int(nm[-1]) + 2)), dur=2.2, vol=0.045), TL.T_HIT + 0.02 * i)
    dry.add(pluck(note("G5"), 2.0, vol=0.09, damp=0.998, seed=2050), TL.T_HIT)
    for k, nm in enumerate(["G6", "B6", "D7", "G7"]):
        wetbus.add(bell(note(nm), dur=2.2, vol=0.035 - 0.005 * k), TL.T_HIT + 0.5 + 0.25 * k)
    mix = reverb(dry.buf, 1.4, 0.22) + reverb(wetbus.buf, 2.4, 0.9)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
