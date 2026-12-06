"""Sound for the v2 3D nesting-doll teaser (env anim): python audio_v2.py [out.wav]

A: a music box plays the folk tune slowly in the dark (bell tones, reverb, a low drone).
B: the v1 plucked folk tune (D minor, tremolo pairs, bass) at 120 bpm from 6.0 s; a wood clack on every landing,
   lower as the dolls grow. C: a whoosh for the twirl, a bell "ting" when the belly turns into the final picture, a boop
   for the wink. D: lid tock, a pop as each doll lands in the row, the final strum on the hop, reverb tail.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import SR, Track, note, pluck  # noqa: E402
import timeline as TL  # noqa: E402

MEL = ["D5", "E5", "F5", "A5", "G5", "F5", "E5", "D5", "C5", "D5", "E5", "F5", "E5", "D5", "C#5", "A4"]
BASS = ["D3", "A2", "D3", "A2", "C3", "G2", "A2", "E2"]


def bell(freq, dur=2.2, vol=0.2):
    """music-box tine: a few inharmonic partials with fast decay on the high ones."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def clack(pitch=1.0, vol=0.5, seed=0):
    """wooden clack (same as v1)."""
    rng = np.random.default_rng(seed)
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.012)
    b = np.convolve(noise, np.ones(3) / 3, "same") - np.convolve(noise, np.ones(18) / 18, "same")
    body = np.sin(2 * np.pi * 520 * pitch * t) * np.exp(-t / 0.035) + 0.6 * np.sin(2 * np.pi * 1210 * pitch * t) * \
        np.exp(-t / 0.02)
    y = 0.9 * b / (np.abs(b).max() + 1e-6) + 0.7 * body
    return vol * y / np.abs(y).max()


def pop(pitch=1.0, vol=0.3):
    """cork-like pop: a short sine chirp down plus a click."""
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f = 900 * pitch * np.exp(-t / 0.03) + 220 * pitch
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.025)
    y[:40] += np.linspace(1, 0, 40)
    return vol * y / np.abs(y).max()


def boop(vol=0.25):
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    f = 520 + 900 * (t / t[-1]) ** 1.5
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 0.6
    return vol * y


def whoosh(dur, vol=0.10, seed=3):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    out = np.zeros(n)
    # swept smoothing: low-pass with a cutoff that rises then falls
    env = np.sin(np.pi * t / dur) ** 1.5
    a = 0.02 + 0.25 * env
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    st = np.stack([out * (0.6 + 0.4 * np.cos(2 * np.pi * t / dur)), out * (0.6 - 0.4 * np.cos(2 * np.pi * t / dur))], 1)
    return vol * st * env[:, None] / (np.abs(out).max() + 1e-9)


def drone(dur, vol=0.05):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * note(nm) * t + p) for nm, a, p in (("D2", 1.0, 0), ("A2", 0.5, 1), ("D3", 0.3, 2)))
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
    # A: music box, one note per beat, slow and sparse, in the dark
    dry.add(drone(TL.T_LAND[0] + 0.6, 0.035), 0.0)
    for b in range(11):
        t = 0.5 + b * B
        wetbus.add(bell(note(MEL[b][:-1] + "6"), vol=0.042), t, pan=0.2 * np.sin(b))
    for k, nm in enumerate(["A4", "C#5", "E5"]):                   # pickup into B
        dry.add(pluck(note(nm), 0.35, vol=0.08, damp=0.994, seed=50 + k), 5.5 + k * B / 3, pan=0.2)
    # B..D: the folk tune at 120 bpm, a tremolo pair per beat; bass on every other beat
    t0 = TL.T_LAND[0] - 0.0
    nb = int((TL.T_HOP - t0) / B)
    for b in range(nb):
        t = t0 + b * B
        duck = 0.55 if TL.T_TW0 - 0.1 <= t < TL.T_WINK1 else 1.0
        nm = MEL[b % len(MEL)]
        dry.add(pluck(note(nm), 0.5, vol=0.11 * duck, damp=0.994, seed=b), t, pan=0.25)
        dry.add(pluck(note(nm), 0.4, vol=0.06 * duck, damp=0.994, seed=b + 500), t + B / 2, pan=0.25)
        wetbus.add(bell(note(nm[:-1] + "6"), dur=1.0, vol=0.035), t)
        if b % 2 == 0:
            dry.add(pluck(note(BASS[(b // 2) % len(BASS)]), 0.9, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    # landings of the growth (pitch falls as the dolls grow)
    for j, tl in enumerate(TL.T_LAND):
        dry.add(clack(1.45 - 0.07 * j, 0.26, j), tl - 0.005)
        wetbus.add(clack(1.45 - 0.07 * j, 0.15, j + 40), tl)
    # C: twirl, ting, wink
    dry.add(whoosh(TL.T_TW1 - TL.T_TW0 + 0.2), TL.T_TW0 - 0.05)
    for k, (nm, v) in enumerate((("D6", 0.055), ("A6", 0.035), ("D7", 0.02))):
        wetbus.add(bell(note(nm), dur=2.5, vol=v), TL.T_SWAP + 0.15 + 0.01 * k)
    dry.add(boop(0.09), TL.T_WINK0)
    # D: floor landing, lid, pops into the row, lid close, strum on the hop
    dry.add(clack(0.85, 0.45, 77), TL.T_D1)
    dry.add(clack(1.05, 0.30, 78), TL.T_LID0 + 0.05)
    for k, t_ in enumerate(TL.T_OUT):
        i = 10 - k
        dry.add(pop(1.0 + 0.05 * k, 0.20), t_ + 0.02, pan=-0.5 + 0.05 * k)
        dry.add(clack(1.2 + 0.03 * k, 0.22, 300 + i), t_ + TL.OUT_DUR, pan=-0.6 + 0.05 * (10 - k))
    dry.add(clack(0.9, 0.40, 400), TL.T_CLOSE1)
    for i, nm in enumerate(["D3", "A3", "D4", "F4", "A4", "D5"]):
        dry.add(pluck(note(nm), 1.6, vol=0.13, damp=0.998, seed=2000 + i), TL.T_HOP + 0.02 * i)
        wetbus.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=2.0, vol=0.05), TL.T_HOP + 0.02 * i)
    mix = reverb(dry.buf, 1.4, 0.22) + reverb(wetbus.buf, 2.4, 0.9)
    # fade at the end with the picture
    t = np.arange(len(mix)) / SR
    mix *= np.clip((TL.DUR - t) / (TL.DUR - TL.T_FADE0), 0, 1)[:, None] ** 0.7
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio_v2.wav"))
