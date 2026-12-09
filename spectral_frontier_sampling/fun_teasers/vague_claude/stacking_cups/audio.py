"""Sound for the stacking-cups teaser (env anim): python audio.py [out.wav]

All in numpy, every event on the 120 bpm grid (beat 0.5 s, eighth 0.25 s), C major.
A (0 to 6 s): a soft noise swell clears as the sticker comes out of noise; a music box plays one note per beat; a tiny
  plastic tick each time the cup rocks back down; a blip for the blink; two pickup notes into 6.0.
B (6 to 11 s): the tune starts on the downbeat (marimba + plucked string, bass every other beat). Each cup's flip is a
  short air swell from the beat before; it lands on the beat with a plastic tock, lower as the cups grow.
C (11 to 13.5 s): a whoosh for the spin, a bell sparkle when the sticker turns into the final picture (12.0), a blip for
  the blink (13.0). The phrase ends on G (half cadence) at 13.5.
D (13.5 to 18.5 s): a pop for each lift (one per eighth), a tock plus a bell for each landing on the tower, a rising
  C major run. A wobbly boing for the sway (17.5), G and B eighths, then the resolving strum on C at 18.5 with the wink.
  2 s of ring-out and a cosine fade.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import SR, Track, note, pluck  # noqa: E402
import timeline as TL  # noqa: E402

MEL = ["C5", "E5", "G5", "E5", "F5", "A5", "G5", "E5", "D5", "F5", "E5", "C5", "D5", "E5", "D5", "G4"]
BASS = ["C3", "G2", "F2", "C3", "G2", "C3", "G2", "G2"]
BOX = ["G5", "C6", "E6", "G6", "E6", "C6", "D6", "F6", "E6", "D6", "B5"]       # music box, beats 1..11 of the intro


def bell(freq, dur=2.2, vol=0.2):
    """music-box tine: a few inharmonic partials with fast decay on the high ones."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def marimba(freq, dur=0.9, vol=0.2):
    t = np.arange(int(dur * SR)) / SR
    y = (np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.42) + 0.30 * np.sin(2 * np.pi * freq * 3.93 * t) * np.exp(-t / 0.07)
         + 0.10 * np.sin(2 * np.pi * freq * 9.2 * t) * np.exp(-t / 0.018))
    y *= np.minimum(1, t / 0.0015)
    return vol * y


def tock(pitch=1.0, vol=0.4, seed=0):
    """hollow plastic tock: a short click plus two body modes of a plastic shell."""
    rng = np.random.default_rng(seed)
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.004)
    click = np.convolve(noise, np.ones(4) / 4, "same")
    body = (np.sin(2 * np.pi * 430 * pitch * t) * np.exp(-t / 0.045) + 0.55 * np.sin(2 * np.pi * 1010 * pitch * t)
            * np.exp(-t / 0.025) + 0.25 * np.sin(2 * np.pi * 2350 * pitch * t) * np.exp(-t / 0.012))
    y = 0.5 * click / (np.abs(click).max() + 1e-6) + body
    return vol * y / np.abs(y).max()


def pop(pitch=1.0, vol=0.3):
    """suction pop: a quick upward chirp and a click."""
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    f = 260 * pitch + 900 * pitch * (1 - np.exp(-t / 0.02))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.02)
    y[:30] += np.linspace(0.8, 0, 30)
    return vol * y / np.abs(y).max()


def blip(vol=0.2, up=True):
    n = int(0.14 * SR)
    t = np.arange(n) / SR
    f = (700 + 700 * (t / t[-1])) if up else (1300 - 600 * (t / t[-1]))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 0.7
    return vol * y


def lowpass_noise(dur, a0, a1, seed=3):
    """noise through a one-pole low-pass whose coefficient moves from a0 to a1 (a sweep)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.normal(0, 1, n)
    a = np.linspace(a0, a1, n)
    out = np.empty(n)
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    return out / (np.abs(out).max() + 1e-9)


def swell(dur, vol=0.08, seed=5):
    """air swell that rises into the end (the flip before a landing)."""
    t = np.arange(int(dur * SR)) / SR
    y = lowpass_noise(dur, 0.03, 0.30, seed) * (t / dur) ** 2.2 * np.minimum(1, (dur - t) / 0.01)
    return vol * y


def whoosh(dur, vol=0.10, seed=3):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.sin(np.pi * t / dur) ** 1.5
    rng = np.random.default_rng(seed + 1)
    out = np.empty(n)
    x = rng.normal(0, 1, n)
    a = 0.02 + 0.25 * env
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    out /= np.abs(out).max() + 1e-9
    st = np.stack([out * (0.6 + 0.4 * np.cos(2 * np.pi * t / dur)), out * (0.6 - 0.4 * np.cos(2 * np.pi * t / dur))], 1)
    return vol * st * env[:, None]


def boing(dur=0.75, vol=0.12):
    """wobbly spring: a tone whose pitch wobbles and settles."""
    t = np.arange(int(dur * SR)) / SR
    f = 300 * (1 + 0.18 * np.sin(2 * np.pi * 7 * t) * np.exp(-t / 0.3)) * (1 + 0.25 * np.exp(-t / 0.05))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.28) * np.minimum(1, t / 0.004)
    return vol * y


def drone(dur, vol=0.05):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * note(nm) * t + p) for nm, a, p in (("C3", 1.0, 0), ("G3", 0.5, 1), ("C4", 0.3, 2)))
    y *= (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    env = np.minimum(1, t / 1.5) * np.minimum(1, (dur - t) / 1.0)
    return vol * y * env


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


def build(path):
    dry, wet = Track(TL.DUR), Track(TL.DUR)
    B = TL.BEAT
    # ---- A: out of noise, music box, rocks
    nz = lowpass_noise(1.6, 0.35, 0.02, seed=9) * np.linspace(1, 0, int(1.6 * SR)) ** 1.6
    dry.add(np.stack([nz, np.roll(nz, 300)], 1) * 0.05, 0.0)
    dry.add(drone(6.6, 0.03), 0.0)
    for b, nm in enumerate(BOX):
        wet.add(bell(note(nm), vol=0.045), 0.5 + b * B, pan=0.25 * np.sin(1.7 * b))
    for i, t0 in enumerate(TL.T_ROCK):
        dry.add(tock(2.2, 0.06, 10 + i), t0 + 0.5, pan=0.15 * (1 if i % 2 == 0 else -1))
    dry.add(blip(0.06), TL.T_BLINK_A)
    for k, nm in enumerate(["G4", "B4"]):                          # pickup eighths into the downbeat
        dry.add(pluck(note(nm), 0.4, vol=0.08, damp=0.994, seed=50 + k), 5.5 + k * 0.25, pan=0.2)

    def play(nm, t, seed, vol=1.0):
        dry.add(marimba(note(nm), vol=0.11 * vol), t, pan=0.2)
        dry.add(pluck(note(nm), 0.5, vol=0.05 * vol, damp=0.994, seed=seed), t, pan=-0.1)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=1.0, vol=0.018 * vol), t)

    # ---- B + C: phrase 1, 16 beats from 6.0, ducked under the spin
    for b in range(16):
        t = 6.0 + b * B
        play(MEL[b], t, b, vol=0.65 if TL.T_SP0 <= t < TL.T_SP1 else 1.0)
        if b % 2 == 0:
            dry.add(pluck(note(BASS[b // 2]), 0.9, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    for j, tl in enumerate(TL.T_LAND):
        dry.add(swell(TL.G_DUR, 0.05, 20 + j), TL.T_GROW[j], pan=0.5 * (1 if j % 2 == 0 else -1))
        dry.add(tock(1.35 - 0.06 * j, 0.22, j), tl)
        wet.add(tock(1.35 - 0.06 * j, 0.10, j + 40), tl)
    dry.add(whoosh(TL.T_SP1 - TL.T_SP0), TL.T_SP0)
    dry.add(tock(0.95, 0.16, 70), TL.T_SP1)                          # lands after the spin hop
    for k, (nm, v) in enumerate((("C6", 0.055), ("G6", 0.035), ("C7", 0.022))):
        wet.add(bell(note(nm), dur=2.5, vol=v), TL.T_SWAP + 0.004 * k)
    dry.add(blip(0.07), TL.T_BLINK_C)
    # ---- D: the tower
    dry.add(pop(0.9, 0.10), TL.T_D0)
    dry.add(tock(0.75, 0.30, 77), TL.T_BASE)
    wet.add(tock(0.75, 0.12, 78), TL.T_BASE)
    run = ["C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6", "D6", "E6", "F6"]
    for i, k in enumerate(range(10, -1, -1)):
        pan = 0.5 - 0.04 * i
        dry.add(pop(1.0 + 0.06 * i, 0.07), TL.T_LIFT[k], pan=pan)
        dry.add(tock(1.0 + 0.09 * i, 0.22, 300 + k), TL.T_TOP[k], pan=-0.1)
        wet.add(bell(note(run[i]), dur=1.3, vol=0.05), TL.T_TOP[k], pan=-0.1)
    # closing chords on the beats under the run: C | F | C | F, then G, B into the strum
    chords = [(14.0, ["C3", "G3", "E4"]), (15.0, ["F2", "C3", "A3"]), (16.0, ["C3", "G3", "E4"]),
              (17.0, ["F2", "C3", "A3"])]
    for t, ch in chords:
        for i, nm in enumerate(ch):
            dry.add(pluck(note(nm), 1.0, vol=0.07, damp=0.997, seed=950 + i + int(t)), t + 0.012 * i, pan=-0.2)
    dry.add(boing(0.75, 0.09), TL.T_SWAY0)
    for i, nm in enumerate(["G2", "D3", "G3", "B3"]):
        dry.add(pluck(note(nm), 0.8, vol=0.07, damp=0.997, seed=980 + i), 17.5 + 0.012 * i, pan=-0.2)
    play("G5", 18.0, 130, vol=0.8)
    play("B5", 18.25, 131, vol=0.8)
    # ---- the resolve: strum + bell chord, a wink sparkle, then ring out
    for i, nm in enumerate(["C3", "G3", "C4", "E4", "G4", "C5"]):
        dry.add(pluck(note(nm), 2.0, vol=0.10, damp=0.9985, seed=2000 + i), TL.T_STRUM + 0.02 * i)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=2.0, vol=0.045), TL.T_STRUM + 0.02 * i)
    dry.add(marimba(note("C6"), 1.2, 0.10), TL.T_STRUM)
    dry.add(pluck(note("C2"), 2.0, vol=0.07, damp=0.999, seed=2100), TL.T_STRUM)
    for i, k in enumerate(range(11, -1, -1)):                         # squash wave: soft ticks up the tower
        dry.add(tock(1.2 + 0.08 * i, 0.03, 500 + i), TL.T_STRUM + 0.04 * i, pan=-0.1)
    for k, nm in enumerate(["C7", "G6", "E6", "C6"]):
        wet.add(bell(note(nm), dur=2.2, vol=0.03 - 0.004 * k), TL.T_STRUM + 0.5 + 0.25 * k)
    mix = reverb(dry.buf, 1.3, 0.20) + reverb(wet.buf, 2.4, 0.9)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
