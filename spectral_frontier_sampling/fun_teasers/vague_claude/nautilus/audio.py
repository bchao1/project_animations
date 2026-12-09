"""Sound for the nautilus teaser (env anim): python audio.py [out.wav]. Every event on the 120 bpm grid.

E minor. 0-6 s: a music box in the deep (bell tones, a low drone), a soft shimmer on the glow (3.0), a tiny boop on the
blink (4.5); an eighth-note pickup (B, D#) into 6.0. 6-14 s: phrase 1 of an original harp tune, 16 beats, bass on
every other beat; each growth lands on a beat with a water bloop and a hollow shell knock (lower as the shell grows) and a
bubble tick on the eighth after. The phrase ends on D# over B at 13.5 (half cadence). 12.5: a water swish for the
cut-away. 14-17.5 s: the closing phrase. The chambers light on the eighths 15.0..16.75 as a rising E-minor pentatonic
bell run; the tune resolves on E with a harp strum and a bell chord at 17.5 (the last, largest chamber), then rings out
for 2 s under a cosine fade.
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
    """music-box tine: a few inharmonic partials, fast decay on the high ones."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 0.9), (2.76, 0.35, 0.25), (5.40, 0.18, 0.10), (8.93, 0.08, 0.05)):
        y += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.002)
    return vol * y / 1.6


def glass(freq, dur=2.5, vol=0.1):
    """soft glass chime: near-harmonic partials, slow decay, gentle attack."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for mult, amp, dec in ((1.0, 1.0, 1.4), (2.0, 0.25, 0.6), (3.01, 0.12, 0.3)):
        y += amp * np.sin(2 * np.pi * freq * mult * t + mult) * np.exp(-t / dec)
    y *= np.minimum(1, t / 0.012)
    return vol * y / 1.4


def bloop(pitch=1.0, vol=0.2):
    """water drop: a sine that sweeps up fast, then decays."""
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    f = (260 + 900 * (1 - np.exp(-t / 0.025))) * pitch
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.045) * np.minimum(1, t / 0.003)
    return vol * y


def knock(pitch=1.0, vol=0.3, seed=0):
    """hollow shell knock: a short noise tick plus two damped body modes."""
    rng = np.random.default_rng(seed)
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.006)
    body = (np.sin(2 * np.pi * 310 * pitch * t) * np.exp(-t / 0.07) +
            0.5 * np.sin(2 * np.pi * 740 * pitch * t) * np.exp(-t / 0.035))
    y = 0.35 * noise / (np.abs(noise).max() + 1e-9) + body
    return vol * y / np.abs(y).max()


def tick(pitch=1.0, vol=0.05):
    """bubble tick: a tiny rising chirp."""
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    f = (1400 + 2400 * t / t[-1]) * pitch
    return vol * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1])


def boop(vol=0.25):
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    f = 520 + 900 * (t / t[-1]) ** 1.5
    return vol * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 0.6


def swish(dur, vol=0.10, seed=3):
    """water swish: filtered noise with a cutoff that rises then falls, panned across."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    env = np.sin(np.pi * t / dur) ** 1.5
    a = 0.01 + 0.12 * env
    out = np.zeros(n)
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    st = np.stack([out * (0.6 + 0.4 * np.cos(np.pi * t / dur)), out * (0.6 - 0.4 * np.cos(np.pi * t / dur))], 1)
    return vol * st * env[:, None] / (np.abs(out).max() + 1e-9)


def drone(dur, vol=0.05):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * note(nm) * t + p) for nm, a, p in (("E2", 1.0, 0), ("B2", 0.5, 1), ("E3", 0.25, 2)))
    y *= (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    env = np.minimum(1, t / 1.5) * np.minimum(1, (dur - t) / 1.0)
    return vol * y * env


def reverb(buf, sec=1.8, wet=0.35, seed=11):
    """convolution with decaying stereo noise (FFT)."""
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    t = np.arange(n) / SR
    out = buf.copy()
    for c in range(2):
        ir = rng.normal(0, 1, n) * np.exp(-t / (sec / 5))
        ir[: int(0.015 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        m = len(buf[:, c]) + n
        nf = 1 << (m - 1).bit_length()
        y = np.fft.irfft(np.fft.rfft(buf[:, c], nf) * np.fft.rfft(ir, nf), nf)[: len(buf)]
        out[:, c] = buf[:, c] + wet * y
    return out


INTRO = [(0.5, "B5"), (1.0, "E6"), (1.5, "G6"), (2.0, "F#6"), (2.5, "E6"), (3.0, "B5"), (3.5, "D6"), (4.0, "C6"),
         (4.5, "B5"), (5.0, "A5")]
MEL1 = ["E5", "F#5", "G5", "B5", "A5", "G5", "F#5", "D5", "E5", "G5", "F#5", "D5", "E5", "C5", "F#5", "D#5"]
BASS1 = ["E3", "B2", "C3", "D3", "E3", "D3", "A2", "B2"]
MEL2 = [(14.0, "G5"), (14.5, "F#5"), (15.0, "E5"), (15.5, "G5"), (16.0, "B5"), (16.5, "A5"), (17.0, "F#5"),
        (17.25, "D#5")]
BASS2 = [(14.0, "C3"), (15.0, "A2"), (16.0, "E3"), (17.0, "B2")]
RUN = ["E5", "G5", "A5", "B5", "D6", "E6", "G6", "A6"]


def build(path):
    dry, wet = Track(TL.DUR), Track(TL.DUR)
    # A: drone and music box in the deep; a shimmer on the glow; a boop on the blink; eighth pickup into 6.0
    dry.add(drone(TL.T_LAND[0] + 1.0, 0.04), 0.0)
    for k, (t, nm) in enumerate(INTRO):
        wet.add(bell(note(nm), vol=0.045), t, pan=0.25 * np.sin(1.7 * k))
    for k, nm in enumerate(("E6", "B6", "E7")):
        wet.add(glass(note(nm), 2.4, 0.035 - 0.008 * k), TL.T_GLOW + 0.0)
    dry.add(boop(0.05), TL.T_BLINK0 - 0.05)
    dry.add(pluck(note("B4"), 0.4, vol=0.08, damp=0.994, seed=50), 5.5, pan=0.2)
    dry.add(pluck(note("D#5"), 0.4, vol=0.08, damp=0.994, seed=51), 5.75, pan=0.2)

    def harp(nm, t, seed, vol=1.0, bell_vol=0.03, ring=0.6):
        dry.add(pluck(note(nm), ring, vol=0.11 * vol, damp=0.995, seed=seed), t, pan=0.2)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=1.0, vol=bell_vol), t)

    # phrase 1 (16 beats from 6.0); softer under the cut-away swish
    for b in range(16):
        t = 6.0 + b * B
        harp(MEL1[b], t, b, vol=0.7 if t >= TL.T_CUT0 else 1.0)
        if b % 2 == 1 and b < 15:                                      # a soft off-beat echo on the eighths
            dry.add(pluck(note(MEL1[b]), 0.3, vol=0.04, damp=0.993, seed=b + 300), t + B / 2, pan=-0.3)
        if b % 2 == 0:
            dry.add(pluck(note(BASS1[b // 2]), 1.0, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    # growth landings: bloop + hollow knock (lower as the shell grows) on the beat, a bubble tick on the next eighth
    for j, tl in enumerate(TL.T_LAND):
        pitch = (64.0 / TL.SIZES[j + 1]) ** 0.45 * 1.25
        dry.add(bloop(pitch, 0.12), tl, pan=0.15)
        dry.add(knock(pitch, 0.22, j), tl)
        wet.add(knock(pitch, 0.10, j + 40), tl)
        wet.add(glass(note("B6"), 1.2, 0.012), tl)
        dry.add(tick(1.0 + 0.1 * (j % 3), 0.04), tl + 0.25, pan=0.3)
    # C: a slow swish for the turn, a boop on the blink (beat 23)
    dry.add(swish(2.0, 0.05, 5), TL.T_C0 + 0.5)
    dry.add(boop(0.06), TL.T_BLINK1 - 0.05)
    # D: the cut-away swish on beat 25 and a low bell; the closing phrase with its bass
    dry.add(swish(1.5, 0.11, 9), TL.T_CUT0 - 0.05)
    wet.add(bell(note("E4"), 2.5, 0.06), TL.T_CUT0)
    wet.add(glass(note("B4"), 2.5, 0.04), TL.T_CUT0 + 1.0)
    for k, (t, nm) in enumerate(MEL2):
        harp(nm, t, 100 + k, vol=0.6, bell_vol=0.015)
    for k, (t, nm) in enumerate(BASS2):
        dry.add(pluck(note(nm), 1.2, vol=0.12, damp=0.997, seed=950 + k), t, pan=-0.25)
    # the chambers light one by one: a rising pentatonic bell run on the eighths
    for k in range(TL.G):
        t = TL.T_LIGHT[k]
        wet.add(bell(note(RUN[k]), dur=1.4, vol=0.055), t, pan=-0.35 + 0.1 * k)
        wet.add(glass(note(RUN[k]) * 2, 1.4, 0.012), t, pan=-0.35 + 0.1 * k)
    # the resolve at 17.5: harp strum on E minor, bell chord, low E, a music-box arpeggio, then ring out
    T = TL.T_END
    for i, nm in enumerate(["E2", "B2", "E3", "G3", "B3", "E4", "G4", "B4", "E5"]):
        dry.add(pluck(note(nm), 2.5, vol=0.09, damp=0.9987, seed=2000 + i), T + 0.018 * i)
    for i, nm in enumerate(["E6", "G6", "B6"]):
        wet.add(bell(note(nm), dur=2.6, vol=0.05 - 0.01 * i), T + 0.01 * i)
    wet.add(glass(note("E5"), 3.0, 0.05), T)
    dry.add(knock(0.7, 0.18, 77), T)
    for k, nm in enumerate(["E6", "G6", "B6", "E7"]):
        wet.add(bell(note(nm), dur=2.2, vol=0.032 - 0.005 * k), T + 0.5 + 0.25 * k)
    dry.add(boop(0.04), T + 0.75 - 0.05)                                 # the last blink
    mix = reverb(dry.buf, 1.6, 0.25) + reverb(wet.buf, 2.8, 0.95)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)
    print("wrote", path)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
