"""Sound for the lantern teaser (env anim): python audio.py [out.wav]
Every event sits on the 120 bpm grid (beat 0.5 s, eighth 0.25 s, sixteenth 0.125 s). Key: D, the "yo" pentatonic
(D E G A B), so it feels like a calm Japanese night without quoting any real tune.

A (0-6 s): night air (soft water, far crickets), the candle catches with a soft whoomph on beat 1, a music box plays
   the theme in the dark, one note per beat, and a pickup leads into 6.0.
B (6-13.5 s): a plucked koto-like tune, one note per beat, bass on every other beat; a paper rustle swells into every
   landing and a wooden tock lands on the beat (lower as the lanterns grow). The phrase ends on A (half cadence).
C: an airy whoosh for the turn, a bell ting on the picture swap (11.5), a boop on the wink (12.5).
D: a tock as the big lantern settles (13.5), one soft bell per lantern as it floats out (eighths, a falling run as the
   lanterns get smaller), a tiny tick as each hangs on the string, the closing phrase, the lid tock (17.0), the light
   wave as a rising bell run on sixteenths into the D strum at 18.5, then 2 s of ring-out with a cosine fade.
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


def koto(freq, dur=0.9, vol=0.1, seed=0):
    """plucked string with a bright attack and a tiny pitch drop (a koto-like 'pin')."""
    y = pluck(freq, dur, vol=1.0, damp=0.9955, seed=seed) + 0.35 * pluck(2 * freq, dur, vol=1.0, damp=0.993, seed=seed + 7)
    t = np.arange(len(y)) / SR
    y += 0.25 * np.sin(2 * np.pi * freq * t * (1 + 0.006 * np.exp(-t / 0.05))) * np.exp(-t / 0.35)
    return vol * y / (np.abs(y).max() + 1e-9)


def tock(pitch=1.0, vol=0.4, seed=0):
    """hollow wooden block."""
    rng = np.random.default_rng(seed)
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.006)
    body = np.sin(2 * np.pi * 640 * pitch * t) * np.exp(-t / 0.05) + 0.45 * np.sin(2 * np.pi * 1530 * pitch * t) * \
        np.exp(-t / 0.018) + 0.3 * np.sin(2 * np.pi * 330 * pitch * t) * np.exp(-t / 0.07)
    y = 0.35 * noise / (np.abs(noise).max() + 1e-6) + body
    return vol * y / np.abs(y).max()


def rustle(dur, vol=0.06, seed=0):
    """paper crinkle that swells into its end (the landing)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    hp = x - np.convolve(x, np.ones(12) / 12, "same")
    grains = (rng.random(n) < 0.004).astype(float)
    genv = np.convolve(grains, np.exp(-np.arange(int(0.006 * SR)) / (0.0015 * SR)), "same")
    env = (t / dur) ** 2.2
    y = hp * (0.25 + genv) * env
    return vol * y / (np.abs(y).max() + 1e-9)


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
    env = np.sin(np.pi * t / dur) ** 1.5
    a = 0.02 + 0.22 * env
    out = np.zeros(n)
    s = 0.0
    for i in range(n):
        s += a[i] * (x[i] - s)
        out[i] = s
    st = np.stack([out * (0.6 + 0.4 * np.cos(2 * np.pi * t / dur)), out * (0.6 - 0.4 * np.cos(2 * np.pi * t / dur))], 1)
    return vol * st * env[:, None] / (np.abs(out).max() + 1e-9)


def whoomph(vol=0.12, seed=5):
    """the candle catching: a soft low swell of air."""
    rng = np.random.default_rng(seed)
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    lp = np.convolve(x, np.ones(60) / 60, "same")
    env = np.minimum(1, t / 0.02) * np.exp(-t / 0.25)
    y = lp * env + 0.5 * np.sin(2 * np.pi * 110 * t) * env
    return vol * y / (np.abs(y).max() + 1e-9)


def tick(vol=0.05):
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    return vol * np.sin(2 * np.pi * 2600 * t) * np.exp(-t / 0.004)


def pad(dur, vol=0.04):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * note(nm) * t + p) for nm, a, p in (("D2", 1.0, 0), ("A2", 0.55, 1), ("D3", 0.3, 2),
                                                                       ("A3", 0.12, 3)))
    y *= (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    env = np.minimum(1, t / 2.5) * np.minimum(1, (dur - t) / 1.5)
    return vol * y * env


def night(dur, vol=0.02, seed=9):
    """soft water lapping and far crickets (chirps on the sixteenth grid)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    water = np.convolve(x, np.ones(240) / 240, "same")
    water *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.37 * t) * np.sin(2 * np.pi * 0.23 * t + 1)
    water /= np.abs(water).max() + 1e-9
    cr = np.zeros(n)
    for k in range(int(dur / 0.125)):
        if rng.random() < 0.35:
            i = int(k * 0.125 * SR)
            m = int(0.05 * SR)
            tt = np.arange(m) / SR
            chirp = np.sin(2 * np.pi * 4700 * tt) * (0.5 + 0.5 * np.sin(2 * np.pi * 60 * tt)) * np.sin(np.pi * tt / tt[-1])
            cr[i:i + m] += chirp[: max(0, min(m, n - i))]
    st = np.stack([0.7 * water + 0.10 * cr, 0.7 * water + 0.10 * np.roll(cr, 900)], 1)
    return vol * st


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


# the theme (yo pentatonic in D); A plays its first 11 notes on the music box, B plays all 16 on the koto
THEME = ["A4", "B4", "D5", "E5", "D5", "B4", "A4", "B4", "D5", "E5", "G5", "E5", "D5", "B4", "A4", "A4"]
BASS = ["D3", "A2", "G2", "A2", "D3", "B2", "G2", "A2"]
CLOSE = ["D5", "E5", "G5", "A5", "B5", "A5", "G5"]                   # 14.0 .. 17.0, one per beat
WAVE = ["A4", "B4", "D5", "E5", "G5", "A5", "B5", "D6", "E6", "G6"]   # sixteenths 17.25 .. 18.375


def build(path):
    dry, wet = Track(TL.DUR), Track(TL.DUR)
    st = night(TL.DUR, 0.018)
    dry.add(st, 0.0)
    dry.add(pad(TL.T_LAND[0] + 1.0, 0.032), 0.0)
    # A: the candle catches on beat 1, a music box in the dark
    dry.add(whoomph(0.10), TL.T_LIGHT)
    for b in range(11):
        nm = THEME[b]
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), vol=0.045), 0.5 + b * B, pan=0.2 * np.sin(b))
    for k, nm in enumerate(["E5", "G5", "A5"]):                    # pickup triplet into 6.0
        dry.add(koto(note(nm), 0.4, vol=0.06, seed=50 + k), 5.5 + k * B / 3, pan=0.2)

    def play(nm, t, seed, vol=1.0, bell_vol=0.03, trem=True):
        dry.add(koto(note(nm), 0.9, vol=0.10 * vol, seed=seed), t, pan=0.22)
        if trem:
            dry.add(koto(note(nm), 0.5, vol=0.045 * vol, seed=seed + 500), t + B / 2, pan=0.22)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=1.0, vol=bell_vol), t)

    # B: the theme on the koto, 16 beats from 6.0 (the growths land on beats 12..21), softer under the turn
    for b in range(16):
        t = 6.0 + b * B
        play(THEME[b], t, b, vol=0.6 if TL.T_TURN0 <= t < TL.T_WINK1 else 1.0, trem=b != 15)
        if b % 2 == 0:
            dry.add(koto(note(BASS[(b // 2) % len(BASS)]), 1.2, vol=0.11, seed=b + 900), t, pan=-0.25)
    pad2 = pad(TL.DUR - TL.T_LAND[0] + 0.5, 0.026)
    dry.add(pad2, TL.T_LAND[0] - 0.5)
    # growth landings: paper rustle swells in from the eighth before, wooden tock on the beat
    for j, tl in enumerate(TL.T_LAND):
        dry.add(rustle(0.25, 0.05, j), tl - 0.25, pan=0.1)
        dry.add(tock(1.35 - 0.055 * j, 0.24, j), tl)
        wet.add(tock(1.35 - 0.055 * j, 0.10, j + 40), tl)
    # C
    dry.add(whoosh(TL.T_TURN1 - TL.T_TURN0 + 0.1, 0.08), TL.T_TURN0 - 0.05)
    for k, (nm, v) in enumerate((("D6", 0.055), ("A6", 0.035), ("D7", 0.02))):
        wet.add(bell(note(nm), dur=2.5, vol=v), TL.T_SWAP + 0.01 * k)
    dry.add(boop(0.08), TL.T_WINK0 - 0.06)
    # D: settle tock, lid on the next eighth
    dry.add(tock(0.8, 0.34, 77), TL.T_D1)
    dry.add(rustle(0.2, 0.03, 78), TL.T_LID0 + 0.05)
    run = ["D6", "B5", "A5", "G5", "E5", "D5", "B4", "A4", "G4", "E4"]     # lantern 9 .. 0 floating out
    for k, t_ in enumerate(TL.T_OUT):
        wet.add(bell(note(run[k]), dur=1.2, vol=0.04), t_, pan=0.3 - 0.07 * k)
        dry.add(tick(0.05), t_ + TL.OUT_DUR, pan=0.3 - 0.07 * k)
    for b, nm in enumerate(CLOSE):
        play(nm, 14.0 + b * B, 100 + b, vol=0.7, bell_vol=0.015)
    for b, nm in enumerate(["D3", "G2", "A2", "D3"]):
        dry.add(koto(note(nm), 1.4, vol=0.11, seed=950 + b), 14.0 + b * 1.0, pan=-0.25)
    dry.add(tock(0.9, 0.28, 400), TL.T_CLOSE1)
    # the light wave: a rising bell run on the sixteenths, one per lantern, into the strum
    for i, nm in enumerate(WAVE):
        wet.add(bell(note(nm), dur=1.4, vol=0.035 + 0.002 * i), TL.T_WAVE[i], pan=-0.5 + 0.1 * i)
    # the resolve: open-fifth strum on D, bell chord, a last music-box arpeggio, ring out
    for i, nm in enumerate(["D3", "A3", "D4", "A4", "D5", "E5"]):
        dry.add(koto(note(nm), 2.4, vol=0.09, seed=2000 + i), TL.T_STRUM + 0.015 * i)
        wet.add(bell(note(nm[:-1] + str(int(nm[-1]) + 1)), dur=2.2, vol=0.045), TL.T_STRUM + 0.015 * i)
    dry.add(koto(note("D2"), 2.5, vol=0.08, seed=2100), TL.T_STRUM)
    for k, nm in enumerate(["D6", "A6", "B6", "D7"]):
        wet.add(bell(note(nm), dur=2.2, vol=0.03 - 0.004 * k), TL.T_STRUM + 0.5 + 0.25 * k)
    mix = reverb(dry.buf, 1.4, 0.22) + reverb(wet.buf, 2.6, 0.9)
    t = np.arange(len(mix)) / SR
    x = np.clip((t - TL.T_FADE0) / (TL.DUR - TL.T_FADE0), 0, 1)
    mix *= (0.5 + 0.5 * np.cos(np.pi * x))[:, None]
    out = Track(TL.DUR)
    out.buf = mix
    out.write(path, TL.DUR)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "audio.wav"))
