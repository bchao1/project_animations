"""Spectral Tracing fun teaser #4, crime-lab "ENHANCE!" parody, v1 (2026-12-06). numpy + PIL frames -> ffmpeg, no manim.

The enhance meme, made honest. Kyoto torii (prompt 12): the lab shows the model's clean estimate x0-hat on its real token
grid (OURS[12], tokens = (n/2)^2 of 16,384). Early "ENHANCE." commands are refused ("NOT YET: DETAIL IS STILL NOISE",
frontier ring far inside the grid edge). Then each of the 10 real growth steps is one ENHANCE: a scan sweep re-tiles the
whole grid uniformly to the new size, then the view pushes in on the gate characters. "DECODE." shows the real 2048 px
pixels, and the case closes on the measured 3.8x (18.6 s vs 70.6 s full res).

  0.0-3.6   poster: torii on 32 x 32 tokens, target box on the gate sign; two refused ENHANCE commands
  4.2-13.4  10 growths (steps 27, 29, 33, 34, 35, 36, 38, 39, 41, 42): 64 -> 92 -> ... -> 256
  13.8-15.6 DECODE: real pixels of the final image, zoom on the characters
  15.8-20.0 CASE CLOSED card

Numbers: growth_steps(12), frontier(12), tokens(), PROMPTS[12] t_ours / t_full / speedup (common.py). The run clock
splits the measured 18.6 s over the steps with the paper's FLOP model (common.step_times).
Usage: python render_csi_enhance_v1.py l|h | still t1 t2 ...
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (OURS, PROMPTS, SR, Track, cli, clamp, ease, ease_out, fmt, font, frontier,  # noqa: E402
                    growth_steps, step_times, tokens, x0)

IDX = 12
W, H = 1920, 1080
DUR = 20.0
NAME = "ST_csi_enhance_v1"

# palette (original lab-terminal look)
BG = (6, 12, 24)
PANEL = (10, 22, 42)
LINE = (40, 90, 150)
CYAN = (90, 220, 255)
WHITE = (235, 245, 255)
DIM = (110, 140, 170)
RED = (255, 72, 72)
GREEN = (80, 255, 150)
AMBER = (255, 202, 40)
PURPLE = (224, 64, 251)
WARM = (255, 140, 60)

MONO = "IBMPlexMono-Regular.ttf"
MONOB = "IBMPlexMono-Bold.ttf"
COND = "BarlowCondensed-Bold.ttf"

# viewport
V = 900
VX, VY = 70, 120
TARGET = (0.27, 0.12)            # gate characters (fraction of the image), found on final(12)
WIN_DECODE = 0.19

GROW = growth_steps(IDX)                          # [(27, 64, 92), ...]
T_EV = [4.2, 5.1, 6.0, 6.8, 7.6, 8.4, 9.4, 10.3, 11.5, 12.5]   # "ENHANCE." typed at these times
assert len(GROW) == len(T_EV) == 10
TYPE_D, SWEEP0, SWEEP_D, PUSH0, PUSH_D = 0.28, 0.32, 0.34, 0.68, 0.3
REFUSE = [(0.9, 1.45), (2.5, 3.05)]               # (typed, answered)
T_DECODE, T_REVEAL = 13.8, 14.25
T_CLOSE = 15.8

FRONT = frontier(IDX)
CUM = np.concatenate([[0], np.cumsum(step_times(IDX))])      # seconds after each step (sums to measured t_ours)
P = PROMPTS[IDX]

# step(t): anchors so that each growth sweep happens at its real step
_AT = [(0.0, 19.0)] + [(te + SWEEP0, k) for te, (k, _, _) in zip(T_EV, GROW)] + [(T_DECODE, 46.0), (T_REVEAL + 0.6, 50.0)]


def step_at(t):
    ts, ks = zip(*_AT)
    return float(np.interp(t, ts, ks))


def win_of(n):
    return 1.0 if n <= 64 else min(1.0, 40.0 / (n / 2))


def view_at(t):
    """(window size, centre x, centre y) in image fractions."""
    w = 1.0
    for te, (k, a, b) in zip(T_EV, GROW):
        u = ease((t - te - PUSH0) / PUSH_D)
        if u > 0:
            w = win_of(a) + (win_of(b) - win_of(a)) * u
    u = ease((t - T_REVEAL) / 1.2)
    w = w + (WIN_DECODE - w) * u
    f = (1 - w) / (1 - WIN_DECODE)
    cx = 0.5 + (TARGET[0] - 0.5) * f
    cy = 0.5 + (TARGET[1] - 0.5) * f
    cx = clamp(cx, w / 2, 1 - w / 2)
    cy = clamp(cy, w / 2, 1 - w / 2)
    return w, cx, cy


def grid_at(t):
    """(old n, new n, sweep fraction 0..1) of the token grid shown at t."""
    n_old, n_new, u = 64, 64, 1.0
    for te, (k, a, b) in zip(T_EV, GROW):
        if t >= te + SWEEP0:
            n_old, n_new = a, b
            u = clamp((t - te - SWEEP0) / SWEEP_D)
    return n_old, n_new, u


# ------------------------------------------------------------------ image layers
_TOK = {}


def tok_img(step, n):
    key = (step, n)
    if key not in _TOK:
        a = x0(IDX, step)
        t = n // 2
        _TOK[key] = np.asarray(Image.fromarray(a).resize((t, t), Image.BOX), np.uint8)
    return _TOK[key]


_FIN = {}


def fin_img():
    if "f" not in _FIN:
        _FIN["f"] = np.asarray(Image.open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "data/capture_v3/12/final.png")).convert("RGB"))
    return _FIN["f"]


def view_tokens(tok, w, cx, cy, lines=True):
    """nearest-neighbour view of a t x t token image through the window, with dark token borders."""
    t = tok.shape[0]
    u = (cx - w / 2) + (np.arange(V) + 0.5) / V * w
    v = (cy - w / 2) + (np.arange(V) + 0.5) / V * w
    ix = np.clip((u * t).astype(int), 0, t - 1)
    iy = np.clip((v * t).astype(int), 0, t - 1)
    out = tok[iy][:, ix].astype(np.float32)
    if lines:
        tile = V / (w * t)
        if tile > 5:
            ex = np.r_[False, ix[1:] != ix[:-1]]
            ey = np.r_[False, iy[1:] != iy[:-1]]
            a = 0.55 if tile > 10 else 0.35
            out[:, ex] *= 1 - a
            out[ey, :] *= 1 - a
    return out


def view_pixels(img, w, cx, cy):
    hh = img.shape[0]
    x0_, y0_ = (cx - w / 2) * hh, (cy - w / 2) * hh
    crop = Image.fromarray(img).crop((int(x0_), int(y0_), int(x0_ + w * hh), int(y0_ + w * hh)))
    return np.asarray(crop.resize((V, V), Image.LANCZOS), np.float32)


def viewport(t):
    k = int(step_at(t))
    w, cx, cy = view_at(t)
    n_old, n_new, u = grid_at(t)
    if t < T_REVEAL:
        k_new = k
        new = view_tokens(tok_img(min(k_new, 49), n_new), w, cx, cy)
        if u < 1:
            old = view_tokens(tok_img(max(0, k_new - 1), n_old), w, cx, cy)
            y = int(u * V)
            out = old
            out[:y] = new[:y]
            # bright scan line
            y0_, y1_ = max(0, y - 3), min(V, y + 3)
            out[y0_:y1_] = out[y0_:y1_] * 0.3 + np.array(CYAN, np.float32) * 0.7
            gl = np.clip(np.arange(V) - y + 40, 0, 40) / 40.0
            out *= 1 + 0.25 * (1 - np.abs(np.arange(V) - y)[:, None] / 60).clip(0, 1)[..., None] * 0
            _ = gl
        else:
            out = new
    else:
        tok = view_tokens(tok_img(49, 256), w, cx, cy, lines=False)
        pix = view_pixels(fin_img(), w, cx, cy)
        a = ease((t - T_REVEAL) / 0.45)
        out = tok * (1 - a) + pix * a
    # flash after each sweep
    for te in T_EV:
        d = t - (te + SWEEP0 + SWEEP_D)
        if 0 <= d < 0.18:
            out = out + (255 - out) * 0.35 * (1 - d / 0.18)
    d = t - T_REVEAL
    if 0 <= d < 0.25:
        out = out + (255 - out) * 0.5 * (1 - d / 0.25)
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ static chrome
def _chrome():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # subtle grid background
    for x in range(0, W, 40):
        d.line([(x, 0), (x, H)], fill=(10, 20, 36))
    for y in range(0, H, 40):
        d.line([(0, y), (W, y)], fill=(10, 20, 36))
    # header
    d.rectangle([0, 0, W, 76], fill=(8, 18, 34))
    d.line([(0, 76), (W, 76)], fill=LINE, width=2)
    d.text((70, 38), "FORENSIC IMAGE LAB", font=font(MONOB, 30), fill=CYAN, anchor="lm")
    d.text((470, 38), "//  CASE 12: THE GATE SIGN", font=font(MONO, 26), fill=DIM, anchor="lm")
    # viewport frame
    d.rectangle([VX - 6, VY - 6, VX + V + 5, VY + V + 5], outline=LINE, width=2)
    # right panel
    d.rectangle([1030, 120, 1850, 1020], fill=PANEL, outline=LINE, width=2)
    d.text((1060, 150), "TERMINAL", font=font(MONOB, 22), fill=DIM, anchor="lm")
    d.line([(1030, 172), (1850, 172)], fill=LINE, width=1)
    d.line([(1030, 640), (1850, 640)], fill=LINE, width=1)
    d.text((1060, 668), "ANALYSIS", font=font(MONOB, 22), fill=DIM, anchor="lm")
    return np.asarray(im)


CHROME = None


def scan(arr):
    arr[::3] = (arr[::3] * 0.82).astype(np.uint8)
    return arr


def corner_box(d, x0_, y0_, x1, y1, col, L=28, w=4):
    for (ax, ay, sx, sy) in ((x0_, y0_, 1, 1), (x1, y0_, -1, 1), (x0_, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(ax, ay), (ax + sx * L, ay)], fill=col, width=w)
        d.line([(ax, ay), (ax, ay + sy * L)], fill=col, width=w)


# ------------------------------------------------------------------ terminal log
def log_lines(t):
    """list of (text, colour, chars shown) for the terminal at time t."""
    out = []

    def typed(s, t0, col=WHITE, dur=TYPE_D):
        if t >= t0:
            out.append((s, col, int(clamp((t - t0) / dur) * len(s))))

    def said(s, t0, col):
        if t >= t0:
            out.append((s, col, len(s)))

    said("> OPEN CASE 12", 0.0, WHITE)
    said("  model's clean estimate, step 20 of 50", 0.0, DIM)
    for (tt, ta) in REFUSE:
        k = int(step_at(ta))
        typed("> ENHANCE.", tt)
        said("NOT YET: DETAIL IS STILL NOISE", ta, RED)
        said(f"  detail up to ring {FRONT[k]}, grid holds {OURS[IDX][k] // 2}", ta + 0.05, DIM)
    for te, (k, a, b) in zip(T_EV, GROW):
        typed("> ENHANCE.", te)
        said(f"GRID {a} -> {b}   {fmt(tokens(b))} of 16,384 tokens", te + SWEEP0, CYAN)
    typed("> DECODE.", T_DECODE)
    said("SIGN READABLE.", T_REVEAL + 0.4, GREEN)
    return out


def draw_log(d, t):
    lines = log_lines(t)
    lines = lines[-13:]
    y = 205
    f = font(MONO, 26)
    for s, col, nch in lines:
        d.text((1060, y), s[:nch], font=f, fill=col, anchor="lm")
        if nch < len(s):
            # cursor
            x = 1060 + f.getlength(s[:nch])
            d.rectangle([x + 2, y - 13, x + 16, y + 13], fill=col)
        y += 28
    # blinking idle cursor
    if (not lines or lines[-1][2] == len(lines[-1][0])) and int(t * 2.5) % 2 == 0 and t < T_CLOSE:
        d.text((1060, y), "> _", font=f, fill=WHITE, anchor="lm")


def draw_analysis(d, t):
    k = min(49, int(step_at(t)))
    n_old, n_new, u = grid_at(t)
    n = n_new if u >= 0.5 else n_old
    if t >= T_REVEAL:
        n = 256
    fr = FRONT[k]
    fM = font(MONO, 26)
    fB = font(MONOB, 30)
    x = 1060
    d.text((x, 712), f"STEP  {k + 1:2d} / 50", font=fB, fill=WHITE, anchor="lm")
    d.text((x + 400, 712), f"RUN CLOCK {CUM[k + 1] if t < T_REVEAL else P['t_ours']:5.1f} s", font=fB,
           fill=AMBER, anchor="lm")
    d.text((x, 756), f"GRID  {n} x {n} latent", font=fM, fill=CYAN, anchor="lm")
    d.text((x + 400, 756), f"{fmt(tokens(n)):>6} of 16,384 tokens", font=fM, fill=CYAN, anchor="lm")
    # frequency gauge: 0..128 rings
    gx0, gx1, gy = x, 1820, 872
    sc = (gx1 - gx0) / 128
    d.text((x, 795), "FREQUENCY RINGS 0 ... 128", font=font(MONO, 20), fill=DIM, anchor="lm")
    d.rectangle([gx0, gy - 18, gx1, gy + 18], outline=LINE, width=2)
    # noise everywhere (static texture)
    rng = np.random.default_rng(int(t * 30))
    for i in range(160):
        xx = gx0 + rng.uniform(0, gx1 - gx0)
        d.line([(xx, gy - 16), (xx, gy + 16)], fill=(30, 50, 80))
    # emerged detail
    d.rectangle([gx0 + 2, gy - 16, gx0 + fr * sc, gy + 16], fill=WARM)
    # grid edge
    ex = gx0 + (n / 2) * sc
    d.rectangle([ex - 2, gy - 30, ex + 2, gy + 30], fill=AMBER)
    fx = gx0 + fr * sc
    d.text((fx, gy + 44), f"detail: ring {fr}", font=font(MONO, 22), fill=WARM,
           anchor="lm" if fr <= 12 else ("rm" if fx > gx1 - 120 else "mm"))
    d.text((ex, gy - 42), f"grid edge {n // 2}", font=font(MONO, 22), fill=AMBER,
           anchor="rm" if ex > gx1 - 120 else "mm")
    # verdict line
    if t < T_REVEAL:
        if t < T_EV[0]:
            s, col = "past the detail: only noise. wait.", DIM
        else:
            s, col = "the grid grows right behind the detail.", AMBER
        d.text((x, 975), s, font=font(MONO, 24), fill=col, anchor="lm")


# ------------------------------------------------------------------ end card
def draw_close(im, t):
    a = ease_out((t - T_CLOSE) / 0.5)
    if a <= 0:
        return
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([1030, 120, 1850, 1020], fill=(6, 14, 28, int(255 * a)))
    if t >= T_CLOSE + 0.15:
        u = back_out_s((t - T_CLOSE - 0.15) / 0.35)
        st = Image.new("RGBA", (760, 170), (0, 0, 0, 0))
        sd = ImageDraw.Draw(st)
        sd.rounded_rectangle([6, 6, 754, 164], radius=14, outline=RED + (255,), width=8)
        sd.text((380, 88), "CASE CLOSED", font=font(COND, 118), fill=RED + (255,), anchor="mm")
        s = (1.6 - 0.6 * u) * 0.82
        st = st.resize((int(760 * s), int(170 * s)), Image.LANCZOS).rotate(6, expand=True, resample=Image.BICUBIC)
        ov.alpha_composite(st, (1440 - st.width // 2, 300 - st.height // 2))
    if t >= T_CLOSE + 0.9:
        b = ease_out((t - T_CLOSE - 0.9) / 0.4)
        c = PURPLE + (int(255 * b),)
        d.text((1440, 520), f"{P['speedup']:.1f}x faster", font=font(COND, 130), fill=c, anchor="mm")
        d.text((1440, 615), "than full resolution", font=font(MONO, 32), fill=WHITE + (int(255 * b),), anchor="mm")
        d.text((1440, 672), f"ours {P['t_ours']:.1f} s  |  full res {P['t_full']:.1f} s", font=font(MONOB, 32),
               fill=AMBER + (int(255 * b),), anchor="mm")
    if t >= T_CLOSE + 1.7:
        b = ease_out((t - T_CLOSE - 1.7) / 0.4)
        d.text((1440, 800), "SPECTRAL TRACING", font=font(COND, 84), fill=CYAN + (int(255 * b),), anchor="mm")
        d.text((1440, 880), "enhance only when the detail is there", font=font(MONO, 30),
               fill=WHITE + (int(255 * b),), anchor="mm")
    im.alpha_composite(ov)


def back_out_s(x, s=1.7):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


# ------------------------------------------------------------------ frame
def frame(t):
    global CHROME
    if CHROME is None:
        CHROME = _chrome()
    arr = CHROME.copy()
    arr[VY:VY + V, VX:VX + V] = viewport(t)
    im = Image.fromarray(arr).convert("RGBA")
    d = ImageDraw.Draw(im)
    # REC blink + clock in header
    if int(t * 2) % 2 == 0:
        d.ellipse([1640, 26, 1664, 50], fill=RED)
    d.text((1680, 38), "REC", font=font(MONOB, 26), fill=RED, anchor="lm")
    d.text((1850, 38), f"00:{int(t):02d}:{int((t % 1) * 60):02d}", font=font(MONO, 22), fill=DIM, anchor="rm")
    # target box on the gate sign (in viewport coordinates)
    w, cx, cy = view_at(t)
    bw = 0.2
    tx0 = (TARGET[0] - bw / 2 - (cx - w / 2)) / w * V + VX
    ty0 = (TARGET[1] - bw / 2 - (cy - w / 2)) / w * V + VY
    tx1 = tx0 + bw / w * V
    ty1 = ty0 + bw / w * V
    if t < T_REVEAL + 0.3:
        col = AMBER if int(t * 3) % 2 == 0 or t > 4 else WHITE
        corner_box(d, max(VX + 8, tx0), max(VY + 8, ty0), min(VX + V - 8, tx1), min(VY + V - 8, ty1), col)
        if ty0 > VY + 40:
            d.text((tx0, ty0 - 14), "TARGET: GATE SIGN", font=font(MONOB, 22), fill=col, anchor="lb")
    # centre crosshair
    cxp, cyp = VX + V // 2, VY + V // 2
    d.line([(cxp - 22, cyp), (cxp - 8, cyp)], fill=CYAN, width=2)
    d.line([(cxp + 8, cyp), (cxp + 22, cyp)], fill=CYAN, width=2)
    d.line([(cxp, cyp - 22), (cxp, cyp - 8)], fill=CYAN, width=2)
    d.line([(cxp, cyp + 8), (cxp, cyp + 22)], fill=CYAN, width=2)
    # viewport caption
    zoom = 1 / w
    d.text((VX, VY + V + 30), f"ZOOM {zoom:4.1f}x", font=font(MONO, 24), fill=DIM, anchor="lm")
    src = "x0-hat on its token grid" if t < T_REVEAL else "decoded 2048 x 2048 pixels"
    d.text((VX + V, VY + V + 30), src, font=font(MONO, 24), fill=DIM, anchor="rm")
    draw_log(d, t)
    if t < T_CLOSE + 0.5:
        draw_analysis(d, t)
    draw_close(im, t)
    out = np.asarray(im.convert("RGB")).copy()
    # scan lines + vignette
    out = scan(out)
    # fade in/out
    if t < 0.0:
        pass
    if t > DUR - 0.4:
        out = (out * clamp((DUR - t) / 0.4)).astype(np.uint8)
    return out


# ------------------------------------------------------------------ audio
def build_audio(path):
    from scipy.signal import butter, lfilter
    rng = np.random.default_rng(1)
    tr = Track(DUR)
    n = int(DUR * SR)
    tt = np.arange(n) / SR
    # tense pulse: low saw at 55 Hz, low-passed, pulsing at 2 Hz; speeds up after the first growth
    saw = 2 * ((55 * tt) % 1) - 1 + 0.6 * (2 * ((55.4 * tt) % 1) - 1)
    b, a = butter(2, 260 / (SR / 2))
    saw = lfilter(b, a, saw)
    rate = np.where(tt < 4.2, 2.0, np.where(tt < T_DECODE, 3.0, 2.0))
    ph = np.cumsum(rate) / SR
    env = np.exp(-((ph % 1) * 6.0))
    env *= np.clip((T_CLOSE + 0.2 - tt) / 0.3, 0, 1)
    tr.add(0.5 * saw * env, 0)
    # high tension pad (fifth), rising slightly with steps
    pad = 0.05 * (np.sin(2 * np.pi * 220 * tt) + np.sin(2 * np.pi * 330 * tt)) * np.clip((T_CLOSE - tt) / 0.5, 0, 1)
    tr.add(pad * np.clip(tt / 1.5, 0, 1), 0)

    def click(t0):
        m = int(0.012 * SR)
        y = rng.uniform(-1, 1, m) * np.exp(-np.arange(m) / (0.002 * SR))
        bb, aa = butter(2, [1500 / (SR / 2), 6000 / (SR / 2)], btype="band")
        tr.add(0.45 * lfilter(bb, aa, y), t0, pan=rng.uniform(-0.3, 0.3))

    def typing(t0, s, dur=TYPE_D):
        for i in range(len(s)):
            click(t0 + i * dur / len(s))

    def beep(f, t0, d=0.09, vol=0.18, kind="sine"):
        m = int(d * SR)
        x = np.arange(m) / SR
        y = np.sin(2 * np.pi * f * x) if kind == "sine" else np.sign(np.sin(2 * np.pi * f * x))
        tr.add(vol * y * np.minimum(1, (d - x) / 0.01), t0)

    def whoosh(t0, d=0.4, up=True):
        m = int(d * SR)
        y = rng.normal(0, 1, m)
        out = np.zeros(m)
        seg = 256
        for i in range(0, m, seg):
            fr = i / m
            fc = 300 + (5000 if up else 2000) * (fr if up else 1 - fr)
            bb, aa = butter(2, min(0.99, fc / (SR / 2)))
            out[i:i + seg] = lfilter(bb, aa, y[i:i + seg])
        out *= np.sin(np.pi * np.arange(m) / m) ** 2
        tr.add(0.5 * out / (np.abs(out).max() + 1e-9), t0)

    for tt_, ta in REFUSE:
        typing(tt_, "> ENHANCE.")
        beep(180, ta, 0.22, 0.22, "square")
        beep(150, ta + 0.25, 0.22, 0.18, "square")
    for i, te in enumerate(T_EV):
        typing(te, "> ENHANCE.")
        whoosh(te + SWEEP0 - 0.05, SWEEP_D + 0.15)
        beep(880 * 2 ** (i / 12), te + SWEEP0 + SWEEP_D, 0.07, 0.16)
        beep(1320 * 2 ** (i / 12), te + SWEEP0 + SWEEP_D + 0.08, 0.06, 0.12)
    typing(T_DECODE, "> DECODE.")
    whoosh(T_REVEAL - 0.1, 0.6)
    for k, f in enumerate([660, 880, 1320]):
        beep(f, T_REVEAL + 0.4 + k * 0.08, 0.1, 0.16)
    # CASE CLOSED: stamp thud + chord
    m = int(0.35 * SR)
    x = np.arange(m) / SR
    thud = np.sin(2 * np.pi * (90 * x - 60 * x ** 2)) * np.exp(-x / 0.08)
    tr.add(0.9 * thud, T_CLOSE + 0.2)
    m = int(3.2 * SR)
    x = np.arange(m) / SR
    chord = sum(np.sin(2 * np.pi * f * x) for f in (220, 277.2, 329.6, 440)) * np.exp(-x / 1.4) * np.minimum(1, x / 0.02)
    tr.add(0.12 * chord, T_CLOSE + 1.0)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
