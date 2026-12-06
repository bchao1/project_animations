"""Spectral Tracing, 20-s speed-climbing broadcast teaser, v1 (numpy + PIL frames -> ffmpeg, synthesized arena sound).

A fictional speed-climbing final. Two lanes, one 50-hold wall: one hold = one denoising step of the climber prompt (14).
Each climber carries a backpack of tokens. Full res carries all 16,384 tokens from hold 1. Spectral Tracing starts with
1,024 (latent 64) and picks up more only at its 11 real growth steps (OURS[14]), so its early holds are fast.

  0.0-2.1   poster / title card: final image, the two lanes and their packs
  2.1-3.4   wall view, start beeps
  3.4-10.0  race clock x2: ours flies up the first 35 holds, slows as its pack fills, tops out at 13.2 s
 10.0-11.0  ours celebration (buzzer, confetti), full res still low on the wall
 11.0-14.8  race clock ramps to x16 (shown on the clock bug), full res tops out at 70.5 s
 15.0-20.0  results card: 13.2 s vs 70.5 s, 5.3x faster

Numbers: common.py. Times per hold = step_times() (measured totals 13.2 s / 70.5 s, split per step by the paper's
FLOP model). Packs = (n/2)^2 tokens of the real schedule. Monitors = the REAL decoded x_t of each arm per step.
Usage: python render_speed_climb_v1.py l|h | still t ...
"""
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import butter, lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (FULL, OURS, PROMPTS, SR, Track, clamp, back_out, cli, ease, ease_out, final, fmt, font,  # noqa
                    step_times, tokens, xt, token_mosaic)

NAME = "ST_speed_climb_v1"
DUR = 20.0
W, H = 1920, 1080
S = 2                                   # supersampling: draw at 2x, downscale

AMBER = (255, 202, 40)
AMBER_D = (150, 105, 10)
STEEL = (140, 170, 205)
STEEL_D = (60, 80, 110)
PURPLE = (224, 64, 251)
WHITE = (255, 255, 255)
OFFW = (232, 234, 238)
INK = (14, 16, 22)
GREY = (138, 138, 138)
RED = (255, 82, 82)
GREEN = (60, 220, 120)

F_XB = "BarlowCondensed-ExtraBoldItalic.ttf"
F_BI = "BarlowCondensed-BoldItalic.ttf"
F_B = "BarlowCondensed-Bold.ttf"
F_SB = "BarlowCondensed-SemiBold.ttf"
F_TK = "TitilliumWeb-Black.ttf"
F_TB = "TitilliumWeb-Bold.ttf"

# ------------------------------------------------------------------ race data
ST_OURS = step_times(14)                        # s per hold (sum 13.24)
ST_FULL = step_times(14, FULL)                  # s per hold (sum 70.50)
END_OURS = np.cumsum(ST_OURS)
END_FULL = np.cumsum(ST_FULL)
T_OURS, T_FULL = float(END_OURS[-1]), float(END_FULL[-1])
SPEEDUP = PROMPTS[14]["speedup"]
GROW = [k for k in range(1, 50) if OURS[14][k] != OURS[14][k - 1]]

T_TITLE_OUT = 2.1
BEEPS = (2.5, 2.9, 3.3)
T_GO = 3.7
T_RAMP0, T_RAMP1 = 11.0, 11.7
RATE_A, RATE_B = 2.0, 16.0
T_END = 15.0

# race time r(v) by integrating the clock rate
_V = np.linspace(0, DUR, 20001)
_rate = np.where(_V < T_GO, 0.0,
                 np.where(_V < T_RAMP0, RATE_A,
                          RATE_A + (RATE_B - RATE_A) * np.clip((_V - T_RAMP0) / (T_RAMP1 - T_RAMP0), 0, 1)))
_R = np.concatenate([[0], np.cumsum(0.5 * (_rate[1:] + _rate[:-1]) * np.diff(_V))])


def race(v):
    return min(float(np.interp(v, _V, _R)), T_FULL)


V_OURS = float(np.interp(T_OURS, _R, _V))       # video time when ours tops out
V_FULL = float(np.interp(T_FULL, _R, _V))
V_DETAIL = float(np.interp(END_OURS[34], _R, _V))   # growth at step 35: the burst of pickups starts


def rate_at(v):
    return 0.0 if v >= V_FULL else float(np.interp(v, _V, _rate))


def progress(r, ends):
    """holds done (float 0..50) at race time r."""
    if r <= 0:
        return 0.0
    k = int(np.searchsorted(ends, r, side="right"))
    if k >= 50:
        return 50.0
    t0 = ends[k - 1] if k > 0 else 0.0
    return k + (r - t0) / (ends[k] - t0)


# ------------------------------------------------------------------ geometry (1x px)
WALL_X0, WALL_X1 = 770, 1150
LANE_CX = (865, 1055)                   # left = full res, right = ours
WALL_Y0, WALL_Y1 = 150, 1010            # top pad, bottom
HOLD_Y = lambda p: WALL_Y1 - 40 - p * (WALL_Y1 - 40 - (WALL_Y0 + 80)) / 50.0   # noqa: E731
ROUTE_DX = lambda p: 34 * math.sin(p * 1.37) + 12 * math.sin(p * 0.53 + 1)       # noqa: E731
MON = [(90, 160), (1350, 160)]          # monitor top-left
MON_W = 480
IMG = 440

# ------------------------------------------------------------------ assets (built once, before the pool forks)
_A = {}


def assets():
    if _A:
        return _A
    ip = IMG * S
    o, f = [], []
    for k in range(50):
        n = int(OURS[14][k])
        o.append(token_mosaic(xt(k, "cont_mode"), n, ip, gap=0.0))
        f.append(token_mosaic(xt(k, "fullres"), 256, ip, gap=0.0))
    _A["ours"], _A["full"] = o, f
    fin = final(14, 1024)
    _A["fin_mon"] = np.asarray(Image.fromarray(fin).resize((ip, ip), Image.LANCZOS))
    _A["fin_big"] = np.asarray(Image.fromarray(fin).resize((620 * S, 620 * S), Image.LANCZOS))
    _A["bg"] = background()
    return _A


def background():
    """arena: dark gradient, spotlights, crowd silhouettes, the wall with panels and holds."""
    w, h = W * S, H * S
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0] = 10 + 14 * y
    base[..., 1] = 13 + 18 * y
    base[..., 2] = 24 + 34 * y
    # spotlights
    for cx, a in ((0.25, 0.20), (0.75, 0.20), (0.5, 0.28)):
        d = np.exp(-((x - cx) ** 2) / 0.012 - ((y - 0.0) ** 2) / 0.9)
        base += (a * 255 * d)[..., None] * np.array([0.55, 0.62, 0.8])
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # crowd rows (bottom)
    rng = np.random.default_rng(3)
    for row in range(4):
        yy = (1012 + row * 22) * S
        for xx in range(0, W, 13):
            j = xx + rng.integers(-4, 5)
            r = rng.integers(7, 11)
            c = int(22 + 10 * row + rng.integers(0, 14))
            d.ellipse([(j - r) * S, yy - r * S, (j + r) * S, yy + r * S], fill=(c, c + 2, c + 10))
            d.rectangle([(j - r - 2) * S, yy + (r - 2) * S, (j + r + 2) * S, yy + 40 * S], fill=(c, c + 2, c + 10))
    # wall
    d.rectangle([WALL_X0 * S - 10 * S, WALL_Y0 * S - 14 * S, WALL_X1 * S + 10 * S, WALL_Y1 * S], fill=(26, 29, 37))
    for li, cx in enumerate(LANE_CX):
        x0, x1 = cx - 90, cx + 90
        col = (44, 50, 64) if li == 0 else (52, 47, 40)
        d.rectangle([x0 * S, WALL_Y0 * S, x1 * S, WALL_Y1 * S], fill=col)
        for py in range(WALL_Y0, WALL_Y1, 60):
            d.line([x0 * S, py * S, x1 * S, py * S], fill=tuple(c - 10 for c in col), width=2 * S)
        for py in range(WALL_Y0 + 15, WALL_Y1, 30):
            for px in range(x0 + 15, x1, 30):
                d.ellipse([(px - 1.5) * S, (py - 1.5) * S, (px + 1.5) * S, (py + 1.5) * S],
                          fill=tuple(c - 16 for c in col))
        hc = tuple(int(c * 0.55) for c in (STEEL if li == 0 else AMBER))
        for j in range(1, 51):
            hx, hy = cx + ROUTE_DX(j), HOLD_Y(j)
            r = 6 if j % 10 else 8
            d.ellipse([(hx - r) * S, (hy - r * 0.8) * S, (hx + r) * S, (hy + r * 0.8) * S], fill=hc,
                      outline=(18, 18, 22), width=S)
        for j in range(0, 51, 10):
            hy = HOLD_Y(j)
            tx_ = x0 - 8 if li == 0 else x1 + 8
            d.line([(tx_ - 6) * S, hy * S, (tx_ + 6) * S, hy * S], fill=GREY, width=S)
            d.text(((tx_ - 12 if li == 0 else tx_ + 12) * S, hy * S), str(j), font=font(F_B, 16 * S), fill=GREY,
                   anchor="rm" if li == 0 else "lm")
    # lane divider strip
    d.rectangle([958 * S, WALL_Y0 * S, 962 * S, WALL_Y1 * S], fill=(20, 22, 28))
    return np.asarray(img)


# ------------------------------------------------------------------ drawing helpers (coords in 1x px)
def R(*a):
    return [v * S for v in a]


def T(d, x, y, s, fnt, size, fill, anchor="la"):
    d.text((x * S, y * S), s, font=font(fnt, int(size * S)), fill=fill, anchor=anchor)


def tw(s, fnt, size):
    return font(fnt, int(size * S)).getlength(s) / S


def para(d, x0, y0, w, h, fill, slant=12):
    d.polygon(R(x0 + slant, y0, x0 + w + slant, y0, x0 + w, y0 + h, x0, y0 + h), fill=fill)


def ik(sx, sy, tx_, ty, l1, l2, bend):
    """2-bone IK: shoulder (sx,sy) -> target; returns elbow, hand. bend = +1/-1 elbow side."""
    dx, dy = tx_ - sx, ty - sy
    dist = math.hypot(dx, dy)
    dist_c = min(dist, l1 + l2 - 0.5)
    if dist > 1e-6:
        tx_, ty = sx + dx / dist * dist_c, sy + dy / dist * dist_c
    a = math.atan2(ty - sy, tx_ - sx)
    cosb = clamp((l1 * l1 + dist_c * dist_c - l2 * l2) / (2 * l1 * max(dist_c, 1e-6)), -1, 1)
    b = math.acos(cosb)
    ex, ey = sx + l1 * math.cos(a + bend * b), sy + l1 * math.sin(a + bend * b)
    return (ex, ey), (tx_, ty)


def tri(x):
    x = x % 2.0
    return x if x < 1 else 2 - x


def climber(d, cx, p, col, col_d, pack_tok, pack_pop, celebrate=0.0, t=0.0):
    """climber seen from behind at hold progress p, carrying a pack (area = tokens) on the back."""
    K = 1.6
    for j in range(1, int(min(p, 50)) + 1):          # touched holds light up
        hx, hy = cx + ROUTE_DX(j), HOLD_Y(j)
        r = 6 if j % 10 else 8
        d.ellipse(R(hx - r, hy - r * 0.8, hx + r, hy + r * 0.8), fill=col, outline=(18, 18, 22), width=S)
    hip_y = HOLD_Y(p) + 4
    hip_x = cx + ROUTE_DX(p) * 0.45
    sh_y = hip_y - 26 * K
    sh_x = hip_x + 3 * math.sin(p * math.pi)
    l1 = l2 = 14 * K
    if celebrate > 0:
        wave = math.sin(t * 14)
        hands = [(sh_x - 22 * K, sh_y - 22 * K - 4 * wave), (sh_x + 22 * K, sh_y - 22 * K + 4 * wave)]
    else:
        hands = []
        for side, ph in ((-1, 0.0), (1, 1.0)):
            reach = (14 + 12 * tri(2 * p + ph)) * K
            hands.append((sh_x + side * 13 * K, sh_y - reach))
    feet = []
    for side, ph in ((-1, 1.0), (1, 0.0)):
        drop = (24 + 7 * tri(2 * p + ph)) * K
        feet.append((hip_x + side * 12 * K, hip_y + drop))
    side_ = 72.0 * math.sqrt(pack_tok / 16384.0) * (1 + 0.35 * pack_pop)   # pack area = tokens
    pcx, pcy = sh_x, sh_y + 12 * K
    d.rounded_rectangle(R(pcx - side_ / 2, pcy - side_ * 0.45, pcx + side_ / 2, pcy + side_ * 0.55),
                        radius=max(2, side_ * 0.16) * S, fill=col_d, outline=col, width=max(2, int(1.8 * S)))
    if side_ > 30:
        d.line(R(pcx - side_ * 0.32, pcy + side_ * 0.1, pcx + side_ * 0.32, pcy + side_ * 0.1), fill=col, width=S)
    for sd, (fx, fy) in zip((-1, 1), feet):
        hx = hip_x + sd * 5 * K
        (kx, ky), (ax, ay) = ik(hx, hip_y, fx, fy, 15 * K, 15 * K, -sd)
        d.line(R(hx, hip_y, kx, ky, ax, ay), fill=(38, 40, 48), width=int(6.5 * K * S), joint="curve")
        d.ellipse(R(ax - 4 * K, ay - 2.5 * K, ax + 4 * K, ay + 2.5 * K), fill=(20, 20, 24))
    for sd, (hx_, hy_) in zip((-1, 1), hands):
        sx = sh_x + sd * 8 * K
        (ex, ey), (wx, wy) = ik(sx, sh_y + 2, hx_, hy_, l1, l2, -sd)
        d.line(R(sx, sh_y + 2, ex, ey, wx, wy), fill=col, width=int(5.5 * K * S), joint="curve")
        d.ellipse(R(wx - 3 * K, wy - 3 * K, wx + 3 * K, wy + 3 * K), fill=(235, 200, 170))
    xl, xr = min(sh_x, hip_x) - 9 * K, max(sh_x, hip_x) + 9 * K
    d.rounded_rectangle(R(xl, sh_y - 1, xr, hip_y + 3), radius=int(6 * K * S), fill=col)
    d.line(R(hip_x - 9 * K, hip_y - 3, hip_x + 9 * K, hip_y - 3), fill=(30, 30, 34), width=int(2 * K * S))
    d.ellipse(R(sh_x - 7 * K, sh_y - 16 * K, sh_x + 7 * K, sh_y - 2 * K), fill=(60, 44, 36))
    d.chord(R(sh_x - 7.5 * K, sh_y - 17 * K, sh_x + 7.5 * K, sh_y - 3 * K), 180, 360, fill=WHITE)
    return hip_y


def tag(d, x, y, side, tok, col, pop=0.0, label_up=None):
    """pack tag in the gap beside the wall (leader line to the climber)."""
    w, h = 158, 62
    x0 = x - w if side < 0 else x
    yy = y - h / 2
    d.rectangle(R(x0, yy, x0 + w, yy + h), fill=(10, 12, 18))
    d.rectangle(R(x0, yy, x0 + w, yy + 4), fill=col)
    T(d, x0 + 10, yy + 12, "PACK", F_B, 16, GREY)
    T(d, x0 + w - 10, yy + 12, "tokens", F_SB, 16, GREY, anchor="ra")
    T(d, x0 + w / 2, yy + 44, fmt(tok), F_XB, 32 + 10 * pop, WHITE if pop > 0.05 else col, anchor="mm")
    if label_up:
        T(d, x0 + w / 2, yy - 8, label_up, F_XB, 28, AMBER, anchor="md")


def chequer(d, x0, y0, w, h, sq):
    for i in range(int(w // sq) + 1):
        for j in range(int(h // sq) + 1):
            if (i + j) % 2 == 0:
                d.rectangle(R(x0 + i * sq, y0 + j * sq, min(x0 + w, x0 + (i + 1) * sq), min(y0 + h, y0 + (j + 1) * sq)),
                            fill=WHITE)


# ------------------------------------------------------------------ scene parts
def lane_state(v):
    r = race(v)
    po = progress(r, END_OURS)
    pf = progress(r, END_FULL)
    return r, po, pf


def monitor(canvas, d, li, v, p, done, t_fin, r):
    x0, y0 = MON[li]
    col = STEEL if li == 0 else AMBER
    name = "FULL RES" if li == 0 else "SPECTRAL TRACING"
    lane = "LANE A" if li == 0 else "LANE B"
    # frame
    d.rectangle(R(x0, y0, x0 + MON_W, y0 + 46), fill=col)
    T(d, x0 + 14, y0 + 23, lane, F_B, 22, INK, anchor="lm")
    T(d, x0 + 14 + tw(lane, F_B, 22) + 12, y0 + 23, name, F_XB, 32, INK, anchor="lm")
    d.rectangle(R(x0, y0 + 46, x0 + MON_W, y0 + 46 + IMG + 40), fill=(8, 9, 13))
    ix, iy = x0 + (MON_W - IMG) // 2, y0 + 66
    A = assets()
    k = min(49, int(p))
    if done:
        im = A["fin_mon"]
    else:
        im = (A["full"] if li == 0 else A["ours"])[k]
    canvas.paste(Image.fromarray(im), (ix * S, iy * S))
    # step bar under image
    by = iy + IMG + 8
    d.rectangle(R(ix, by, ix + IMG, by + 6), fill=(40, 42, 50))
    d.rectangle(R(ix, by, ix + IMG * min(50, p) / 50, by + 6), fill=col)
    # stats panel
    sy = y0 + 46 + IMG + 40 + 10
    d.rectangle(R(x0, sy, x0 + MON_W, sy + 150), fill=(12, 14, 20))
    d.rectangle(R(x0, sy, x0 + 6, sy + 150), fill=col)
    tt = t_fin if done else r
    T(d, x0 + 26, sy + 14, "TIME", F_B, 20, GREY)
    T(d, x0 + 26, sy + 104, f"{tt:5.2f}", F_XB, 70, WHITE if not done else col, anchor="ls")
    T(d, x0 + 26 + tw(f"{tt:5.2f}", F_XB, 70) + 6, sy + 104, "s", F_XB, 36, GREY, anchor="ls")
    T(d, x0 + MON_W - 20, sy + 14, "HOLD", F_B, 20, GREY, anchor="ra")
    T(d, x0 + MON_W - 20, sy + 104, f"{min(50, int(p))}", F_XB, 62, WHITE, anchor="rs")
    T(d, x0 + MON_W - 20, sy + 116, "of 50 steps", F_SB, 20, GREY, anchor="ra")
    n = int(256 if li == 0 else OURS[14][k])
    T(d, x0 + 26, sy + 116, f"latent {n} × {n}", F_SB, 20, GREY)


def lower_third(d, x, y, w, tagtxt, msg, col, a):
    if a <= 0:
        return
    off = (1 - ease_out(a)) * 40
    para(d, x - off, y, 60, 44, col)
    T(d, x - off + 36, y + 22, tagtxt, F_XB, 26, INK, anchor="mm")
    para(d, x + 60 - off, y, w - 60, 44, OFFW)
    T(d, x + 80 - off, y + 22, msg, F_B, 26, INK, anchor="lm")


def clock_bug(d, v, r):
    x0, y0, w = 760, 22, 400
    d.rectangle(R(x0, y0, x0 + w, y0 + 82), fill=(10, 12, 18))
    d.rectangle(R(x0, y0 + 82, x0 + w, y0 + 108), fill=(22, 24, 32))
    d.rectangle(R(x0, y0, x0 + w, y0 + 5), fill=RED)
    T(d, x0 + 16, y0 + 18, "SPEED FINAL", F_XB, 26, WHITE)
    T(d, x0 + 16, y0 + 50, "climber · 2048 × 2048 · 50 steps", F_SB, 18, GREY)
    T(d, x0 + w - 16, y0 + 12, "RACE CLOCK", F_B, 16, GREY, anchor="ra")
    T(d, x0 + w - 16, y0 + 70, f"{r:5.2f}", F_XB, 46, WHITE, anchor="rs")
    rt = rate_at(v)
    if rt > 0:
        s = f"clock runs ×{rt:.0f} real time" if abs(rt - round(rt)) < 0.05 else f"clock runs ×{rt:.1f} real time"
        d.rectangle(R(x0, y0 + 82, x0 + 8, y0 + 108), fill=PURPLE if rt > 2.5 else GREY)
        T(d, x0 + 18, y0 + 95, s, F_B, 19, PURPLE if rt > 2.5 else OFFW, anchor="lm")
    elif v >= V_FULL:
        T(d, x0 + 18, y0 + 95, "race over", F_B, 19, GREY, anchor="lm")


def top_bugs(d, v):
    T(d, 40, 40, "DIFFUSION OPEN", F_XB, 30, WHITE, anchor="lm")
    T(d, 40 + tw("DIFFUSION OPEN", F_XB, 30) + 12, 40, "· SPEED FINAL", F_B, 26, GREY, anchor="lm")
    blink = (int(v * 2) % 2 == 0)
    d.ellipse(R(1760, 30, 1780, 50), fill=RED if blink else (120, 30, 30))
    T(d, 1790, 40, "LIVE", F_XB, 28, WHITE, anchor="lm")


def finish_pad(d, li, lit, t):
    cx = LANE_CX[li]
    y = WALL_Y0 + 14
    col = (GREEN if lit else (60, 60, 66))
    d.rounded_rectangle(R(cx - 26, y - 14, cx + 26, y + 10), radius=5 * S, fill=col, outline=(20, 20, 24), width=S)
    if lit:
        a = 0.5 + 0.5 * math.sin(t * 20)
        d.ellipse(R(cx - 40, y - 28, cx + 40, y + 24), outline=(int(120 + 120 * a), 255, int(150 + 80 * a)), width=2 * S)


def confetti(d, v, v0):
    if v < v0 or v > v0 + 2.4:
        return
    rng = np.random.default_rng(11)
    dt = v - v0
    cols = [AMBER, PURPLE, WHITE, (90, 200, 255), GREEN]
    for i in range(140):
        vx, vy = rng.uniform(-240, 240), rng.uniform(-90, 10)
        x = LANE_CX[1] + rng.uniform(-40, 40) + vx * dt
        y = WALL_Y0 + 110 + vy * dt + 300 * dt * dt * rng.uniform(0.6, 1.2)
        a = rng.uniform(0, 6.28) + dt * 9
        s = rng.uniform(3, 6)
        c = cols[i % len(cols)]
        d.polygon(R(x + s * math.cos(a), y + s * math.sin(a), x - s * math.sin(a), y + s * math.cos(a) * 0.4,
                    x - s * math.cos(a), y - s * math.sin(a)), fill=c)


def title_card(canvas, d, t, a):
    """poster: big final image in a slanted frame + the two lanes."""
    A = assets()
    off = 0 if a >= 1 else -(1 - a) * 0
    # dark backdrop
    ov = Image.new("RGB", (W * S, H * S), (8, 10, 16))
    canvas.paste(ov, (0, 0))
    bg = A["bg"]
    canvas.paste(Image.fromarray((bg * 0.16).astype(np.uint8)), (0, 0))
    d = ImageDraw.Draw(canvas)
    # image
    big = A["fin_big"]
    ix, iy = 1190, 230
    d.polygon(R(ix - 30, iy - 22, ix + 640, iy - 22, ix + 620, iy + 642, ix - 50, iy + 642), fill=AMBER)
    canvas.paste(Image.fromarray(big[:, 20 * S:600 * S + 20 * S][:, :600 * S]), ((ix - 10) * S, (iy - 10) * S + 0))
    d = ImageDraw.Draw(canvas)
    T(d, ix + 290, iy + 670, "the climber · 2048 × 2048", F_SB, 22, GREY, anchor="ma")
    # headline
    T(d, 90, 150, "DIFFUSION OPEN", F_B, 38, GREY)
    T(d, 84, 300, "SPEED FINAL", F_XB, 150, WHITE, anchor="ls")
    para(d, 90, 330, 820, 6, RED, slant=4)
    T(d, 92, 352, "50 holds. One hold = one denoising step.", F_B, 36, OFFW)
    # lanes
    for li, (yy, col, nm, sub, tok) in enumerate(
            ((470, STEEL, "FULL RES", "carries every token from hold 1", 16384),
             (630, AMBER, "SPECTRAL TRACING", "picks up tokens as detail emerges", 1024))):
        para(d, 90, yy, 150, 110, col, slant=14)
        T(d, 165 + 7, yy + 55, "A" if li == 0 else "B", F_XB, 80, INK, anchor="mm")
        para(d, 240, yy, 780, 110, (16, 18, 26), slant=14)
        T(d, 270, yy + 14, nm, F_XB, 50, col)
        T(d, 270, yy + 70, sub, F_SB, 26, OFFW)
        T(d, 1000, yy + 14, "PACK", F_B, 20, GREY, anchor="ra")
        T(d, 1000, yy + 80, fmt(tok), F_XB, 50, col, anchor="rs")
        T(d, 1000, yy + 84, "tokens", F_SB, 18, GREY, anchor="ra")
    return d


def end_card(canvas, d, v):
    a = ease(clamp((v - T_END) / 0.45))
    A = assets()
    dark = Image.new("RGB", (W * S, H * S), (8, 10, 16))
    canvas.paste(Image.blend(canvas, dark, 0.9 * a))
    d = ImageDraw.Draw(canvas)
    if a < 0.5:
        return d
    sl = (1 - ease_out(clamp((v - T_END - 0.2) / 0.5))) * 120
    # image left
    big = A["fin_big"]
    ix, iy = 110 - sl, 230
    d.polygon(R(ix - 14, iy - 14, ix + 634, iy - 14, ix + 634, iy + 634, ix - 14, iy + 634), fill=AMBER)
    canvas.paste(Image.fromarray(big), (int(ix * S), iy * S))
    d = ImageDraw.Draw(canvas)
    T(d, 110, 150, "RESULTS · SPEED FINAL", F_XB, 46, WHITE)
    para(d, 110, 200, 620, 5, RED, slant=4)
    x0 = 830 + sl
    rows = ((1, "SPECTRAL TRACING", T_OURS, AMBER), (2, "FULL RES", T_FULL, STEEL))
    for i, (pos, nm, tt, col) in enumerate(rows):
        yy = 250 + i * 150
        para(d, x0, yy, 110, 120, col, slant=14)
        T(d, x0 + 62, yy + 60, str(pos), F_XB, 84, INK, anchor="mm")
        para(d, x0 + 110, yy, 860, 120, (16, 18, 26), slant=14)
        T(d, x0 + 140, yy + 60, nm, F_XB, 56, col, anchor="lm")
        T(d, x0 + 950, yy + 60, f"{tt:.1f} s", F_XB, 72, WHITE, anchor="rm")
    b = clamp((v - T_END - 0.9) / 0.4)
    if b > 0:
        s = 1 + 0.25 * (1 - back_out(b))
        T(d, x0 + 30, 650, f"{SPEEDUP:.1f}× faster", F_XB, int(120 * s), PURPLE, anchor="ls")
        T(d, x0 + 34, 700, f"{T_OURS:.1f} s vs {T_FULL:.1f} s, same model, same 50 steps, measured", F_SB, 28, OFFW)
    c = clamp((v - T_END - 1.8) / 0.5)
    if c > 0:
        col = tuple(int(255 * c * cc / 255) for cc in AMBER)
        T(d, x0 + 30, 800, "Spectral Tracing:", F_XB, 52, col)
        col2 = tuple(int(c * cc) for cc in OFFW)
        T(d, x0 + 30, 866, "carry only the detail that has emerged.", F_B, 46, col2)
    return d


# ------------------------------------------------------------------ frame
def render(v):
    A = assets()
    canvas = Image.fromarray(A["bg"].copy())
    d = ImageDraw.Draw(canvas)
    if v < T_TITLE_OUT + 0.35:
        d = title_card(canvas, d, v, 1.0)
        if v < T_TITLE_OUT:
            return finish(canvas)
        # wipe out
        canvas2 = Image.fromarray(A["bg"].copy())
        render_race(canvas2, ImageDraw.Draw(canvas2), v)
        a = ease((v - T_TITLE_OUT) / 0.35)
        cut = int(a * (W + 200) * S)
        arr = np.asarray(canvas).copy()
        arr2 = np.asarray(canvas2)
        arr[:, :cut] = arr2[:, :cut]
        if 0 < cut < W * S:
            arr[:, max(0, cut - 24 * S):cut] = RED
        return finish(Image.fromarray(arr))
    render_race(canvas, d, v)
    if v >= T_END:
        end_card(canvas, d, v)
    return finish(canvas)


def render_race(canvas, d, v):
    r, po, pf = lane_state(v)
    done_o, done_f = r >= T_OURS, r >= T_FULL
    top_bugs(d, v)
    clock_bug(d, v, r)
    monitor(canvas, d, 0, v, pf, done_f, T_FULL, r)
    monitor(canvas, d, 1, v, po, done_o, T_OURS, r)
    d = ImageDraw.Draw(canvas)
    finish_pad(d, 0, done_f, v)
    finish_pad(d, 1, done_o, v)
    # pack sizes
    ko = min(49, int(po))
    tok_o = int(tokens(OURS[14][ko]))
    pop = 0.0
    last_g = None
    for g in GROW:
        if po >= g:
            last_g = g
    if last_g is not None:
        vg = float(np.interp(END_OURS[last_g - 1], _R, _V))
        pop = max(0.0, 1 - (v - vg) / 0.35)
    cel_o = 1.0 if done_o else 0.0
    cel_f = 1.0 if done_f else 0.0
    yf = climber(d, LANE_CX[0], min(pf, 50), STEEL, STEEL_D, 16384, 0, cel_f, v)
    yo = climber(d, LANE_CX[1], min(po, 50), AMBER, AMBER_D, tok_o, pop, cel_o, v)
    # tags beside the wall
    up = None
    if last_g is not None and v - float(np.interp(END_OURS[last_g - 1], _R, _V)) < 0.6:
        old, new = int(tokens(OURS[14][last_g - 1])), int(tokens(OURS[14][last_g]))
        up = f"+{fmt(new - old)}"
    tag(d, WALL_X0 - 18, yf - 20, -1, 16384, STEEL)
    tag(d, WALL_X1 + 18, yo - 20, 1, tok_o, AMBER, pop, up)
    d.line(R(WALL_X0 - 18, yf - 20, LANE_CX[0] - 30, yf - 20), fill=STEEL, width=S)
    d.line(R(WALL_X1 + 18, yo - 20, LANE_CX[1] + 30, yo - 20), fill=AMBER, width=S)
    # start lights
    if v < T_GO + 0.6:
        cx, cy = 960, 560
        for i, b in enumerate(BEEPS + (T_GO,)):
            on = v >= b
            col = (GREEN if i == 3 else RED) if on else (50, 50, 56)
            if i == 3 and not on:
                col = (40, 60, 46)
            x = cx - 105 + i * 70
            d.ellipse(R(x - 26, cy - 26, x + 26, cy + 26), fill=col, outline=(10, 10, 12), width=3 * S)
        if v >= T_GO:
            T(d, 960, 640, "GO!", F_XB, 90, GREEN, anchor="mm")
    # lower thirds
    a1 = clamp((v - 4.0) / 0.3) * (1 - clamp((v - 8.2) / 0.3))
    lower_third(d, 90, 878, 480, "A", "16,384 tokens on every hold", STEEL, a1)
    a1b = clamp((v - 3.9) / 0.3) * (1 - clamp((v - V_DETAIL) / 0.25))
    lower_third(d, 1350, 878, 480, "B", "few tokens while it's coarse", AMBER, a1b)
    a2 = clamp((v - V_DETAIL - 0.25) / 0.3) * (1 - clamp((v - 10.4) / 0.3))
    lower_third(d, 1350, 878, 480, "B", "detail emerges: more tokens", AMBER, a2)
    a3 = clamp((v - 10.4) / 0.3) * (1 - clamp((v - T_END) / 0.3))
    lower_third(d, 1350, 878, 480, "B", f"TOPS OUT · {T_OURS:.2f} s", GREEN, a3)
    a4 = clamp((v - 11.8) / 0.3) * (1 - clamp((v - T_END) / 0.3))
    if v < V_FULL:
        lower_third(d, 90, 878, 480, "A", f"still climbing · hold {int(pf)} of 50", STEEL, a4)
    else:
        lower_third(d, 90, 878, 480, "A", f"TOPS OUT · {T_FULL:.2f} s", STEEL, a4)
    # ours top-out flash
    if done_o and v - V_OURS < 1.3:
        a = 1 - (v - V_OURS) / 1.3
        T(d, LANE_CX[1], WALL_Y0 + 230, "TOP!", F_XB, int(80 + 30 * (1 - a)), AMBER, anchor="mm")
    confetti(d, v, V_OURS)
    return d


def finish(canvas):
    a = np.asarray(canvas)
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ audio
def lp(x, fc, order=2):
    b, a = butter(order, fc / (SR / 2), "low")
    return lfilter(b, a, x)


def bp(x, f0, f1):
    b, a = butter(2, [f0 / (SR / 2), f1 / (SR / 2)], "band")
    return lfilter(b, a, x)


def build_audio(path):
    rng = np.random.default_rng(5)
    tr = Track(DUR)
    n = int(DUR * SR)
    t = np.arange(n) / SR
    # crowd bed: band-passed noise, swells at start, at ours' top-out, at full's top-out
    crowd = bp(rng.normal(0, 1, n), 300, 2400) + 0.5 * bp(rng.normal(0, 1, n), 120, 600)
    env = 0.10 + 0.0 * t
    env += 0.35 * np.exp(-((t - T_GO - 0.3) / 0.8) ** 2)
    env += 0.75 * np.exp(-np.clip(t - V_OURS, 0, None) / 1.6) * (t > V_OURS)
    env += 0.35 * np.exp(-np.clip(t - V_FULL, 0, None) / 1.2) * (t > V_FULL)
    env *= np.where(t < T_TITLE_OUT, 0.5, 1.0)
    env *= np.where(t > T_END + 3, 1 - np.clip((t - T_END - 3) / 2, 0, 1) * 0.7, 1)
    tr.add(0.12 * crowd * env, 0)
    # cheers (random claps) after ours tops out
    for i in range(160):
        tc = V_OURS + rng.exponential(0.6)
        c = rng.normal(0, 1, int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / (0.004 * SR))
        tr.add(0.08 * bp(c, 800, 5000), tc, pan=rng.uniform(-0.8, 0.8))
    # start beeps
    for b in BEEPS:
        tr.add(_tone(1000, 0.16, 0.25), b)
    tr.add(_tone(1500, 0.45, 0.3), T_GO)
    # hold slaps: full res left, ours right
    for ends, pan, f0 in ((END_FULL, -0.7, 900), (END_OURS, 0.7, 1400)):
        last = -1
        for k, e in enumerate(ends):
            vv = float(np.interp(e, _R, _V))
            if vv >= DUR or vv - last < 0.045:
                continue
            last = vv
            c = rng.normal(0, 1, int(0.025 * SR)) * np.exp(-np.arange(int(0.025 * SR)) / (0.003 * SR))
            tr.add(0.20 * bp(c, f0 * 0.6, f0 * 2.2), vv, pan=pan)
    # pickups for ours: rising clinks
    for j, g in enumerate(GROW):
        vg = float(np.interp(END_OURS[g - 1], _R, _V))
        tr.add(_tone(660 * 2 ** (j / 12), 0.18, 0.12, kind="tri"), vg, pan=0.6)
    # top-out buzzers
    for vv, base, pan in ((V_OURS, 330, 0.5), (V_FULL, 220, -0.5)):
        y = sum(np.sign(np.sin(2 * np.pi * base * m * np.arange(int(0.7 * SR)) / SR)) for m in (1, 1.26, 1.5))
        y = lp(y, 2500) * np.minimum(1, (0.7 - np.arange(int(0.7 * SR)) / SR) / 0.05)
        tr.add(0.12 * y, vv, pan=pan)
    # end sting
    for k, nm in enumerate((523.25, 659.25, 783.99, 1046.5)):
        tr.add(_tone(nm, 0.9 - 0.1 * k, 0.12, kind="tri", decay=0.5), T_END + 0.9 + 0.09 * k)
    # low drum heartbeat during the race
    tb = T_GO
    while tb < V_FULL:
        k = np.arange(int(0.25 * SR)) / SR
        tr.add(0.35 * np.sin(2 * np.pi * (55 + 40 * np.exp(-k * 30)) * k) * np.exp(-k * 12), tb)
        tb += 0.5
    tr.write(path, DUR)


def _tone(f, dur, vol, kind="sine", decay=None):
    k = np.arange(int(dur * SR)) / SR
    if kind == "sine":
        y = np.sin(2 * np.pi * f * k)
    else:
        y = 2 * np.abs(2 * ((f * k) % 1) - 1) - 1
    env = np.minimum(1, k / 0.004) * (np.exp(-k / decay) if decay else np.minimum(1, (dur - k) / 0.02))
    return vol * y * env


if __name__ == "__main__":
    assets()
    cli(render, DUR, NAME, build_audio, workers=14)
