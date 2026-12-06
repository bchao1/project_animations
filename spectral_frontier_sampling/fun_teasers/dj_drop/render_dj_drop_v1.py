"""Spectral Tracing, 20-s neon DJ booth clip, v1 (numpy + PIL + cv2 frames -> ffmpeg, synthesized track). No manim.

The idea: the spectral frontier is a low-pass filter opening. The track starts as hiss; its layers enter in frequency
order as the climber's frontier passes their band (kick + sub, bass, chords, lead, hats), and the whole mix is low-passed
at the latent grid's edge n/2. The LOW-PASS knob turns in the 11 real notches of our schedule (OURS[14]). The LED wall
lights only the latent's LEDs (to scale, n of 256), showing the real noisy state x_t of each step. Drop = full size.

  0.0-0.8   poster: booth, title, hiss on a 64-latent patch of the wall
  0.8-13.45 steps 0..49 (0.13 s/step to 19, 0.17 s to 34, 0.5 s from 35); 11 knob notches at the real growth steps
  11.45     step 46 reaches 256: riser + snare roll; 13.75 silence
  14.0      THE DROP: final image on the full wall, strobes, full track
  15.2      5.3x faster (13.2 s vs 70.5 s full res, measured)
  17.4      Spectral Tracing end card

Numbers: OURS[14], frontier(14), lsnr(14), tokens = (n/2)^2, PROMPTS[14] t_ours / t_full (common.py).
Usage: python render_dj_drop_v1.py l|h | still t ...
"""
import math
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import istft, stft

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (LD, OURS, PROMPTS, SR, Track, back_out, clamp, cli, ease, ease_out, final, fmt, font,  # noqa: E402
                    frontier, lsnr, note, tokens, xt)

NAME = "ST_dj_drop_v1"
W, H, DUR = 1920, 1080, 20.0
IDX = 14
SIDES = OURS[IDX]
FRONT = frontier(IDX)
LS = lsnr(IDX)
T_OURS, T_FULL = PROMPTS[IDX]["t_ours"], PROMPTS[IDX]["t_full"]
SPEEDUP = T_FULL / T_OURS                                    # 5.33

# ------------------------------------------------------------------ timeline
T0 = 0.8
DTS = np.array([0.13] * 20 + [0.17] * 15 + [0.5] * 15)
TS = T0 + np.concatenate([[0], np.cumsum(DTS)])              # TS[k] = start of step k, TS[50] = end
T_STEPS_END = TS[50]                                         # 13.45
T_RISER = TS[46]                                             # 11.45 (grid reaches 256)
T_GAP = 13.75
T_DROP = 14.0
T_NUM = 15.2
T_END = 17.4
GROW_DT = 0.24
GROWTHS = [k for k in range(1, 50) if SIDES[k] != SIDES[k - 1]]

# ------------------------------------------------------------------ palette
MAG = np.array([255, 46, 170])
CYAN = np.array([40, 225, 255])
AMBER = (255, 202, 40)
PURPLE = (224, 64, 251)
WHITE = (255, 255, 255)
DIM = (120, 120, 150)

# ------------------------------------------------------------------ geometry
WALL = 740
WX, WY = 95, 235                    # LED wall top-left
PITCH = WALL / 128                  # one token = one LED (5.78 px) at every grid size
PX0, PY0, PX1, PY1 = 905, 215, 1860, 1015      # mixer panel
AX0, AX1, AY0, AY1 = 960, 1805, 275, 560        # analyzer bars
KX, KY, KR = 1135, 805, 118                      # knob
CMIN, CMAX = 32, 128                             # cutoff ring range


def step_at(t):
    """continuous step 0..50 at time t."""
    if t <= T0:
        return 0.0
    if t >= T_STEPS_END:
        return 50.0
    k = int(np.searchsorted(TS, t, side="right") - 1)
    return k + (t - TS[k]) / DTS[k]


def side_at(t):
    """latent side, tweened over GROW_DT after each growth."""
    s = step_at(t)
    k = min(49, int(s))
    n = SIDES[k]
    if k in GROWTHS and t - TS[k] < GROW_DT:
        a = back_out((t - TS[k]) / GROW_DT, 1.2)
        return SIDES[k - 1] + (n - SIDES[k - 1]) * a, k
    return float(n), k


def knob_angle(c):
    return math.radians(-135 + 270 * (c - CMIN) / (CMAX - CMIN))


# ------------------------------------------------------------------ static layers
@lru_cache(None)
def background():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.zeros((H, W, 3), np.float32)
    bg[...] = (8, 5, 18)
    g = np.exp(-((x - 480) ** 2 + (y - 640) ** 2) / (2 * 520 ** 2))[..., None]
    bg += g * np.array([40, 10, 60], np.float32)
    g2 = np.exp(-((x - 1400) ** 2 + (y - 300) ** 2) / (2 * 600 ** 2))[..., None]
    bg += g2 * np.array([5, 25, 45], np.float32)
    # floor: perspective grid
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    hz = 1030
    for i in range(-20, 21):
        d.line([(W / 2 + i * 40, hz), (W / 2 + i * 260, H)], fill=(60, 20, 80), width=1)
    for j in range(5):
        yy = hz + (H - hz) * (j / 4) ** 1.6
        d.line([(0, yy), (W, yy)], fill=(60, 20, 80), width=1)
    # LED wall frame + unlit LEDs
    d.rounded_rectangle([WX - 18, WY - 18, WX + WALL + 18, WY + WALL + 18], 14, fill=(14, 12, 22), outline=(70, 60, 100),
                        width=3)
    a = np.asarray(im).copy()
    led = np.full((WALL, WALL, 3), (17, 16, 26), np.uint8)
    e = np.arange(WALL)
    m = (e % PITCH) < 1.0
    led[m, :] = (8, 8, 12)
    led[:, m] = (8, 8, 12)
    a[WY:WY + WALL, WX:WX + WALL] = led
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    # mixer panel
    d.rounded_rectangle([PX0, PY0, PX1, PY1], 26, fill=(18, 16, 30), outline=(80, 70, 120), width=3)
    d.rounded_rectangle([AX0 - 22, AY0 - 40, AX1 + 22, AY1 + 52], 14, fill=(6, 6, 12), outline=(50, 45, 80), width=2)
    for v in (-4, -2, 0, 2):                       # faint level lines
        yy = bar_y(v)
        d.line([(AX0 - 10, yy), (AX1 + 10, yy)], fill=(28, 26, 44), width=1)
    d.text((AX0 - 8, AY1 + 14), "LOW", font=font("BarlowCondensed-SemiBold.ttf", 26), fill=DIM)
    d.text((AX1 + 8, AY1 + 14), "HIGH", font=font("BarlowCondensed-SemiBold.ttf", 26), fill=DIM, anchor="ra")
    d.text(((AX0 + AX1) / 2, AY1 + 14), "FREQUENCY", font=font("BarlowCondensed-SemiBold.ttf", 26), fill=DIM,
           anchor="ma")
    # knob base + ticks at the real cutoffs
    d.ellipse([KX - KR - 26, KY - KR - 26, KX + KR + 26, KY + KR + 26], fill=(10, 10, 18), outline=(60, 55, 90), width=2)
    for n in sorted(set(SIDES.tolist())):
        an = knob_angle(n / 2)
        r0, r1 = KR + 30, KR + 44
        d.line([(KX + r0 * math.sin(an), KY - r0 * math.cos(an)), (KX + r1 * math.sin(an), KY - r1 * math.cos(an))],
               fill=(150, 140, 190), width=3)
    f = font("BarlowCondensed-Bold.ttf", 30)
    for c in (CMIN, CMAX):
        an = knob_angle(c)
        r = KR + 64
        d.text((KX + r * math.sin(an), KY - r * math.cos(an)), str(c), font=f, fill=DIM, anchor="mm")
    d.text((KX, KY - KR - 78), "LOW-PASS", font=font("TitilliumWeb-Black.ttf", 40), fill=(235, 225, 255), anchor="mm")
    # right column labels
    d.text((1405, 645), "TOKENS", font=font("BarlowCondensed-Bold.ttf", 34), fill=DIM)
    d.text((1405, 862), "STEP", font=font("BarlowCondensed-Bold.ttf", 34), fill=DIM)
    return np.asarray(im).astype(np.float32)


@lru_cache(None)
def knob_body():
    s = 2 * KR + 2
    y, x = np.mgrid[0:s, 0:s].astype(np.float32) - KR
    r = np.sqrt(x ** 2 + y ** 2)
    ang = np.arctan2(y, x)
    shade = 70 + 40 * np.cos(ang + 2.2) + 8 * np.sin(ang * 40)        # brushed metal
    body = np.stack([shade * 0.9, shade * 0.88, shade * 1.05], -1)
    a = (r <= KR).astype(np.float32)
    body *= (1 - 0.35 * (r / KR) ** 4)[..., None]
    return body, a


def bar_y(v):
    return AY1 - (AY1 - AY0) * clamp((v + 6.0) / 9.0, 0.02, 1.0)


@lru_cache(None)
def xt_at(step, size):
    return cv2.resize(xt(step), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(None)
def led_mask(size):
    e = np.arange(size)
    m = np.ones(size, np.float32)
    m[(e % PITCH) < 1.0] = 0.72
    return (m[:, None] * m[None, :])[..., None]


@lru_cache(None)
def final_big():
    return final(IDX, WALL).astype(np.float32)


def neon_text(layer, glow, xy, s, fnt, col, anchor="la"):
    ImageDraw.Draw(layer).text(xy, s, font=fnt, fill=tuple(int(c) for c in col), anchor=anchor)
    ImageDraw.Draw(glow).text(xy, s, font=fnt, fill=tuple(int(c) for c in col), anchor=anchor)


def ring_col(w):
    a = (w - 1) / 127
    return MAG * (1 - a) + CYAN * a


# ------------------------------------------------------------------ frame
def frame(t):
    fi = int(round(t * 60))
    rng = np.random.default_rng(fi)
    img = background().copy()
    drop = t >= T_DROP
    s = step_at(t)
    k = min(49, int(s))
    n, kk = side_at(t)
    beat = 60 / 128
    bph = ((t - T_DROP) / beat) % 1 if drop else 1.0
    pump = math.exp(-bph * 5) if drop else 0.0

    # light beams (behind everything, additive)
    beams = np.zeros((H // 4, W // 4, 3), np.float32)
    bi = Image.fromarray(beams.astype(np.uint8))
    bd = ImageDraw.Draw(bi)
    nb = 6
    inten = 0.25 + 0.45 * clamp((s - 30) / 20) if not drop else 0.7 + 0.3 * pump
    for b in range(nb):
        ang = math.sin(t * (0.6 + 0.13 * b) + b * 1.7) * 0.6 + (b - nb / 2) * 0.18
        x0 = (200 + b * 300) / 4
        L = 400
        x1, y1 = x0 + L * math.sin(ang), L * math.cos(ang)
        w = 18
        col = tuple(int(c * inten) for c in (ring_col(1 + 127 * b / (nb - 1)) * 0.5))
        bd.polygon([(x0, 0), (x1 - w, y1), (x1 + w, y1)], fill=col)
    beams = cv2.GaussianBlur(np.asarray(bi).astype(np.float32), (0, 0), 6)
    img += cv2.resize(beams, (W, H)) * 0.9

    glow = Image.new("RGB", (W, H))
    sharp = Image.new("RGB", (W, H))
    gd = ImageDraw.Draw(glow)
    sd = ImageDraw.Draw(sharp)

    # ---- LED wall
    if not drop:
        S = int(round(WALL * n / 256))
        S = max(8, S)
        base = xt_at(k, int(round(WALL * SIDES[k] / 256)))
        pic = cv2.resize(base, (S, S), interpolation=cv2.INTER_LINEAR) if base.shape[0] != S else base
        pic = pic * led_mask(S) * 1.05
        ox = WX + (WALL - S) // 2
        oy = WY + (WALL - S) // 2
        img[oy:oy + S, ox:ox + S] = pic
        fl = 0.0
        if kk in GROWTHS:
            fl = clamp(1 - (t - TS[kk]) / 0.45)
        bc = tuple(int(c) for c in (np.array(AMBER) * (0.55 + 0.45 * fl)))
        gd.rectangle([ox - 3, oy - 3, ox + S + 3, oy + S + 3], outline=bc, width=4 + int(6 * fl))
        sd.rectangle([ox - 2, oy - 2, ox + S + 2, oy + S + 2], outline=AMBER, width=2)
        nl = SIDES[kk] if (kk not in GROWTHS or t - TS[kk] > 0.05) else SIDES[kk - 1]
        lab = f"{nl} x {nl} latent"
        sd.text((WX + WALL / 2, WY + WALL + 30), lab, font=font("BarlowCondensed-Bold.ttf", 34), fill=AMBER,
                anchor="ma")
    else:
        a = ease_out((t - T_DROP) / 0.25)
        S = int(round(WALL * (0.94 + 0.06 * a)))
        fb = final_big()
        pic = cv2.resize(fb, (S, S)) if S != WALL else fb
        ox, oy = WX + (WALL - S) // 2, WY + (WALL - S) // 2
        img[oy:oy + S, ox:ox + S] = pic * (1 + 0.12 * pump)
        gd.rectangle([WX - 4, WY - 4, WX + WALL + 4, WY + WALL + 4], outline=tuple(int(c) for c in
                     (np.array(AMBER) * (0.6 + 0.4 * pump))), width=10)
        sd.text((WX + WALL / 2, WY + WALL + 30), "256 x 256 latent  ·  full size", font=font("BarlowCondensed-Bold.ttf", 34),
                fill=AMBER, anchor="ma")

    # ---- title
    tf = font("TitilliumWeb-Black.ttf", 76)
    neon_text(sharp, glow, (WX - 10, 58), "SPECTRAL TRACING", tf, (255, 120, 220))
    sd.text((WX - 6, 158), "LIVE  ·  the grid grows right behind the detail", font=font("BarlowCondensed-SemiBold.ttf", 34),
            fill=(200, 190, 230))
    # live dot
    on = (fi // 30) % 2 == 0
    gd.ellipse([PX1 - 150, 92, PX1 - 126, 116], fill=(255, 40, 60) if on else (60, 10, 20))
    sd.ellipse([PX1 - 148, 94, PX1 - 128, 114], fill=(255, 70, 90) if on else (60, 10, 20))
    sd.text((PX1 - 116, 104), "ON AIR", font=font("BarlowCondensed-Bold.ttf", 34), fill=(235, 225, 255), anchor="lm")

    # ---- analyzer
    cut = (n / 2) if not drop else 128
    fr = FRONT[k] if not drop else 128
    bw = (AX1 - AX0) / 128
    kf = min(49.0, s)
    k0 = int(kf)
    k1 = min(49, k0 + 1)
    u = kf - k0
    lv = LS[k0] * (1 - u) + LS[k1] * u
    for w in range(1, 129):
        v = lv[w]
        x0 = AX0 + (w - 1) * bw + 1
        x1 = x0 + bw - 2.2
        em = v >= LD
        if drop:
            v = v + 1.4 * pump + 0.3 * math.sin(w * 0.4 + t * 9)
            em = True
        if em:
            yy = bar_y(v)
            col = ring_col(w)
            if w > cut:
                col = col * 0.25
            c = tuple(int(x) for x in col)
            sd.rectangle([x0, yy, x1, AY1], fill=c)
            if w <= cut:
                gd.rectangle([x0, yy, x1, AY1], fill=c)
        else:
            hiss = max(v, -3.3) + rng.uniform(-0.55, 0.45)
            yy = bar_y(min(hiss, LD - 0.05))
            c = (52, 52, 70) if w <= cut else (22, 22, 30)
            sd.rectangle([x0, yy, x1, AY1], fill=c)
    # filtered region shade + cutoff line + frontier
    xc = AX0 + cut * bw
    if not drop:
        ov = np.asarray(sharp).astype(np.float32)
        sharp_arr = ov
        xi = int(xc)
        if xi < AX1 + 10:
            reg = img[AY0 - 30:AY1 + 2, xi:AX1 + 12]
            img[AY0 - 30:AY1 + 2, xi:AX1 + 12] = reg * 0.55
        sharp = Image.fromarray(np.clip(sharp_arr, 0, 255).astype(np.uint8))
        sd = ImageDraw.Draw(sharp)
        # filter curve (rolloff) from the cutoff
        pts = []
        for j in range(0, 60):
            xx = xc + j * 4
            if xx > AX1 + 10:
                break
            pts.append((xx, AY0 - 20 + (AY1 - AY0 + 20) * (1 - 1 / (1 + (j / 14) ** 2))))
        pts = [(AX0 - 10, AY0 - 20), (xc, AY0 - 20)] + pts
        gd.line(pts, fill=AMBER, width=5)
        sd.line(pts, fill=AMBER, width=3)
        if abs(xc - (AX0 + fr * bw)) > 75 or fr == 0:
            sd.text((xc - 8, AY0 - 25), "CUTOFF", font=font("BarlowCondensed-Bold.ttf", 26), fill=AMBER,
                    anchor="rs")
        if fr > 0:
            xf = AX0 + fr * bw
            for yy in range(int(AY0 - 10), int(AY1), 14):
                sd.line([(xf, yy), (xf, yy + 7)], fill=WHITE, width=3)
            sd.text((min(max(AX0 + 50, xf), AX1 - 20), AY0 - 52), "FRONTIER",
                    font=font("BarlowCondensed-Bold.ttf", 26), fill=WHITE, anchor="mm")

    # ---- knob
    body, alpha = knob_body()
    kx0, ky0 = KX - KR - 1, KY - KR - 1
    reg = img[ky0:ky0 + body.shape[0], kx0:kx0 + body.shape[1]]
    img[ky0:ky0 + body.shape[0], kx0:kx0 + body.shape[1]] = reg * (1 - alpha[..., None]) + body * alpha[..., None]
    an = knob_angle(clamp(cut, CMIN, CMAX))
    a0 = -135
    a1 = math.degrees(an)
    box = [KX - KR - 14, KY - KR - 14, KX + KR + 14, KY + KR + 14]
    gd.arc(box, a0 - 90, a1 - 90, fill=AMBER, width=12)
    sd.arc(box, a0 - 90, a1 - 90, fill=AMBER, width=6)
    px, py = KX + (KR - 18) * math.sin(an), KY - (KR - 18) * math.cos(an)
    sd.line([(KX + 20 * math.sin(an), KY - 20 * math.cos(an)), (px, py)], fill=AMBER, width=9)
    gd.line([(KX, KY), (px, py)], fill=AMBER, width=12)
    sd.text((KX, KY + KR + 64), f"cut at ring {int(round(cut))} of 128", font=font("BarlowCondensed-Bold.ttf", 34),
            fill=(235, 225, 255), anchor="mm")

    # ---- counters
    nn = 256 if drop else int(round(n))
    if kk in GROWTHS and not drop:
        nn = SIDES[kk] if t - TS[kk] > 0.05 else SIDES[kk - 1]
    tok = tokens(nn)
    cf = font("TitilliumWeb-Black.ttf", 104)
    neon_text(sharp, glow, (1400, 680), fmt(tok), cf, AMBER)
    sd.text((1404, 800), "of 16,384", font=font("BarlowCondensed-Bold.ttf", 40), fill=(235, 225, 255))
    stp = 50 if (t >= T_STEPS_END) else k + 1
    neon_text(sharp, glow, (1400, 895), f"{stp} / 50", font("TitilliumWeb-Black.ttf", 72), (120, 230, 255))

    # ---- compose glow + sharp
    ga = np.asarray(glow).astype(np.float32)
    small = cv2.resize(ga, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bl = cv2.GaussianBlur(small, (0, 0), 5)
    img += cv2.resize(bl, (W, H)) * 1.6
    sa = np.asarray(sharp).astype(np.float32)
    m = (sa.max(-1, keepdims=True) > 0).astype(np.float32)
    img = img * (1 - m) + sa * m

    # ---- drop overlays
    if t >= T_GAP and t < T_DROP:
        img *= 0.35 + 0.65 * (1 - (t - T_GAP) / (T_DROP - T_GAP))
    if drop:
        fl = clamp(1 - (t - T_DROP) / 0.3) ** 2
        img = img * (1 - fl) + 255 * fl
        img += pump * 18
        ov = Image.new("RGB", (W, H))
        og = Image.new("RGB", (W, H))
        if t < T_NUM:
            a = ease_out((t - T_DROP) / 0.2)
            sz = int(150 + 40 * (1 - a))
            ImageDraw.Draw(og).text((W / 2, H / 2), "THE DROP", font=font("TitilliumWeb-Black.ttf", sz),
                                    fill=tuple(int(c) for c in MAG * 0.8), anchor="mm")
            ImageDraw.Draw(ov).text((W / 2, H / 2), "THE DROP", font=font("TitilliumWeb-Black.ttf", sz),
                                    fill=(255, 255, 255), anchor="mm", stroke_width=6, stroke_fill=(150, 20, 110))
        else:
            # right panel cover
            a = ease((t - T_NUM) / 0.35)
            img[PY0:PY1, PX0:PX1] = img[PY0:PY1, PX0:PX1] * (1 - a) + np.array([12, 9, 24], np.float32) * a
            ImageDraw.Draw(ov).rounded_rectangle([PX0, PY0, PX1, PY1], 26, outline=tuple(int(c * a) for c in (120, 90, 170)),
                                                 width=3)
            cx = (PX0 + PX1) / 2
            p = back_out((t - T_NUM) / 0.4, 1.4)
            sz = max(10, int(230 * p))
            neon_text(ov, og, (cx, 420), f"{SPEEDUP:.1f}×", font("TitilliumWeb-Black.ttf", sz), PURPLE, "mm")
            if t > T_NUM + 0.3:
                ImageDraw.Draw(ov).text((cx, 575), "FASTER", font=font("TitilliumWeb-Black.ttf", 84), fill=WHITE,
                                        anchor="mm")
            if t > T_NUM + 0.7:
                ImageDraw.Draw(ov).text((cx, 670), f"{T_OURS:.1f} s  vs  {T_FULL:.1f} s at full size",
                                        font=font("BarlowCondensed-Bold.ttf", 46), fill=(220, 210, 240), anchor="mm")
            if t > T_END:
                b = ease((t - T_END) / 0.5)
                ImageDraw.Draw(ov).text((cx, 820), "Spectral Tracing", font=font("TitilliumWeb-Black.ttf", 92),
                                        fill=tuple(int(c * b) for c in (255, 120, 220)), anchor="mm")
                ImageDraw.Draw(og).text((cx, 820), "Spectral Tracing", font=font("TitilliumWeb-Black.ttf", 92),
                                        fill=tuple(int(c * b) for c in (255, 120, 220)), anchor="mm")
                ImageDraw.Draw(ov).text((cx, 910), "pay only for detail that has emerged",
                                        font=font("BarlowCondensed-SemiBold.ttf", 40),
                                        fill=tuple(int(c * b) for c in (220, 210, 240)), anchor="mm")
        ga = np.asarray(og).astype(np.float32)
        small = cv2.resize(ga, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        img += cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (W, H)) * 1.8
        sa = np.asarray(ov).astype(np.float32)
        m = (sa.max(-1, keepdims=True) > 0).astype(np.float32)
        img = img * (1 - m) + sa * m
    if t > DUR - 0.5:
        img *= clamp((DUR - t) / 0.5)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ audio
BPM = 128
BEAT = 60 / BPM
BAR = 4 * BEAT
ROOTS = ["A", "F", "C", "G"]
CHORDS = {"A": ["A3", "C4", "E4"], "F": ["F3", "A3", "C4"], "C": ["C4", "E4", "G4"], "G": ["G3", "B3", "D4"]}
ARP = {"A": ["A5", "C6", "E6", "C6"], "F": ["F5", "A5", "C6", "A5"], "C": ["C6", "E6", "G6", "E6"],
       "G": ["G5", "B5", "D6", "B5"]}
# frequency band (rings) of each layer: the layer fades in as the frontier crosses lo..hi
BANDS = {"sub": (0.5, 2.5), "bass": (2.5, 5.5), "chords": (7, 13), "lead": (18, 34), "hats": (54, 96)}


def aud_hz(ring):
    """ring 1..128 -> audio frequency 40 Hz .. 16 kHz on a log scale."""
    return 40 * 400 ** (math.log(max(ring, 1)) / math.log(128))


def beats_in(t0, t1):
    j0 = math.ceil((t0 - T_DROP) / BEAT)
    j1 = math.floor((t1 - T_DROP) / BEAT)
    return [T_DROP + j * BEAT for j in range(j0, j1 + 1)]


def chord_at(t):
    j = math.floor((t - T_DROP) / BAR)
    return ROOTS[j % 4]


def env_line(times, vals, tt):
    return np.interp(tt, times, vals)


def build_audio(path):
    n = int(DUR * SR)
    tt = np.arange(n) / SR
    rng = np.random.default_rng(7)
    stems = {}

    def stem():
        return np.zeros(n)

    def put(buf, y, t):
        i = int(t * SR)
        if i >= n or i + len(y) <= 0:
            return
        if i < 0:
            y, i = y[-i:], 0
        j = min(n, i + len(y))
        buf[i:j] += y[:j - i]

    # kick (in the sub band)
    kick = stem()
    kt = np.arange(int(0.35 * SR)) / SR
    kwave = np.sin(2 * np.pi * (45 * kt + 75 * (1 - np.exp(-kt * 30)) / 30)) * np.exp(-kt * 9)
    for b in beats_in(0, DUR):
        if T_RISER <= b < T_DROP:
            continue
        put(kick, 0.9 * kwave, b)
    # sub bass, side-chained
    sub = stem()
    for j in range(-10, 4):
        t0 = T_DROP + j * BAR
        r = note(ROOTS[j % 4] + "1")
        seg = np.arange(int(BAR * SR)) / SR
        put(sub, 0.5 * np.sin(2 * np.pi * r * seg), t0)
    ph = ((tt - T_DROP) / BEAT) % 1
    side = 1 - 0.8 * np.exp(-ph * 6)
    sub *= side
    # bass: off-beat saw 8ths
    bass = stem()
    for b in beats_in(0, DUR):
        r = note(chord_at(b + 0.01) + "2")
        y = np.arange(int(0.2 * SR)) / SR
        w = (2 * ((r * y) % 1) - 1) * np.exp(-y * 14)
        w = np.convolve(w, np.ones(12) / 12, "same")
        put(bass, 0.35 * w, b + BEAT / 2)
    # chords: detuned saw pad per bar
    chords = stem()
    for j in range(-10, 4):
        t0 = T_DROP + j * BAR
        seg = np.arange(int(BAR * SR)) / SR
        y = np.zeros_like(seg)
        for nm in CHORDS[ROOTS[j % 4]]:
            f = note(nm)
            for dt in (-0.006, 0, 0.007):
                y += 2 * ((f * (1 + dt) * seg + rng.random()) % 1) - 1
        y = np.convolve(y, np.ones(6) / 6, "same")
        y *= np.minimum(1, seg / 0.05) * np.minimum(1, (BAR - seg) / 0.05)
        put(chords, 0.06 * y, t0)
    chords *= 0.6 + 0.4 * side
    # lead: square 16th arpeggio
    lead = stem()
    for j in range(-40, 16):
        t0 = T_DROP + j * BEAT / 4
        if t0 < 0:
            continue
        ch = chord_at(t0 + 0.01)
        f = note(ARP[ch][j % 4])
        y = np.arange(int(0.11 * SR)) / SR
        w = np.sign(np.sin(2 * np.pi * f * y)) * np.exp(-y * 22)
        put(lead, 0.07 * w, t0)
    # hats: high-passed noise on off-beats and 16ths
    hats = stem()
    for j in range(-160, 64):
        t0 = T_DROP + j * BEAT / 4
        if t0 < 0:
            continue
        y = np.diff(rng.standard_normal(int(0.04 * SR) + 1)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 90)
        put(hats, (0.09 if j % 4 == 2 else 0.035) * y, t0)

    # layer gains: the frontier crossing each layer's band, per audio sample
    sgrid = np.array([step_at(x) for x in np.arange(0, DUR, 0.005)])
    fr_t = np.interp(np.arange(0, DUR, 0.005), np.arange(0, DUR, 0.005), [FRONT[min(49, int(x))] for x in sgrid])
    fr = np.interp(tt, np.arange(0, DUR, 0.005), fr_t)
    fr[tt >= T_DROP] = 128
    mix = np.zeros(n)
    for name, buf in (("sub", sub + kick), ("bass", bass), ("chords", chords), ("lead", lead), ("hats", hats)):
        lo, hi = BANDS[name]
        g = np.clip((fr - lo) / (hi - lo), 0, 1)
        g = np.convolve(g, np.ones(2400) / 2400, "same")
        stems[name] = buf * g
        mix += stems[name]
    # hiss: the share of the grid that is still noise
    cut_t = np.array([side_at(x)[0] / 2 for x in np.arange(0, DUR, 0.005)])
    cut = np.interp(tt, np.arange(0, DUR, 0.005), cut_t)
    noise_share = np.clip((cut - fr) / cut, 0, 1)
    noise_share[tt >= T_DROP] = 0
    hiss = rng.standard_normal(n) * 0.34 * noise_share
    hiss *= np.minimum(1, tt / 0.05)
    pre = mix + hiss
    # time-varying low-pass at the grid's edge n/2 (STFT mask), opened fully at the drop
    nper, hop = 2048, 512
    f, ts, Zs = stft(pre, SR, nperseg=nper, noverlap=nper - hop, boundary=None, padded=True)
    fc = np.array([aud_hz(np.interp(x, tt, cut)) if x < T_DROP - 0.02 else 22000.0 for x in ts])
    mask = 1 / (1 + (f[:, None] / fc[None, :]) ** 8)
    _, y = istft(Zs * mask, SR, nperseg=nper, noverlap=nper - hop, boundary=False)
    out = np.zeros(n)
    out[:min(n, len(y))] = y[:n]
    # silence gap before the drop
    gap = (tt >= T_GAP) & (tt < T_DROP)
    out[gap] *= np.clip(1 - (tt[gap] - T_GAP) / 0.06, 0, 1)

    # riser: rising noise sweep + saw, snare roll
    tr = Track(DUR)
    m_r = (tt >= T_RISER) & (tt < T_GAP)
    u = (tt[m_r] - T_RISER) / (T_GAP - T_RISER)
    nz = rng.standard_normal(m_r.sum())
    hp = nz - np.convolve(nz, np.ones(8) / 8, "same")
    fsw = 200 * 10 ** (1.2 * u)
    saw = 2 * ((np.cumsum(fsw) / SR) % 1) - 1
    riser = (0.12 * hp * u ** 1.5 + 0.05 * saw * u ** 2)
    out[m_r] += riser
    t = T_RISER
    gapb = BEAT
    while t < T_GAP - 0.02:
        y = rng.standard_normal(int(0.08 * SR)) * np.exp(-np.arange(int(0.08 * SR)) / SR * 40)
        y = y - np.convolve(y, np.ones(4) / 4, "same")
        tr.add(0.25 * (0.4 + 0.6 * (t - T_RISER) / (T_GAP - T_RISER)) * y, t)
        t += gapb
        if t > T_RISER + 0.9:
            gapb = BEAT / 2
        if t > T_RISER + 1.6:
            gapb = BEAT / 4
        if t > T_RISER + 2.0:
            gapb = BEAT / 8
    # knob clicks at the real growths
    for k in GROWTHS:
        y = np.arange(int(0.03 * SR)) / SR
        c = (0.6 * rng.standard_normal(len(y)) + np.sin(2 * np.pi * 2400 * y)) * np.exp(-y * 260)
        tr.add(0.35 * c, TS[k])
    # drop impact + clap on 2 and 4 after the drop
    y = np.arange(int(1.6 * SR)) / SR
    boom = np.sin(2 * np.pi * (38 * y + 60 * (1 - np.exp(-y * 8)) / 8)) * np.exp(-y * 2.2)
    tr.add(0.9 * boom, T_DROP)
    tr.add(0.4 * rng.standard_normal(int(0.4 * SR)) * np.exp(-np.arange(int(0.4 * SR)) / SR * 9), T_DROP)
    for b in beats_in(T_DROP, DUR):
        if round((b - T_DROP) / BEAT) % 2 == 1:
            yy = rng.standard_normal(int(0.12 * SR)) * np.exp(-np.arange(int(0.12 * SR)) / SR * 30)
            tr.add(0.22 * (yy - np.convolve(yy, np.ones(6) / 6, "same")), b)
    total = np.stack([out, out], 1) + tr.buf[:n]
    # gentle stereo width on hats/lead after drop
    total[:, 0] += 0.15 * np.roll(stems["hats"], 240)
    total[:, 1] += 0.3 * np.roll(stems["lead"], 300)
    fade = np.clip((DUR - tt) / 0.6, 0, 1)
    total *= fade[:, None]
    tr.buf[:n] = total
    tr.buf[n:] = 0
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
