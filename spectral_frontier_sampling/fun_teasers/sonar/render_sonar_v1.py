"""Spectral Tracing fun teaser #2, sonar, v1 (2026-12-06). numpy + PIL + cv2 frames -> ffmpeg, synthesized sound.

A submarine sonar scope is the 2D frequency plane of the jellyfish (prompt 54): radius = ring (centre 0 = coarse,
rim 128 = finest detail). Each ring's echo strength is its real SNR at the step (common.lsnr; echo where >= delta),
with the angular texture of the final image's own 2D spectrum. Rings below delta are sea clutter (noise).
The amber range circle is our latent's n/2 (OURS[54]); it widens only at the 8 real growth steps (41..48).
Outside the range the scope is dimmed (not scanned). The red dashed circle is the fixed 2x rule (SPEED3: 32, 64 at
step 27, 128 at step 36), pinging empty sea. Periscope: x0-hat of the step on its real token grid.

  0.0-1.6   poster: scope + periscope showing the target (final image)
  1.6-2.0   dive: periscope goes to step 0
  2.0-15.5  steps 0..49 (0-20 in 2.5 s, 20-40 in 4 s, 40-50 in 7 s)
  15.9-20   surface: final image, 7.4x faster (9.6 s vs 70.5 s), Spectral Tracing

Usage: python render_sonar_v1.py l|h  |  python render_sonar_v1.py still 0 6 12 18
"""
import math
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (OURS, SPEED3, PROMPTS, LD, N_STEPS, SR, Track, lsnr, x0, final, token_mosaic, font, fmt,  # noqa
                    clamp, ease, ease_out, back_out, paste, tone, cli, growth_steps)

IDX = 54
NAME = "ST_sonar_v1"
DUR = 20.0
W, H = 1920, 1080

GREEN = np.array([70, 255, 140], float)
G_TXT = (90, 255, 150)
G_DIM = (40, 130, 75)
AMBER = (255, 202, 40)
RED = (255, 82, 82)
PURPLE = (224, 64, 251)
BG = (4, 12, 9)

# scope geometry
S = 900
SR_PX = 430                 # scope radius in px (ring 128)
SCX, SCY = 80, 120          # top-left of the scope square
PX0, PY0, PS = 1180, 150, 600   # periscope panel

T_DIVE, T_RUN0, T_END = 1.6, 2.0, 15.9
VF = "VT323-Regular.ttf"

L = lsnr(IDX)                # (50, 129)
SP = PROMPTS[IDX]
GROWS = growth_steps(IDX)    # (step, old, new)
OURS = OURS[IDX]


def step_of(t):
    """fractional step for time t (0..49.999)."""
    u = t - T_RUN0
    if u <= 0:
        return 0.0
    if u < 2.5:
        return 20 * u / 2.5
    if u < 6.5:
        return 20 + 20 * (u - 2.5) / 4.0
    return min(49.999, 40 + 10 * (u - 6.5) / 7.0)


def time_of(step):
    if step <= 20:
        return T_RUN0 + step / 20 * 2.5
    if step <= 40:
        return T_RUN0 + 2.5 + (step - 20) / 20 * 4.0
    return T_RUN0 + 6.5 + (step - 40) / 10 * 7.0


# ------------------------------------------------------------------ static maps
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
DX, DY = xx - S / 2, yy - S / 2
RPX = np.sqrt(DX ** 2 + DY ** 2)
RING = RPX / SR_PX * 128                                  # float ring index
INSIDE = RING <= 128.5
WI = np.clip(np.round(RING), 0, 128).astype(int)
WF = np.clip(RING, 0, 127.999)
W0 = WF.astype(int)
WFR = WF - W0
THETA = np.arctan2(DY, DX).astype(np.float32)              # -pi..pi, 0 = east, y down


def _texture():
    """angular texture: the final image's 2D spectrum magnitude, sampled on (ring, angle), normalised per ring."""
    g = final(IDX, 256).astype(np.float32).mean(2)
    F = np.fft.fftshift(np.abs(np.fft.fft2(g - g.mean(), norm="ortho")))
    mx = (128 + RING * np.cos(THETA)).astype(np.float32)
    my = (128 + RING * np.sin(THETA)).astype(np.float32)
    m = cv2.remap(np.log1p(F).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)
    ring_mean = np.bincount(WI.ravel(), m.ravel(), 129) / np.maximum(np.bincount(WI.ravel(), minlength=129), 1)
    tex = m / np.maximum(ring_mean[WI], 1e-6)
    tex = np.clip(tex, 0, 3) ** 2.2
    rng = np.random.default_rng(3)
    blob = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), 2.0)
    blob = (blob - blob.mean()) / blob.std()
    tex = tex * np.clip(1 + 0.45 * blob, 0.2, 2.5)
    return (tex / np.percentile(tex[INSIDE], 60)).astype(np.float32)


TEX = _texture()


def _graticule():
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    c = S / 2
    for w in (32, 64, 96, 128):
        r = w / 128 * SR_PX
        d.ellipse([c - r, c - r, c + r, c + r], outline=70 if w < 128 else 150, width=1 if w < 128 else 3)
    d.line([c - SR_PX, c, c + SR_PX, c], fill=55, width=1)
    d.line([c, c - SR_PX, c, c + SR_PX], fill=55, width=1)
    for a in range(0, 360, 5):
        ra = math.radians(a)
        r1 = SR_PX + (14 if a % 30 == 0 else 7)
        d.line([c + SR_PX * math.cos(ra), c + SR_PX * math.sin(ra), c + r1 * math.cos(ra), c + r1 * math.sin(ra)],
               fill=150, width=2 if a % 30 == 0 else 1)
    return np.asarray(im, np.float32) / 255


GRAT = _graticule()

# frame chrome (static, drawn once)


def _chrome():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # bezel around the scope
    c = (SCX + S / 2, SCY + S / 2)
    for k, col in enumerate([(22, 30, 28), (34, 44, 40), (16, 22, 20)]):
        r = SR_PX + 40 - k * 9
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col)
    r = SR_PX + 13
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(2, 8, 5))
    # bolts
    for a in range(20, 360, 45):
        ra = math.radians(a)
        bx, by = c[0] + (SR_PX + 30) * math.cos(ra), c[1] + (SR_PX + 30) * math.sin(ra)
        d.ellipse([bx - 6, by - 6, bx + 6, by + 6], fill=(60, 70, 66))
        d.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=(30, 36, 33))
    # periscope housing
    d.rounded_rectangle([PX0 - 22, PY0 - 64, PX0 + PS + 22, PY0 + PS + 22], 18, fill=(18, 26, 23), outline=(50, 62, 56),
                        width=3)
    d.rectangle([PX0 - 4, PY0 - 4, PX0 + PS + 4, PY0 + PS + 4], fill=(0, 0, 0))
    d.text((PX0, PY0 - 38), "PERISCOPE", font=font(VF, 40), fill=G_TXT, anchor="lm")
    d.text((PX0 + PS, PY0 - 38), "TARGET · JELLYFISH", font=font(VF, 30), fill=G_DIM, anchor="rm")
    # readout panel
    d.rounded_rectangle([PX0 - 22, 800, PX0 + PS + 22, 1050], 18, fill=(10, 18, 15), outline=(50, 62, 56), width=3)
    # header
    d.text((40, 52), "SPECTRAL TRACING", font=font(VF, 54), fill=G_TXT, anchor="lm")
    d.text((40, 92), "SONAR · FREQUENCY SCOPE", font=font(VF, 30), fill=G_DIM, anchor="lm")
    return np.asarray(im)


CHROME = _chrome()


def _scope_labels():
    """small dim labels on the glass: coarse centre, fine rim, ring numbers."""
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    c = S / 2
    for w in (32, 64, 96):
        r = w / 128 * SR_PX
        a = math.radians(-58)
        d.text((c + r * math.cos(a) + 4, c + r * math.sin(a) - 4), str(w), font=font(VF, 24), fill=150, anchor="lb")
    return np.asarray(im, np.float32) / 255


LAB = _scope_labels()


# ------------------------------------------------------------------ dynamic pieces
def range_ring(st):
    """our range (n/2) at fractional step, animated over the first 0.45 of a growth step."""
    k = int(st)
    new = OURS[k] / 2
    old = OURS[k - 1] / 2 if k > 0 else new
    if new == old:
        return float(new), 0.0
    f = ease_out(clamp((st - k) / 0.45))
    return old + (new - old) * f, 1.0 - clamp((st - k) / 0.9)


def speed_ring(st):
    k = int(st)
    new = SPEED3[k] / 2
    old = SPEED3[k - 1] / 2 if k > 0 else new
    if new == old:
        return float(new)
    return old + (new - old) * ease_out(clamp((st - k) / 0.35))


def lsnr_at(st):
    k = int(st)
    f = st - k
    return L[k] * (1 - f) + L[min(k + 1, N_STEPS - 1)] * f


def scope(t, st, dim=1.0):
    Lr = lsnr_at(st)
    if t < T_RUN0:                       # poster / dive: the target's full echo (step 50), fading into step 0
        f = ease((t - T_DIVE) / (T_RUN0 - T_DIVE)) if t >= T_DIVE else 0.0
        Lr = L[N_STEPS - 1] * (1 - f) + L[0] * f
    Lp = Lr[W0] * (1 - WFR) + Lr[np.minimum(W0 + 1, 128)] * WFR
    s = 1 / (1 + np.exp(-2.6 * (Lp - LD) - 0.6))                # echo strength; ~0.35 at delta
    fi = int(t * 30)
    rng = np.random.default_rng(fi)
    cl = rng.random((S // 3, S // 3)).astype(np.float32) ** 3
    cl = cv2.resize(cl, (S, S), interpolation=cv2.INTER_NEAREST)
    I = s * 1.05 * TEX + (1 - s) * 0.45 * cl
    # sweep persistence (beam period 2.4 s, clockwise on screen)
    beam = (t / 2.4) * 2 * np.pi
    dth = np.mod(beam - THETA, 2 * np.pi)
    I = I * (0.42 + 0.58 * np.exp(-dth / 1.6))
    I += 0.55 * np.exp(-dth / 0.04) * INSIDE * (0.3 + 0.7 * (RING / 128))
    # outside our range: dim (not scanned)
    rr, flash = range_ring(st)
    if t < T_RUN0:
        f = ease((t - T_DIVE) / (T_RUN0 - T_DIVE)) if t >= T_DIVE else 0.0
        rr = 128 * (1 - f) + 32 * f
    out = RING > rr
    I = np.where(out, np.minimum(I * 0.13, 0.12), I)
    I *= INSIDE
    glow = cv2.GaussianBlur(I, (0, 0), 5)
    J = (0.85 * I + 0.6 * glow) * dim
    rgb = np.clip(J[..., None] ** 0.85, 0, 1.4) * GREEN[None, None]
    white = np.clip(J - 1.0, 0, 1)[..., None] * np.array([150, 40, 110])[None, None]
    rgb = rgb + white
    rgb += (GRAT * 120 * dim)[..., None] * np.array([0.3, 1.0, 0.55])[None, None]
    rgb += (LAB * 160 * dim)[..., None] * np.array([0.3, 1.0, 0.55])[None, None]
    return np.clip(rgb, 0, 255).astype(np.uint8), rr, flash


def circle_layer(img, cx, cy, r, col, width, dashed=False, glow=False):
    """draw a circle (optionally dashed) onto RGB uint8 numpy image via PIL."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    if dashed:
        n = 72
        for k in range(n):
            if k % 2:
                continue
            a0, a1 = 360 * k / n, 360 * (k + 1) / n
            d.arc([cx - r, cy - r, cx + r, cy + r], a0, a1, fill=col, width=width)
    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=width)
    return np.asarray(im)


@lru_cache(64)
def mosaic(k):
    n = int(OURS[k])
    m = token_mosaic(x0(IDX, k), n, PS).astype(np.float32)
    t = n // 2
    cell = PS / t
    a = clamp((cell - 3.5) / 12) * 0.6
    if a > 0:
        e = np.arange(PS)
        line = (np.floor(e / cell) != np.floor((e + 1) / cell))
        m[line, :] *= 1 - a
        m[:, line] *= 1 - a
    return m


@lru_cache(4)
def final_panel():
    return final(IDX, PS).astype(np.float32)


def periscope(t, st):
    if t < T_DIVE:
        img = final_panel()
    elif t < T_RUN0:
        f = ease((t - T_DIVE) / (T_RUN0 - T_DIVE))
        img = final_panel() * (1 - f) + mosaic(0) * f
    elif t < T_END:
        k = int(st)
        f = st - k
        img = mosaic(k)
        if k + 1 < N_STEPS and OURS[k + 1] == OURS[k]:
            img = img * (1 - f) + mosaic(k + 1) * f
    else:
        f = ease((t - T_END) / 0.6)
        img = mosaic(49) * (1 - f) + final_panel() * f
    img = img.copy()
    # green periscope cast + scanlines + reticle
    img = img * 0.9 + np.array([0, 14, 6])
    img[::3] *= 0.86
    out = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    c = PS / 2
    col = (120, 255, 170)
    for s_ in (-1, 1):
        d.line([c + s_ * 40, c, c + s_ * 120, c], fill=col, width=2)
        d.line([c, c + s_ * 40, c, c + s_ * 120], fill=col, width=2)
    for x_, y_ in ((14, 14), (PS - 14, 14), (14, PS - 14), (PS - 14, PS - 14)):
        dx = 40 if x_ < c else -40
        dy = 40 if y_ < c else -40
        d.line([x_, y_, x_ + dx, y_], fill=col, width=3)
        d.line([x_, y_, x_, y_ + dy], fill=col, width=3)
    return np.asarray(im)


def frame(t):
    st = step_of(t)
    img = CHROME.copy()
    dim = 1.0 if t < T_END else 1 - 0.82 * ease((t - T_END) / 0.8)
    sc, rr, flash = scope(t, st, dim)
    # paste scope (circular mask)
    reg = img[SCY:SCY + S, SCX:SCX + S]
    m = (RPX <= SR_PX + 12)[..., None]
    reg[:] = np.where(m, np.maximum(sc, (np.array([2, 8, 5]) * 1).astype(np.uint8)), reg)
    cx, cy = SCX + S / 2, SCY + S / 2
    # SPEED fixed 2x circle (red dashed)
    if t >= T_RUN0 - 0.2:
        rs = speed_ring(st) / 128 * SR_PX
        a = dim * clamp((t - (T_RUN0 - 0.2)) / 0.4)
        if a > 0:
            col = tuple(int(c_ * a + b_ * (1 - a)) for c_, b_ in zip(RED, (5, 10, 8)))
            img = circle_layer(img, cx, cy, rs, col, 3, dashed=True)
    # our range circle (amber, glow)
    rpx = rr / 128 * SR_PX
    if dim > 0.4:
        img = circle_layer(img, cx, cy, rpx + 3, tuple(int(v * 0.35) for v in AMBER), 9)
    img = circle_layer(img, cx, cy, rpx, AMBER if dim > 0.4 else (120, 100, 30), 4)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    k = int(st)
    # labels on the scope
    if t < T_END:
        d.text((cx, cy + 22), "COARSE", font=font(VF, 26), fill=(150, 255, 190), anchor="mt", stroke_width=3,
               stroke_fill=(0, 0, 0))
        d.text((cx, cy - SR_PX - 34), "FINE DETAIL", font=font(VF, 30), fill=G_TXT, anchor="mb")
        a = math.radians(-35)
        lx, ly = cx + (rpx + 12) * math.cos(a), cy + (rpx + 12) * math.sin(a)
        d.text((lx, ly), f"OUR RANGE {int(round(rr))}", font=font(VF, 30), fill=AMBER, anchor="lb", stroke_width=3,
               stroke_fill=(0, 0, 0))
        if t >= T_RUN0:
            rs = speed_ring(st) / 128 * SR_PX
            a = math.radians(140)
            lx, ly = cx + (rs + 10) * math.cos(a), cy + (rs + 10) * math.sin(a)
            d.text((lx, ly), "FIXED 2X RULE", font=font(VF, 28), fill=RED, anchor="rt", stroke_width=3,
                   stroke_fill=(0, 0, 0))
        # "pinging empty sea" when the fixed rule jumps (steps 27, 36)
        for js in (27, 36):
            tj = time_of(js)
            if tj <= t < tj + 1.7:
                al = clamp((t - tj) / 0.15) * clamp((tj + 1.7 - t) / 0.3)
                col = tuple(int(c_ * al + b_ * (1 - al)) for c_, b_ in zip(RED, (2, 8, 5)))
                rs = (SPEED3[js] / 2 + OURS[js] / 2) / 2 / 128 * SR_PX
                px_, py_ = cx, cy + rs
                d.text((px_, py_), "pinging empty sea", font=font(VF, 34), fill=col, anchor="mm", stroke_width=3,
                       stroke_fill=(0, 0, 0))
    # periscope
    im.paste(Image.fromarray(periscope(t, st)), (PX0, PY0))
    # growth flash on periscope
    if T_RUN0 <= t < T_END and flash > 0:
        d.rectangle([PX0 - 4, PY0 - 4, PX0 + PS + 4, PY0 + PS + 4],
                    outline=tuple(int(v * flash) for v in AMBER), width=6)
    # readouts
    if True:
        y = 828
        n = int(OURS[k]) if t >= T_RUN0 else 64
        stp = (k + 1) if t >= T_RUN0 else 0
        rows = [("STEP", f"{stp:>2d} / 50", G_TXT),
                ("RANGE", f"ring {n // 2} of 128", AMBER),
                ("TOKENS", f"{fmt((n // 2) ** 2)} of 16,384", AMBER),
                ("FIXED 2X", f"{fmt((SPEED3[k] // 2) ** 2) if t >= T_RUN0 else '1,024'} tokens", RED)]
        if t < T_DIVE:
            rows = [(r[0], "STANDBY" if i == 0 else "--", r[2]) for i, r in enumerate(rows)]
        for lab, val, col in rows:
            d.text((PX0 + 10, y), lab, font=font(VF, 44), fill=G_DIM, anchor="lt")
            d.text((PX0 + PS - 10, y), val, font=font(VF, 50), fill=col, anchor="rt")
            y += 54
    if t < T_DIVE + 0.2:
        a = 1 if t < T_DIVE else 1 - (t - T_DIVE) / 0.2
        d.text((cx, cy - 150), "TARGET ECHO", font=font(VF, 60), fill=tuple(int(v * a) for v in (150, 255, 190)),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0))
        d.text((PX0 + PS / 2, PY0 + PS - 30), "TARGET", font=font(VF, 44),
               fill=tuple(int(v * a) for v in (150, 255, 190)), anchor="mb", stroke_width=3, stroke_fill=(0, 0, 0))
    if T_DIVE - 0.1 <= t < T_RUN0 + 0.6:
        a = clamp((t - T_DIVE + 0.1) / 0.15) * clamp((T_RUN0 + 0.6 - t) / 0.3)
        d.text((cx, cy - 120), "DIVE", font=font(VF, 90), fill=tuple(int(v * a) for v in (150, 255, 190)),
               anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0))
    # end card over the dimmed scope
    if t >= T_END + 0.4:
        a = ease((t - T_END - 0.4) / 0.4)
        bx = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(bx).rounded_rectangle([cx - 400, cy - 215, cx + 400, cy + 235], 24,
                                             fill=(0, 6, 3, int(200 * a)), outline=(60, 140, 90, int(255 * a)), width=2)
        im.paste(bx, (0, 0), bx)
        d = ImageDraw.Draw(im)
        sc_ = back_out((t - T_END - 0.4) / 0.5)
        d.text((cx, cy - 150), "TARGET RESOLVED", font=font(VF, 64),
               fill=tuple(int(v * a) for v in (150, 255, 190)), anchor="mm")
        if t >= T_END + 0.9:
            a2 = clamp((t - T_END - 0.9) / 0.25)
            sz = int(150 * (0.6 + 0.4 * back_out((t - T_END - 0.9) / 0.45)))
            d.text((cx, cy - 10), f"{SP['speedup']:.1f}X faster", font=font(VF, sz),
                   fill=tuple(int(v * a2) for v in PURPLE), anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0))
        if t >= T_END + 1.5:
            a3 = clamp((t - T_END - 1.5) / 0.3)
            d.text((cx, cy + 105), f"{SP['t_ours']:.1f} s  vs  {SP['t_full']:.1f} s at full size", font=font(VF, 46),
                   fill=tuple(int(v * a3) for v in (210, 230, 220)), anchor="mm")
        if t >= T_END + 2.1:
            a4 = clamp((t - T_END - 2.1) / 0.3)
            d.text((cx, cy + 185), "Spectral Tracing", font=font(VF, 72), fill=tuple(int(v * a4) for v in AMBER),
                   anchor="mm")
        _ = sc_
    out = np.asarray(im).astype(np.float32)
    # CRT vignette + faint scanlines over everything
    out[::2] *= 0.94
    return np.clip(out * VIG, 0, 255).astype(np.uint8)


def _vig():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)
    return (1 - 0.28 * np.clip(r - 0.55, 0, 1) ** 1.5)[..., None]


VIG = _vig()


# ------------------------------------------------------------------ audio
def ping(freq, dur=1.6, vol=0.35):
    t = np.arange(int(dur * SR)) / SR
    y = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.35) + 0.4 * np.sin(2 * np.pi * freq * 2.01 * t) * np.exp(-t / 0.15)
    y *= np.minimum(1, t / 0.003)
    # simple reverb: feedback delays
    out = y.copy()
    for dl, g in ((0.071, 0.45), (0.113, 0.35), (0.197, 0.28), (0.31, 0.2)):
        i = int(dl * SR)
        out[i:] += g * y[:-i]
    return vol * out


def build_audio(path):
    tr = Track(DUR)
    n = int(DUR * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(0)
    # hull hum: 48/96 Hz with slow LFO + filtered brown noise
    hum = 0.10 * np.sin(2 * np.pi * 48 * t) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.21 * t)) + 0.05 * np.sin(2 * np.pi * 96 * t)
    br = np.cumsum(rng.normal(0, 1, n))
    br = br - np.convolve(br, np.ones(4800) / 4800, "same")
    br = br / np.abs(br).max() * 0.08
    bed = hum + br
    fade = np.minimum(1, t / 0.6) * np.clip((DUR - t) / 1.0, 0, 1)
    tr.add(bed * fade, 0)
    # sea clutter hiss: falls with the noise (steps), louder early
    hiss = rng.normal(0, 1, n)
    hiss = np.convolve(hiss, np.array([1, -0.6]), "same")
    st = np.array([step_of(x) for x in t[::480]])
    lev = np.interp(t, t[::480], 0.05 * (1 - st / 50) ** 1.5 + 0.008) * (t > T_DIVE) * (t < T_END + 0.5)
    tr.add(hiss * lev, 0)
    # regular sonar ping every beam turn (2.4 s), start at the dive
    tt = 0.15
    while tt < T_END:
        tr.add(ping(1180, 2.0, 0.28), tt)
        tt += 2.4
    # echo returns: soft blips when the emerged-ring count steps up
    prev = 0
    for k in range(N_STEPS):
        em = int((L[k, 1:] >= LD).sum())
        if em > prev and k > 0:
            tk = time_of(k)
            fr = 700 + 9 * min(em, 128)
            tr.add(tone(fr, 0.18, "sine", vol=0.09, decay=0.05), tk + 0.12, pan=0.4 * math.sin(k))
        prev = em
    # range extension: rising chirp + mechanical click at each real growth
    for (k, old, new) in GROWS:
        tk = time_of(k)
        d = 0.35
        tt_ = np.arange(int(d * SR)) / SR
        f0, f1 = 300 + 4 * old, 300 + 4 * new
        ph = 2 * np.pi * np.cumsum(f0 + (f1 - f0) * tt_ / d) / SR
        ch = 0.22 * np.sin(ph) * np.exp(-tt_ / 0.2) * np.minimum(1, tt_ / 0.01)
        tr.add(ch, tk)
        clk = rng.normal(0, 1, int(0.02 * SR)) * np.exp(-np.arange(int(0.02 * SR)) / 150) * 0.4
        tr.add(clk, tk)
        tr.add(ping(1500 + 6 * new, 1.2, 0.18), tk + 0.05)
    # fixed-rule jumps: dull low thud (empty sea)
    for js in (27, 36):
        tk = time_of(js)
        tr.add(tone(70, 0.6, "sine", vol=0.3, decay=0.2), tk)
        tr.add(ping(420, 1.4, 0.16), tk + 0.02)
    # surface: big deep ping + major chord swell
    tr.add(ping(880, 3.0, 0.4), T_END + 0.4)
    for k_, nm in enumerate((261.6, 329.6, 392.0, 523.3)):
        d = DUR - (T_END + 0.9)
        tt_ = np.arange(int(d * SR)) / SR
        sw = 0.07 * np.sin(2 * np.pi * nm * tt_) * np.minimum(1, tt_ / 0.6) * np.clip((d - tt_) / 1.2, 0, 1)
        tr.add(sw, T_END + 0.9, pan=-0.5 + k_ / 3)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
