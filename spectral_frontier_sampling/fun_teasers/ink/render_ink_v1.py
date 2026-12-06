"""Spectral Tracing, 20-s sumi-e ink teaser, v1 (numpy + PIL + cv2 frames -> ffmpeg, synthesized plucks). No manim.

Prompt: mountain lake (50). The painting is the model's real clean estimate x0-hat at each of the 50 steps, turned into
ink wash on rice paper and drawn to scale: the scroll's painted side is 760 px * n / 256 for the real latent side n of
OURS[50] (64 for steps 0-28, then 14 growths 66 ... 256 at steps 29-46). At each growth the scroll unrolls to the new
size and the brush in hand goes back to the rack while the next, finer brush comes out (15 brushes, bristle width
proportional to 256 / n). Each step's new detail is painted in by a diagonal brush stroke (wipe from x0-hat of the
previous step to this one). Broad steps 0-28 crossfade under slow wash loops of the widest brush.

  0.0-1.7   poster: finished ink painting (final image), title
  1.7-2.5   ink lifts off, scroll rolls up to the 64 size, brush 1 comes out
  2.5-3.1   first broad wash (blank -> step 0)
  3.1-5.6   steps 1-28 on the 64 grid (crossfade, broad brush loops)
  5.6-15.7  steps 29-49: 14 growths (unroll + brush swap + stroke), 7 plain strokes
 15.7-20.0  brush back on the rack, colour blooms, red seal "5.6x", closing line

Numbers: tokens (n/2)^2 of 16,384 (common.tokens); 5.6x = PROMPTS[50]['speedup'] (12.5 s vs 70.5 s, measured).
Usage: python render_ink_v1.py l|h  |  python render_ink_v1.py still t1 t2 ...
"""
import math
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (OURS, PROMPTS, SR, Track, clamp, cli, ease, ease_out, fmt, font, note, pluck,  # noqa: E402
                    tokens, x0, final)

IDX = 50
NAME = "ST_ink_v1"
W, H = 1920, 1080
DUR = 20.0
SCHED = OURS[IDX]
SIZES = sorted(set(int(s) for s in SCHED))            # 15 sizes: 64, 66, ..., 256
BR = {n: i for i, n in enumerate(SIZES)}             # brush index per size
SP = PROMPTS[IDX]["speedup"]
T_OURS, T_FULL = PROMPTS[IDX]["t_ours"], PROMPTS[IDX]["t_full"]

# ------------------------------------------------------------------ palette
PAPER = np.array([238, 230, 212], np.float32)
INK = np.array([20, 21, 27], np.float32)
VERMIL = np.array([212, 58, 38], np.float32)
INDIGO = np.array([70, 92, 130], np.float32)
SEAL = (182, 28, 30)
LIGHT = (236, 226, 204)
DIMT = (160, 146, 124)
SILK = np.array([34, 54, 60], np.float32)
WOOD = (52, 30, 22)

# ------------------------------------------------------------------ layout
CX, CY = 640, 540            # scroll centre
SMAX = 760                   # painted side at n = 256
MARG = 24                    # paper margin around the painting
SILKW = 20                   # silk mount border
RACK_X0, RACK_X1, RACK_Y = 1260, 1850, 150
HOOKS = np.linspace(RACK_X0 + 22, RACK_X1 - 22, len(SIZES))
TX = 1555                    # right column centre for text


def side_px(n):
    return SMAX * n / 256.0


# ------------------------------------------------------------------ timeline
T_POSTER = 1.7
T_LIFT = (1.7, 2.5)
T_FIRST = (2.5, 3.1)
BROAD_DT = 0.09
T_BROAD0 = 3.1
GROW_DT, PLAIN_DT, SWAP_DT = 0.55, 0.33, 0.22


def build_slots():
    """slot j paints frame j over frame j-1; returns list of (j, t0, t1, grows)."""
    slots = [(0, T_FIRST[0], T_FIRST[1], False)]
    t = T_BROAD0
    for j in range(1, 29):
        slots.append((j, t, t + BROAD_DT, False))
        t += BROAD_DT
    for j in range(29, 50):
        g = SCHED[j] != SCHED[j - 1]
        d = GROW_DT if g else PLAIN_DT
        slots.append((j, t, t + d, bool(g)))
        t += d
    return slots


SLOTS = build_slots()
T_END_STEPS = SLOTS[-1][2]
T_BACK = (T_END_STEPS, T_END_STEPS + 0.45)
T_BLOOM = (T_END_STEPS + 0.1, T_END_STEPS + 1.0)
T_SEAL = T_END_STEPS + 1.15
T_LINE = T_END_STEPS + 1.7


# ------------------------------------------------------------------ static assets
def _noise(shape, sigma, seed):
    r = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    r = cv2.GaussianBlur(r, (0, 0), sigma)
    return (r - r.mean()) / (r.std() + 1e-6)


@lru_cache(None)
def paper_tex():
    """rice paper, 900 x 900: warm base, low-frequency mottling, long fibres."""
    S = 900
    rng = np.random.default_rng(7)
    m = 0.5 * _noise((S, S), 40, 1) + 0.3 * _noise((S, S), 8, 2) + 0.12 * _noise((S, S), 1.0, 3)
    base = PAPER[None, None] * (1 + 0.018 * m[..., None])
    fib = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(fib)
    for _ in range(1400):
        x, y = rng.uniform(0, S, 2)
        a = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(8, 46)
        pts = []
        for k in range(6):
            a += rng.normal(0, 0.35)
            x += L / 6 * math.cos(a)
            y += L / 6 * math.sin(a)
            pts.append((x, y))
        d.line(pts, fill=int(rng.uniform(40, 110)), width=1)
    fib = np.asarray(fib.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255
    out = base * (1 - 0.07 * fib[..., None])
    return np.clip(out, 0, 255), fib, m


@lru_cache(16)
def _streak(S):
    """horizontal dry-brush streaks, fixed to the paper."""
    a = _noise((900 // 3, 900 // 24), 1.2, 31)
    a = cv2.resize(a, (900, 900), interpolation=cv2.INTER_CUBIC)
    o = (900 - S) // 2
    return a[o:o + S, o:o + S]


@lru_cache(None)
def desk():
    """dark walnut desk with grain and vignette."""
    g = _noise((H // 4, W), 1.5, 11)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    g2 = cv2.resize(_noise((H // 30, W // 2), 2, 12), (W, H), interpolation=cv2.INTER_CUBIC)
    base = np.array([30, 22, 18], np.float32)[None, None] * (1 + 0.10 * g[..., None] + 0.08 * g2[..., None])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = 1 - 0.45 * (((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.7)) ** 2)
    return np.clip(base * v[..., None], 0, 255)


def ink_render(img, S, color=0.55, cool=0.0):
    """uint8 RGB -> ink painting on paper at S x S (float RGB). color = vermilion strength, cool = indigo tint."""
    im = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    L = 0.30 * im[..., 0] + 0.55 * im[..., 1] + 0.15 * im[..., 2]
    red = np.clip((im[..., 0] - np.maximum(im[..., 1], im[..., 2])) / (im[..., 0] + 0.05) * 2.0 - 0.3, 0, 1)
    d = np.clip((0.88 - L) / 0.78, 0, 1) ** 0.95
    # graded washes: four soft ink layers, mixed with the continuous tone
    q = sum(0.25 * np.clip((d - th) / 0.07 + 0.5, 0, 1) for th in (0.14, 0.36, 0.58, 0.80))
    d = 0.55 * q + 0.45 * d
    d = d * (1 - 0.65 * red)
    sb = max(1.0, S * 0.010)
    db = cv2.GaussianBlur(d, (0, 0), sb)
    d = np.maximum(d, 0.82 * db)                                   # ink bleeds into the lighter paper
    d = d + 0.35 * np.clip(d - cv2.GaussianBlur(d, (0, 0), sb * 2.5), 0, 1)   # darker wash edges
    tex, fib, m = paper_tex()
    o = (900 - S) // 2
    fb = fib[o:o + S, o:o + S]
    mm = m[o:o + S, o:o + S]
    st = _streak(S)
    d = np.clip(d * (0.88 + 0.06 * mm + 0.10 * fb + 0.05 * st * (1 - np.abs(2 * d - 1))), 0, 1)   # granulation, dry brush
    paper = tex[o:o + S, o:o + S]
    out = paper * (1 - d[..., None] * (1 - INK / 255)[None, None])
    red = cv2.GaussianBlur(red, (0, 0), sb * 0.6)
    a = (color * red)[..., None]
    out = out * (1 - a + a * VERMIL / 255)
    if cool > 0:
        blu = np.clip((im[..., 2] - im[..., 0]) * 2.0, 0, 1)
        b = (cool * blu * (1 - red))[..., None]
        out = out * (1 - b + b * INDIGO / 255 * 1.6)
    return np.clip(out, 0, 255)


@lru_cache(64)
def painted(j, S):
    """step j's x0-hat as ink at S px (j = -1: blank paper; j = 99: final image with colour)."""
    if j == -1:
        tex = paper_tex()[0]
        o = (900 - S) // 2
        return tex[o:o + S, o:o + S].copy()
    if j == 99:
        return ink_render(final(IDX, 1024), S, color=0.85, cool=0.35)
    return ink_render(x0(IDX, j), S)


def brush_sprite(i, n_total=len(SIZES)):
    """vertical brush, tip at the bottom centre. Returns RGBA uint8 and the tip offset (x, y) in the sprite."""
    n = SIZES[i]
    bw = 7.0 * 256 / n                              # bristle width ∝ 256 / n: 28 px (n = 64) ... 7 px (n = 256)
    hw = max(7.0, 0.62 * bw + 3)
    hl = 300 - 80 * i / (n_total - 1)
    hcol, hlit, hband = [((176, 140, 86), (204, 172, 116), (120, 88, 50)),
                         ((110, 38, 30), (150, 64, 50), (200, 160, 80)),
                         ((34, 30, 30), (70, 64, 62), (196, 158, 82))][i % 3]
    hair = np.array([232, 224, 204]) * (1 - i / (n_total - 1)) + np.array([150, 104, 62]) * (i / (n_total - 1))
    bl = 28 + 2.0 * bw
    k = 3                                          # supersample
    Wd = int((bw + 16) * k)
    Ht = int((300 + bl + 26) * k)
    im = Image.new("RGBA", (Wd, Ht), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = Wd / 2
    y0 = 8 * k
    # hanging loop
    d.ellipse([cx - 5 * k, y0 - 6 * k, cx + 5 * k, y0 + 4 * k], outline=(150, 120, 80, 255), width=int(1.5 * k))
    # bamboo handle with nodes
    d.rounded_rectangle([cx - hw / 2 * k, y0, cx + hw / 2 * k, y0 + hl * k], radius=hw / 2 * k, fill=hcol + (255,))
    d.rectangle([cx - hw / 2 * k + k, y0, cx - hw / 2 * k + 2.2 * k, y0 + hl * k], fill=hlit + (255,))
    for yy in (0.28, 0.62):
        d.rectangle([cx - hw / 2 * k, y0 + hl * k * yy, cx + hw / 2 * k, y0 + hl * k * yy + 2.5 * k], fill=hband + (255,))
    # ferrule
    fy = y0 + hl * k
    fw = max(hw, bw * 0.85)
    d.rectangle([cx - fw / 2 * k, fy - 14 * k, cx + fw / 2 * k, fy], fill=(40, 30, 26, 255))
    # bristles: belly then taper to a point, light base, ink-black tip
    by0 = fy
    steps = 40
    for s in range(steps):
        u0, u1 = s / steps, (s + 1) / steps
        wid = lambda u: bw * (1.0 + 0.25 * math.sin(math.pi * min(1, u * 1.6))) * (1 - u) ** 0.8 if u < 1 else 0  # noqa
        wu0, wu1 = wid(u0) / 2 * k, max(0.4, wid(u1) / 2 * k)
        c = np.clip(hair * (1 - min(1, u0 * 2.2)) + np.array([22, 20, 22]) * min(1, u0 * 2.2), 0, 255)
        d.polygon([(cx - wu0, by0 + u0 * bl * k), (cx + wu0, by0 + u0 * bl * k),
                   (cx + wu1, by0 + u1 * bl * k), (cx - wu1, by0 + u1 * bl * k)], fill=tuple(int(v) for v in c) + (255,))
    im = im.resize((Wd // k, Ht // k), Image.LANCZOS)
    a = np.asarray(im).copy()
    tip = (Wd / k / 2, (by0 + bl * k) / k)
    return a, tip


@lru_cache(None)
def brushes():
    return [brush_sprite(i) for i in range(len(SIZES))]


@lru_cache(None)
def rotated(i, ang):
    """brush i rotated by ang degrees about its tip; returns RGBA and tip position."""
    a, (tx, ty) = brushes()[i]
    h, w = a.shape[:2]
    pad = int(max(h, w))
    big = np.zeros((2 * pad, 2 * pad, 4), np.uint8)
    ox, oy = int(pad - tx), int(pad - ty)
    big[oy:oy + h, ox:ox + w] = a
    M = cv2.getRotationMatrix2D((pad, pad), ang, 1.0)
    r = cv2.warpAffine(big, M, (2 * pad, 2 * pad), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(r[..., 3] > 0)
    y0, y1, x0_, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return r[y0:y1, x0_:x1].copy(), (pad - x0_, pad - y0)


def blit_rgba(dst, src, x, y):
    h, w = src.shape[:2]
    x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x].astype(np.float32)
    a = s[..., 3:4] / 255
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - a) + s[..., :3] * a


def shadow_rgba(dst, src, x, y, off=(10, 14), op=0.35, blur=6):
    a = src[..., 3].astype(np.float32) / 255
    pad = blur * 3
    m = np.pad(a, pad)
    m = cv2.GaussianBlur(m, (0, 0), blur) * op
    h, w = m.shape
    xx, yy = int(x + off[0] - pad), int(y + off[1] - pad)
    X0, Y0, X1, Y1 = max(0, xx), max(0, yy), min(dst.shape[1], xx + w), min(dst.shape[0], yy + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    mm = m[Y0 - yy:Y1 - yy, X0 - xx:X1 - xx, None]
    dst[Y0:Y1, X0:X1] *= (1 - mm)


# ------------------------------------------------------------------ state at time t
def slot_at(t):
    for s in SLOTS:
        if s[1] <= t < s[2]:
            return s
    return None


def size_at(t):
    """displayed latent side (float, animated during the unroll) and the current brush index."""
    if t < T_LIFT[0]:
        return 256.0
    if t < T_LIFT[1]:
        u = ease((t - T_LIFT[0] - 0.15) / 0.6)
        return 256 + (64 - 256) * u
    n = 64.0
    for j, t0, t1, g in SLOTS:
        if t < t0:
            break
        if g:
            u = ease((t - t0) / SWAP_DT)
            n = SCHED[j - 1] + (SCHED[j] - SCHED[j - 1]) * u
    return n


def current_size(t):
    """integer latent side shown in the counter (jumps at the start of a growth slot)."""
    n = 64
    for j, t0, t1, g in SLOTS:
        if t >= t0:
            n = int(SCHED[j])
    return n


def mount(img, S, cx=CX, cy=CY):
    """draw silk mount, paper painting and rollers onto img (float). Returns painting top-left."""
    pw = S + 2 * MARG
    sw = pw + 2 * SILKW
    x0s, y0s = cx - sw / 2, cy - sw / 2
    # soft shadow of the scroll
    sh = np.zeros((H, W), np.float32)
    cv2.rectangle(sh, (int(x0s + 12), int(y0s + 18)), (int(x0s + sw + 12), int(y0s + sw + 18)), 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 14) * 0.55
    img *= (1 - sh[..., None])
    ix0, iy0, ix1, iy1 = int(round(x0s)), int(round(y0s)), int(round(x0s + sw)), int(round(y0s + sw))
    img[iy0:iy1, ix0:ix1] = SILK
    # faint silk pattern
    hh, ww = iy1 - iy0, ix1 - ix0
    yy, xx = np.mgrid[0:hh, 0:ww]
    pat = ((xx + yy) % 14 < 2) | ((xx - yy) % 14 < 2)
    img[iy0:iy1, ix0:ix1][pat] *= 1.10
    px0, py0 = int(round(cx - pw / 2)), int(round(cy - pw / 2))
    tex = paper_tex()[0]
    pwi = int(round(pw))
    o = (900 - pwi) // 2
    img[py0:py0 + pwi, px0:px0 + pwi] = tex[o:o + pwi, o:o + pwi]
    # rollers top and bottom
    for yr in (iy0 - 14, iy1 - 4):
        x_a, x_b = ix0 - 18, ix1 + 18
        cv2.rectangle(img, (x_a, yr), (x_b, yr + 18), WOOD, -1)
        cv2.rectangle(img, (x_a, yr + 2), (x_b, yr + 5), (88, 56, 40), -1)
        for xe in (x_a - 12, x_b):
            cv2.rectangle(img, (xe, yr - 3), (xe + 12, yr + 21), (24, 16, 14), -1)
            cv2.rectangle(img, (xe + 2, yr - 1), (xe + 4, yr + 19), (70, 50, 40), -1)
    return int(round(cx - S / 2)), int(round(cy - S / 2))


def wipe_mask(S, u, soft):
    """diagonal reveal from the top-left: 1 where painted. u in [0, 1], soft = edge width in px."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    c = u * (2 * S + 2 * soft) - soft
    pos = xx + yy
    # wavy brush front
    pos = pos + soft * 0.35 * np.sin(xx / max(8, S * 0.05)) * np.cos(yy / max(9, S * 0.07))
    return np.clip((c - pos) / soft + 0.5, 0, 1)


def painting_at(t, S):
    """the painting content at displayed size S (int) and the brush front (u, soft) if a stroke is running."""
    if t < T_LIFT[0]:
        return painted(99, S), None
    if t < T_LIFT[1]:
        u = ease((t - T_LIFT[0]) / 0.5)
        a = painted(99, S)
        b = painted(-1, S)
        return a * (1 - u) + b * u, None
    if t < T_FIRST[0]:
        return painted(-1, S), None
    if t >= T_END_STEPS:
        a = painted(49, S)
        u = ease((t - T_BLOOM[0]) / (T_BLOOM[1] - T_BLOOM[0]))
        return a * (1 - u) + painted(99, S) * u, None
    s = slot_at(t)
    if s is None:                                     # gap between first wash and broad steps
        return painted(0, S), None
    j, t0, t1, g = s
    if t0 < T_BROAD0 or j >= 29:                      # brush stroke wipe
        ts = t0 + (SWAP_DT if g else 0)
        if t < ts:
            return _resized(j - 1, S), None
        u = clamp((t - ts) / (t1 - ts))
        soft = max(20.0, S * 0.18 * 64 / SCHED[j])
        m = wipe_mask(S, ease(u), soft)[..., None]
        prev = _resized(j - 1, S)
        return prev * (1 - m) + painted(j, S) * m, (u, soft)
    u = (t - t0) / (t1 - t0)                           # broad steps: crossfade
    return painted(j - 1, S) * (1 - u) + painted(j, S) * u, None


def _resized(j, S):
    if j < 0:
        return painted(-1, S)
    return painted(j, S)


def brush_pose(t, S, front, tl):
    """where the active brush is: returns list of (index, tip_x, tip_y, angle, lift) to draw in hand / in flight."""
    out = []
    px0, py0 = tl
    ang_hand = -28.0

    def rack_tip(i):
        a, (tx, ty) = brushes()[i]
        return HOOKS[i], RACK_Y + 6 + (ty - 8)

    def hand_tip(tt):
        if front is not None:
            u, soft = front
            c = ease(u) * (2 * S + 2 * soft) - soft
            s = 0.5 + 0.42 * math.sin(2 * math.pi * 2.2 * u)
            # point on line x + y = c inside the square
            lo, hi = max(0, c - S), min(S, c)
            if hi < lo:
                lo = hi = clamp(c / 2, 0, S)
            x = lo + (hi - lo) * s
            return px0 + clamp(x, 0, S), py0 + clamp(c - x, 0, S)
        # slow wash loops
        w = 2 * math.pi * tt
        return (px0 + S * (0.5 + 0.33 * math.sin(0.55 * w)), py0 + S * (0.5 + 0.3 * math.sin(1.1 * w + 0.6)))

    def fly(i, a, b, u, a_ang, b_ang):
        u = ease(u)
        x = a[0] + (b[0] - a[0]) * u
        y = a[1] + (b[1] - a[1]) * u - 120 * math.sin(math.pi * u)
        return (i, x, y, a_ang + (b_ang - a_ang) * u)

    if t < T_LIFT[1] - 0.35:
        return out
    if t < T_FIRST[0] + 0.05:                         # brush 0 comes out of the rack
        u = (t - (T_LIFT[1] - 0.35)) / 0.4
        return [fly(0, rack_tip(0), hand_tip(t), u, 0, ang_hand)]
    if t >= T_BACK[0]:
        u = (t - T_BACK[0]) / (T_BACK[1] - T_BACK[0])
        i = BR[256]
        if u >= 1:
            return out
        return [fly(i, (px0 + S * 0.7, py0 + S * 0.65), rack_tip(i), u, ang_hand, 0)]
    s = slot_at(t)
    n = current_size(t)
    i = BR[n]
    if s is not None and s[3] and t < s[1] + SWAP_DT:   # swap: old goes back, new comes out
        u = (t - s[1]) / SWAP_DT
        io = BR[int(SCHED[s[0] - 1])]
        here = (px0 + S * 0.92, py0 + S * 0.92)
        return [fly(io, here, rack_tip(io), u, ang_hand, 0), fly(i, rack_tip(i), here, u, 0, ang_hand)]
    x, y = hand_tip(t)
    if s is not None and s[3] is False and front is None and s[0] >= 29:
        pass
    return [(i, x, y, ang_hand)]


# ------------------------------------------------------------------ frame
def frame(t):
    img = desk().copy()
    nS = size_at(t)
    S = int(round(side_px(nS)))
    S += S % 2
    tl = mount(img, S)
    content, front = painting_at(t, S)
    px0, py0 = tl
    img[py0:py0 + S, px0:px0 + S] = content

    # seal on the painting (top right, in the sky)
    if t >= T_SEAL:
        draw_seal(img, px0 + S - 150, py0 + 34, t - T_SEAL)

    # brush rack: bar, hooks, hanging brushes (minus the ones in hand / flight)
    poses = brush_pose(t, S, front, tl)
    busy = {p[0] for p in poses}
    if t >= T_BACK[1]:
        busy = set()
    cv2.rectangle(img, (RACK_X0 - 30, RACK_Y - 8), (RACK_X1 + 30, RACK_Y + 6), (150, 118, 70), -1)
    cv2.rectangle(img, (RACK_X0 - 30, RACK_Y - 8), (RACK_X1 + 30, RACK_Y - 4), (196, 162, 104), -1)
    for xr in (RACK_X0 - 30, RACK_X1 + 18):
        cv2.rectangle(img, (xr, RACK_Y - 30), (xr + 12, RACK_Y + 470), (110, 80, 48), -1)
    for i, hx in enumerate(HOOKS):
        if i in busy:
            continue
        a, (tx, ty) = brushes()[i]
        shadow_rgba(img, a, hx - tx, RACK_Y - 2, off=(8, 10), op=0.4, blur=5)
        blit_rgba(img, a, hx - tx, RACK_Y - 2)
    # active brushes
    for (i, x, y, ang) in poses:
        r, (rx, ry) = rotated(i, round(ang))
        shadow_rgba(img, r, x - rx, y - ry, off=(16, 22), op=0.38, blur=8)
        blit_rgba(img, r, x - rx, y - ry)

    out = np.clip(img, 0, 255).astype(np.uint8)
    pim = Image.fromarray(out)
    d = ImageDraw.Draw(pim)
    draw_text(d, t)
    return np.asarray(pim)


def draw_seal(img, x, y, dt):
    s = 118
    u = ease_out(dt / 0.25)
    sc = 1.35 - 0.35 * u
    op = clamp(dt / 0.12)
    seal = seal_sprite()
    ss = int(s * sc)
    a = cv2.resize(seal, (ss, ss), interpolation=cv2.INTER_AREA)
    a = a.astype(np.float32)
    a[..., 3] *= op
    cx, cy = x + s / 2, y + s / 2
    blit_rgba(img, a, cx - ss / 2, cy - ss / 2)


@lru_cache(None)
def seal_sprite():
    s, k = 118, 3
    im = Image.new("RGBA", (s * k, s * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([3 * k, 3 * k, (s - 3) * k, (s - 3) * k], radius=10 * k, fill=SEAL + (255,))
    d.rounded_rectangle([11 * k, 11 * k, (s - 11) * k, (s - 11) * k], radius=6 * k, outline=(240, 222, 200, 255),
                        width=3 * k)
    f = font("Cinzel.ttf", 40 * k)
    d.text((s * k / 2, s * k / 2 + 2 * k), f"{SP:.1f}×", font=f, fill=(244, 228, 206, 255), anchor="mm")
    a = np.asarray(im.resize((s, s), Image.LANCZOS)).astype(np.float32)
    rough = 0.75 + 0.25 * np.clip(_noise((s, s), 1.2, 21) * 0.6 + 0.6, 0, 1)
    a[..., 3] *= rough
    return np.clip(a, 0, 255).astype(np.uint8)


def draw_text(d, t):
    if t < T_LIFT[1]:
        op = 1 - clamp((t - T_LIFT[0]) / 0.4)
        if op > 0:
            c = tuple(int(v * op + 30 * (1 - op)) for v in LIGHT)
            c2 = tuple(int(v * op + 30 * (1 - op)) for v in DIMT)
            d.text((TX, 720), "Spectral Tracing", font=font("Cinzel.ttf", 62), fill=c, anchor="mm")
            d.text((TX, 790), "broad washes first, the fine brush last", font=font("cmunti.ttf", 32), fill=c2,
                   anchor="mm")
        return
    if t < T_END_STEPS + 0.3:
        n = current_size(t)
        op = clamp((t - T_LIFT[1] + 0.2) / 0.4) * (1 - clamp((t - T_END_STEPS) / 0.3))
        c = tuple(int(v * op + 30 * (1 - op)) for v in LIGHT)
        c2 = tuple(int(v * op + 30 * (1 - op)) for v in DIMT)
        k = 0
        for j, t0, t1, g in SLOTS:
            if t >= t0:
                k = j
        d.text((TX, 700), f"{fmt(tokens(n))}", font=font("cmunrm.ttf", 76), fill=c, anchor="mm")
        d.text((TX, 768), "of 16,384 tokens", font=font("cmunti.ttf", 34), fill=c2, anchor="mm")
        d.text((TX, 840), f"step {k + 1} of 50", font=font("cmunrm.ttf", 28), fill=c2, anchor="mm")
        return
    op = clamp((t - T_LINE) / 0.5)
    c = tuple(int(v * op + 30 * (1 - op)) for v in LIGHT)
    c2 = tuple(int(v * op + 30 * (1 - op)) for v in DIMT)
    cs = tuple(int(v * op + 30 * (1 - op)) for v in (226, 92, 70))
    d.text((TX, 680), "Spectral Tracing", font=font("Cinzel.ttf", 62), fill=c, anchor="mm")
    d.text((TX, 748), "fine brush only when the detail is ready", font=font("cmunti.ttf", 32), fill=c2, anchor="mm")
    d.text((TX, 840), f"{SP:.1f}× faster than full resolution", font=font("Cinzel.ttf", 34), fill=cs, anchor="mm")
    d.text((TX, 888), f"{T_OURS:.1f} s vs {T_FULL:.1f} s", font=font("cmunrm.ttf", 28), fill=c2, anchor="mm")


# ------------------------------------------------------------------ audio
def build_audio(path):
    tr = Track(DUR)
    rng = np.random.default_rng(5)
    n = int(DUR * SR)
    # wind: brown-ish noise, slow swell
    w = np.cumsum(rng.standard_normal(n)).astype(np.float64)
    w = w - cv2.GaussianBlur(w.reshape(1, -1).astype(np.float32), (0, 0), 2000).ravel()
    w /= np.abs(w).max() + 1e-9
    tt = np.arange(n) / SR
    w *= 0.05 * (0.6 + 0.4 * np.sin(2 * np.pi * tt / 7.0)) * np.minimum(1, tt / 1.5) * np.minimum(1, (DUR - tt) / 1.5)
    tr.add(np.stack([w, np.roll(w, 900)], 1), 0.0)

    def swish(dur, vol=0.12, bright=1.0):
        m = int(dur * SR)
        x = rng.standard_normal(m)
        x = x - np.convolve(x, np.ones(6) / 6, "same") * (1.2 - 0.6 * bright)   # rough band-pass
        x = np.convolve(x, np.ones(3) / 3, "same")
        e = np.sin(np.pi * np.linspace(0, 1, m)) ** 1.5
        return vol * x * e / (np.abs(x).max() + 1e-9)

    def koto(f, dur=2.4, vol=0.32, seed=0):
        a = pluck(f, dur, vol, damp=0.9975, seed=seed)
        b = pluck(f * 1.003, dur, vol * 0.5, damp=0.997, seed=seed + 1)
        y = a + b
        y = np.convolve(y, np.ones(2) / 2, "same")
        return y * np.minimum(1, np.arange(len(y)) / 60)

    # opening: low open chord
    tr.add(koto(note("D3"), 3.0, 0.30, 1), 0.05, -0.3)
    tr.add(koto(note("A3"), 3.0, 0.22, 2), 0.18, 0.3)
    # ink lifts: paper rustle
    tr.add(swish(0.7, 0.10, 0.3), T_LIFT[0] + 0.1, 0.2)
    # broad wash strokes
    tr.add(swish(0.6, 0.16, 0.4), T_FIRST[0], -0.2)
    t = T_BROAD0
    while t < SLOTS[29][1] - 0.3:
        tr.add(swish(0.8, 0.07, 0.4), t, float(rng.uniform(-0.4, 0.4)))
        t += 0.85
    # step strokes and growth plucks: pentatonic, higher = finer brush
    scale = ["D4", "E4", "F#4", "A4", "B4", "D5", "E5", "F#5", "A5", "B5", "D6", "E6", "F#6", "A6"]
    gi = 0
    for j, t0, t1, g in SLOTS[29:]:
        if g:
            tr.add(koto(note(scale[gi]), 2.2, 0.26, 10 + gi), t0, -0.5 + gi / 13)
            tr.add(swish(t1 - t0 - SWAP_DT, 0.09, 0.8), t0 + SWAP_DT, 0.3 - gi / 20)
            gi += 1
        else:
            tr.add(swish(t1 - t0, 0.06, 0.9), t0, 0.1)
    # seal thump + closing arpeggio
    m = int(0.5 * SR)
    th = np.sin(2 * np.pi * 68 * np.arange(m) / SR) * np.exp(-np.arange(m) / SR / 0.08) * 0.5
    th[:200] += rng.standard_normal(200) * 0.3
    tr.add(th, T_SEAL + 0.08)
    for k, nm in enumerate(["D4", "F#4", "A4", "D5", "A5"]):
        tr.add(koto(note(nm), 3.2, 0.22, 40 + k), T_SEAL + 0.35 + k * 0.16, -0.4 + k * 0.2)
    b = tr.buf / (np.abs(tr.buf).max() + 1e-9)
    tr.buf = np.tanh(4.0 * b)                        # soft limiter: lifts the quiet plucks under the seal thump
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
