"""Spectral Tracing fun teaser #7: folk-art nesting dolls, v1 (2026-12-06). numpy + PIL frames -> ffmpeg, no manim.

Prompt: astronaut in dunes (cinematic 35). Our real schedule OURS[35]: 64 until step 37, then one growth at every step
38..48: 66, 68, 72, 74, 86, 90, 112, 126, 160, 214, 256 (12 dolls). Doll height is proportional to the latent side n.
Each doll's belly shows the model's real clean estimate x0-hat at that step as a mosaic of (n/2)^2 tokens.

  0.0-2.4   poster: the 64 doll alone on the table (ghost outlines of the 11 bigger dolls behind it); steps 0..37 tick
  2.4-10.1  11 growths at the real steps: the next doll's bottom half pops in, its top half drops on, clack
 10.4-14.3  cut-away view, one step clock for both: Spectral Tracing (12 shells) vs fixed 2x stages (SPEED-3: 64, 128 at
            step 27, 256 at step 36). Inside each shell: warm wood where detail has emerged (rings up to the spectral
            frontier of this sample, common.frontier), grey static where the tokens are still noise.
            End: compute 12% vs 35% of full res (paper FLOP model, common.compute_frac).
 14.3-20.0  family photo: the 12 dolls smallest to largest, each with its own x0-hat, the largest with the final image;
            "7.7x faster" (9.2 s vs 70.7 s, measured, PROMPTS[35]).

Usage: python render_matryoshka_v1.py l|h | still t1 t2 ...
"""
import os
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (OURS, SPEED3, PROMPTS, FONTS, SR, Track, back_out, clamp, cli, compute_frac, ease, ease_out,  # noqa
                    final, fmt, frontier, growth_steps, note, pluck, tokens, x0, token_mosaic)

NAME = "ST_matryoshka_v1"
DUR = 20.0
W, H = 1920, 1080
IDX = 35
SCHED = OURS[IDX]
GROW = growth_steps(IDX)                         # [(38, 64, 66), ..., (48, 214, 256)]
SIZES = [64] + [g[2] for g in GROW]              # 12 dolls
BORN = [37] + [g[0] for g in GROW]               # the step each doll's belly image comes from
FRONT = frontier(IDX)
SPEEDUP = PROMPTS[IDX]["t_full"] / PROMPTS[IDX]["t_ours"]
C_OURS, C_S3 = compute_frac(SCHED), compute_frac(SPEED3)

# palette
CREAM = (246, 231, 207)
GOLD = (226, 170, 52)
GOLD_D = (150, 98, 22)
INK = (43, 27, 23)
RED = (198, 40, 40)
PURPLE = (224, 64, 251)
AMBER = (255, 202, 40)
BODY = [(198, 40, 40), (34, 110, 80), (31, 78, 156), (224, 150, 30), (142, 27, 27), (214, 96, 34)]
SCARF = [(224, 150, 30), (198, 40, 40), (226, 170, 52), (142, 27, 27), (31, 78, 156), (34, 110, 80)]

# timeline
T_TICK0, T_TICK1 = 0.6, 2.4                      # steps 0..37 tick
DURS = [1.15, 0.9, 0.78, 0.7, 0.64, 0.6, 0.58, 0.58, 0.58, 0.58, 0.62]
G_T0 = [T_TICK1 + sum(DURS[:j]) for j in range(len(DURS))]
T_GEND = G_T0[-1] + DURS[-1]                    # ~10.1
TB0, TB_CLK0, TB_CLK1, TB1 = 10.35, 10.9, 13.3, 14.3
TC0 = 14.45
T_POP = [TC0 + 0.25 + 0.13 * i for i in range(12)]
T_SPEED = T_POP[-1] + 0.45


def F(name, size, var=None):
    return _font(name, size, var)


@lru_cache(None)
def _font(name, size, var):
    f = ImageFont.truetype(os.path.join(FONTS, name), size)
    if var:
        f.set_variation_by_name(var)
    return f


# ------------------------------------------------------------------ doll shape
def profile(y):
    """half-width (in doll heights) at height y in [0, 1] from the top."""
    y = np.asarray(y, float)
    hd = np.clip(1 - ((y - 0.205) / 0.205) ** 2, 0, None)
    head = 0.265 * np.sqrt(hd)
    d = np.clip(np.abs((y - 0.66) / 0.40), 0, 1)
    body = 0.40 * (1 - d ** 2.4) ** (1 / 2.4)
    body = np.where(y < 0.26, 0, body)
    r = np.maximum(head, body)
    return r


@lru_cache(None)
def _profile_px(h):
    """smoothed half-width per row for a doll of h px (rows 0..h-1)."""
    ys = (np.arange(h) + 0.5) / h
    r = profile(ys)
    k = max(1, int(0.018 * h))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    ker /= ker.sum()
    rp = np.pad(r, 3 * k, mode="edge")
    rs = np.convolve(rp, ker, mode="valid")
    top = ys < 0.2                                   # keep the round top of the head exact
    rs[top] = np.minimum(rs[top], r[top]) if h > 0 else rs[top]
    rs[top] = r[top]
    return rs * h


def silhouette(h, scale_w=1.0):
    """bool mask (h, w) of the doll; w = 0.84 h."""
    w = int(round(0.84 * h))
    r = _profile_px(h) * scale_w
    xs = np.arange(w) + 0.5 - w / 2
    return np.abs(xs[None, :]) <= r[:, None], w


def ell(d, cx, cy, rx, ry, fill, outline=None, width=1):
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill, outline=outline, width=width)


def flower(d, cx, cy, r, petal, center):
    for a in range(5):
        ang = a * 2 * np.pi / 5 - np.pi / 2
        ell(d, cx + 0.62 * r * np.cos(ang), cy + 0.62 * r * np.sin(ang), 0.42 * r, 0.42 * r, petal)
    ell(d, cx, cy, 0.34 * r, 0.34 * r, center)


@lru_cache(64)
def doll_sprite(h, ci, img_key):
    """RGBA uint8 (h, w, 4) of a closed doll of height h px, colour index ci, belly image img_key = (kind, n, step)."""
    S = 2
    hh = h * S
    mask, ww = silhouette(hh)
    body = np.array(BODY[ci % len(BODY)], float)
    scarf = np.array(SCARF[ci % len(SCARF)], float)
    rgb = np.zeros((hh, ww, 3), float)
    rgb[:] = body
    # scarf (head) region: rows above the neck
    ys = (np.arange(hh) + 0.5) / hh
    rgb[ys < 0.40] = scarf
    im = Image.fromarray(rgb.astype(np.uint8))
    d = ImageDraw.Draw(im)
    cx = ww / 2
    U = hh
    # scarf edge band + dots
    d.rectangle([0, 0.385 * U, ww, 0.405 * U], fill=GOLD)
    for k in range(-6, 7):
        ell(d, cx + k * 0.052 * U, 0.395 * U, 0.008 * U, 0.008 * U, CREAM)
    # face
    ell(d, cx, 0.215 * U, 0.170 * U, 0.150 * U, CREAM)
    # hair bangs
    d.chord([cx - 0.17 * U, 0.065 * U, cx + 0.17 * U, 0.26 * U], 180, 360, fill=(92, 52, 28))
    d.chord([cx - 0.17 * U, 0.115 * U, cx + 0.17 * U, 0.20 * U], 0, 180, fill=CREAM)
    d.line([cx, 0.07 * U, cx, 0.16 * U], fill=(60, 32, 16), width=max(1, int(0.006 * U)))
    # eyes, cheeks, mouth
    for s in (-1, 1):
        ell(d, cx + s * 0.062 * U, 0.215 * U, 0.016 * U, 0.021 * U, INK)
        ell(d, cx + s * 0.062 * U - 0.005 * U, 0.209 * U, 0.005 * U, 0.005 * U, (255, 255, 255))
        d.arc([cx + s * 0.062 * U - 0.024 * U, 0.172 * U, cx + s * 0.062 * U + 0.024 * U, 0.20 * U], 200, 340,
              fill=INK, width=max(1, int(0.004 * U)))
        ell(d, cx + s * 0.098 * U, 0.262 * U, 0.030 * U, 0.024 * U, (232, 120, 120))
    ell(d, cx, 0.298 * U, 0.022 * U, 0.012 * U, (190, 30, 40))
    ell(d, cx, 0.293 * U, 0.016 * U, 0.004 * U, (230, 80, 80))
    # neck flower
    flower(d, cx, 0.43 * U, 0.04 * U, CREAM, GOLD)
    # apron panel behind the medallion
    m0, m1 = 0.515 * U, 0.935 * U
    ms = m1 - m0
    d.rounded_rectangle([cx - ms / 2 - 0.035 * U, m0 - 0.03 * U, cx + ms / 2 + 0.035 * U, m1 + 0.03 * U],
                        radius=0.06 * U, fill=CREAM)
    d.rounded_rectangle([cx - ms / 2 - 0.018 * U, m0 - 0.014 * U, cx + ms / 2 + 0.018 * U, m1 + 0.014 * U],
                        radius=0.045 * U, fill=GOLD)
    # corner flowers
    for sx in (-1, 1):
        for fy in (0.50, 0.95):
            flower(d, cx + sx * (ms / 2 + 0.03 * U), fy * U, 0.05 * U, (250, 240, 220), RED if ci % 2 else GOLD_D)
    # seam and bottom band
    d.rectangle([0, 0.474 * U, ww, 0.486 * U], fill=GOLD_D)
    d.rectangle([0, 0.965 * U, ww, 0.985 * U], fill=GOLD)
    for k in range(-9, 10):
        ell(d, cx + k * 0.04 * U, 0.975 * U, 0.006 * U, 0.006 * U, RED)
    rgb = np.asarray(im, float)
    # lacquer shading: round body, warm key light from the upper left
    r = _profile_px(hh)
    xs = np.arange(ww) + 0.5 - cx
    u = xs[None, :] / np.maximum(r[:, None], 1)
    shade = 0.70 + 0.30 * np.sqrt(np.clip(1 - u ** 2, 0, 1)) - 0.08 * ys[:, None]
    rgb *= shade[..., None]
    # medallion: real x0-hat as tokens
    kind, n, step = img_key
    px = int(ms)
    if kind == "final":
        med = np.asarray(Image.fromarray(final(IDX, 1024)).resize((px, px), Image.LANCZOS), float)
    else:
        med = token_mosaic(x0(IDX, step), n, px).astype(float)
    mi = Image.new("L", (px, px), 0)
    ImageDraw.Draw(mi).rounded_rectangle([0, 0, px - 1, px - 1], radius=0.035 * U, fill=255)
    ma = np.asarray(mi, float)[..., None] / 255
    y0, x0_ = int(m0), int(cx - px / 2)
    rgb[y0:y0 + px, x0_:x0_ + px] = rgb[y0:y0 + px, x0_:x0_ + px] * (1 - ma) + med * ma
    # gloss highlight
    gy, gx = np.mgrid[0:hh, 0:ww]
    g = np.exp(-(((gx - (cx - 0.20 * U)) / (0.06 * U)) ** 2 + ((gy - 0.68 * U) / (0.20 * U)) ** 2))
    g += 0.8 * np.exp(-(((gx - (cx - 0.12 * U)) / (0.05 * U)) ** 2 + ((gy - 0.10 * U) / (0.05 * U)) ** 2))
    rgb += 70 * g[..., None]
    rgb = np.clip(rgb, 0, 255)
    # outline
    m = mask.astype(np.uint8) * 255
    edge = np.asarray(Image.fromarray(m).filter(ImageFilter.MinFilter(max(3, int(0.008 * U) | 1))))
    rgb[(m > 0) & (edge == 0)] = (60, 20, 12)
    rgba = np.dstack([rgb, m]).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA").resize((ww // S, hh // S), Image.LANCZOS)
    return np.asarray(out)


SPLIT = 0.48


def blend(dst, rgba, x, y, alpha=1.0):
    """alpha-composite rgba sprite onto dst (float or uint8 RGB) at top-left x, y."""
    h, w = rgba.shape[:2]
    x, y = int(round(x)), int(round(y))
    xa, ya = max(0, x), max(0, y)
    xb, yb = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if xb <= xa or yb <= ya:
        return
    s = rgba[ya - y:yb - y, xa - x:xb - x]
    a = s[..., 3:4].astype(np.float32) / 255 * alpha
    dst[ya:yb, xa:xb] = dst[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a


# ------------------------------------------------------------------ background
@lru_cache(None)
def background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # warm wall with soft light from the upper left and a folk-pattern damask
    wall = np.zeros((H, W, 3), np.float32)
    top, bot = np.array([60, 30, 22]), np.array([112, 58, 34])
    t = (yy / 880)[..., None]
    wall[:] = top * (1 - t) + bot * t
    glow = np.exp(-(((xx - 1150) / 760) ** 2 + ((yy - 520) / 520) ** 2))[..., None]
    wall += glow * np.array([90, 60, 30])
    pat = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(pat)
    for gy in range(-60, 900, 120):
        for gx in range(-60, W + 60, 120):
            ox = 60 if (gy // 120) % 2 else 0
            cx, cy = gx + ox, gy
            for a in range(6):
                ang = a * np.pi / 3
                d.ellipse([cx + 16 * np.cos(ang) - 9, cy + 16 * np.sin(ang) - 9, cx + 16 * np.cos(ang) + 9,
                           cy + 16 * np.sin(ang) + 9], fill=255)
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=0)
            d.ellipse([cx + 52, cy - 3, cx + 58, cy + 3], fill=200)
    p = np.asarray(pat.filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
    wall = wall * (1 - 0.10 * p) + np.array([220, 160, 90]) * 0.10 * p
    # table
    TT = 905
    rng = np.random.default_rng(3)
    wob = np.cumsum(rng.normal(0, 1, W)).astype(np.float32)
    wob = (wob - wob.mean()) / (wob.std() + 1e-6)
    grain = np.sin((yy * 0.22 + 2.5 * wob[None, :] + 6 * np.sin(xx / 310)) * 1.0)
    grain2 = np.sin(yy * 0.9 + 1.3 * wob[None, :])
    wood = np.array([128, 74, 36], np.float32) * (0.86 + 0.08 * grain[..., None] + 0.04 * grain2[..., None])
    wood *= (1.0 - 0.25 * ((yy - TT) / (H - TT)).clip(0, 1))[..., None]
    img = np.where((yy >= TT)[..., None], wood, wall)
    img[TT:TT + 4] = np.array([200, 140, 80])
    # vignette
    v = 1 - 0.45 * (((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.75)) ** 2)
    img *= np.clip(v, 0.35, 1)[..., None]
    return np.clip(img, 0, 255).astype(np.float32)


BASE_Y = 958           # where dolls stand in scene A and C


def shadow(img, cx, by, w, alpha=0.5):
    x0_, x1 = int(cx - w * 1.3), int(cx + w * 1.3)
    y0_, y1 = int(by - w * 0.17), int(by + w * 0.17)
    if x1 <= x0_:
        return
    yy, xx = np.mgrid[y0_:y1, x0_:x1]
    a = np.exp(-(((xx - cx) / (w * 0.48)) ** 2 + ((yy - by - w * 0.01) / (w * 0.05)) ** 2)) * alpha
    ya, yb = max(0, y0_), min(H, y1)
    xa, xb = max(0, x0_), min(W, x1)
    a = a[ya - y0_:yb - y0_, xa - x0_:xb - x0_]
    img[ya:yb, xa:xb] *= (1 - a)[..., None]


def draw_text(img, xy, s, fnt, fill, anchor="la", stroke=0, stroke_fill=(40, 16, 10), alpha=1.0):
    """draw text onto float img via a PIL overlay (only the text bbox)."""
    if alpha <= 0:
        return
    tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    d.text(xy, s, font=fnt, fill=tuple(fill) + (255,), anchor=anchor, stroke_width=stroke,
           stroke_fill=tuple(stroke_fill) + (255,))
    bb = tmp.getbbox()
    if not bb:
        return
    a = np.asarray(tmp.crop(bb), np.float32)
    al = a[..., 3:4] / 255 * alpha
    x0_, y0_, x1, y1 = bb
    img[y0_:y1, x0_:x1] = img[y0_:y1, x0_:x1] * (1 - al) + a[..., :3] * al


# ------------------------------------------------------------------ scene A: growth on the table
HA_MAX = 830                    # px height of the 256 doll in scene A
CX_A = 1210


def hA(n):
    return int(round(HA_MAX * n / 256))


def doll_at(img, n, ci, key, cx, by, alpha=1.0, part="all", dy_top=0.0):
    sp = doll_sprite(hA(n) if part != "lineup" else n, ci, key) if part != "lineup" else None
    if sp is None:
        return
    h, w = sp.shape[:2]
    x, y = cx - w / 2, by - h
    s = int(round(SPLIT * h))
    if part == "all":
        blend(img, sp, x, y, alpha)
    elif part == "bottom":
        blend(img, sp[s:], x, y + s, alpha)
    elif part == "top":
        blend(img, sp[:s], x, y + dy_top, alpha)


@lru_cache(None)
def ghost_layer():
    """faint outlines of the 12 doll sizes, nested at the table spot (scene A poster)."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for n in SIZES[1:]:
        h = hA(n)
        r = _profile_px(h)
        ys = np.arange(0, h, 2)
        left = [(CX_A - r[y], BASE_Y - h + y) for y in ys]
        right = [(CX_A + r[y], BASE_Y - h + y) for y in ys[::-1]]
        pts = left + right + [left[0]]
        d.line(pts, fill=(255, 220, 160, 46), width=2)
    return np.asarray(lay)


def sparkles(img, cx, cy, t, R):
    """little gold stars burst on landing (t = seconds since landing)."""
    if t < 0 or t > 0.45:
        return
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    a = int(255 * (1 - t / 0.45))
    for k in range(9):
        ang = k * 2 * np.pi / 9 + 0.3
        rr = R * (0.55 + 0.9 * ease_out(t / 0.45))
        x, y = cx + rr * np.cos(ang), cy + 0.45 * rr * np.sin(ang)
        s = 9 * (1 - t / 0.45) + 3
        d.polygon([(x, y - s), (x + s * 0.3, y - s * 0.3), (x + s, y), (x + s * 0.3, y + s * 0.3), (x, y + s),
                   (x - s * 0.3, y + s * 0.3), (x - s, y), (x - s * 0.3, y - s * 0.3)], fill=(255, 220, 120, a))
    blend(img, np.asarray(lay), 0, 0)


def hud_a(img, step, n, alpha=1.0):
    draw_text(img, (90, 92), "Spectral Tracing", F("Cinzel.ttf", 76, "Bold"), CREAM, stroke=3, alpha=alpha)
    draw_text(img, (94, 190), "a doll just a little bigger,", F("Baloo2.ttf", 40, "Medium"), (240, 205, 150), alpha=alpha)
    draw_text(img, (94, 238), "only when the detail is there", F("Baloo2.ttf", 40, "Medium"), (240, 205, 150), alpha=alpha)
    y = 380
    draw_text(img, (94, y), "step", F("Baloo2.ttf", 36, "Medium"), (230, 190, 140), alpha=alpha)
    draw_text(img, (94, y + 34), f"{step + 1} / 50", F("Baloo2.ttf", 78, "Bold"), CREAM, stroke=2, alpha=alpha)
    draw_text(img, (94, y + 150), "latent", F("Baloo2.ttf", 36, "Medium"), (230, 190, 140), alpha=alpha)
    draw_text(img, (94, y + 184), f"{n} × {n}", F("Baloo2.ttf", 78, "Bold"), AMBER, stroke=2, alpha=alpha)
    draw_text(img, (94, y + 300), "tokens", F("Baloo2.ttf", 36, "Medium"), (230, 190, 140), alpha=alpha)
    draw_text(img, (94, y + 334), f"{fmt(tokens(n))}", F("Baloo2.ttf", 78, "Bold"), CREAM, stroke=2, alpha=alpha)
    draw_text(img, (94, y + 424), "of 16,384", F("Baloo2.ttf", 40, "Medium"), (230, 190, 140), alpha=alpha)


def scene_a(t):
    img = background().copy()
    blend(img, ghost_layer(), 0, 0, 1.0 if t < T_GEND else 1 - clamp((t - T_GEND) / 0.3))
    # which growth are we in
    if t < T_TICK1:
        k = int(np.floor(clamp((t - T_TICK0) / (T_TICK1 - T_TICK0)) * 37 + 1e-6))
        n = 64
        shadow(img, CX_A, BASE_Y, hA(n) * 0.8)
        doll_at(img, 64, 0, ("x0", 64, k), CX_A, BASE_Y)
        hud_a(img, k, n)
        return img
    j = max(i for i in range(len(G_T0)) if G_T0[i] <= t) if t < T_GEND else None
    if j is None:
        n = 256
        shadow(img, CX_A, BASE_Y, hA(n) * 0.8)
        doll_at(img, 256, 11, ("x0", 256, 48), CX_A, BASE_Y)
        hud_a(img, 48, n)
        return img
    D = DURS[j]
    u = (t - G_T0[j]) / D
    n_in, n_out = SIZES[j], SIZES[j + 1]
    step = BORN[j + 1]
    key_in = ("x0", n_in, BORN[j])
    key_out = ("x0", n_out, step)
    land = 0.62
    if u < land:
        # inner doll stands, the bigger bottom half pops in around it, the top half drops
        pop = back_out(clamp(u / 0.22))
        h_out = hA(n_out)
        shadow(img, CX_A, BASE_Y, h_out * 0.8 * max(pop, 0.6))
        # rim (dark opening of the bottom half)
        rim_y = BASE_Y - h_out * (1 - SPLIT)
        rw = _profile_px(h_out)[int(SPLIT * h_out)]
        if pop > 0.05:
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(lay).ellipse([CX_A - rw, rim_y - 0.035 * h_out, CX_A + rw, rim_y + 0.035 * h_out],
                                        fill=(52, 22, 12, int(255 * clamp(pop))))
            blend(img, np.asarray(lay), 0, 0)
        doll_at(img, n_in, j, key_in, CX_A, BASE_Y)
        if pop > 0.02:
            sp = doll_sprite(h_out, j + 1, key_out)
            s = int(round(SPLIT * sp.shape[0]))
            bot = sp[s:]
            if pop < 0.999:
                bh, bw = bot.shape[:2]
                sw, sh = max(1, int(bw * (0.85 + 0.15 * pop))), max(1, int(bh * (0.85 + 0.15 * pop)))
                bot = np.asarray(Image.fromarray(bot, "RGBA").resize((sw, sh), Image.BILINEAR))
            blend(img, bot, CX_A - bot.shape[1] / 2, BASE_Y - bot.shape[0], clamp(pop * 1.4))
            # top half falls (accelerating)
            ut = clamp((u - 0.22) / (land - 0.22))
            fall = (1 - ut ** 2) * (0.62 * h_out + 80)
            if ut > 0:
                blend(img, sp[:s], CX_A - sp.shape[1] / 2, BASE_Y - sp.shape[0] - fall, clamp(ut * 3))
        hud_a(img, BORN[j], n_in)
    else:
        v = (u - land) / (1 - land)
        bounce = np.sin(clamp(v * 2.2) * np.pi) * 8 * (1 - clamp(v))
        h_out = hA(n_out)
        shadow(img, CX_A, BASE_Y, h_out * 0.8)
        doll_at(img, n_out, j + 1, key_out, CX_A, BASE_Y - bounce)
        sparkles(img, CX_A, BASE_Y - h_out * SPLIT * 1.05, (u - land) * D, h_out * 0.5)
        hud_a(img, step, n_out)
    return img


# ------------------------------------------------------------------ scene B: cut-away comparison
HB = 640
BASE_B = 905
CX_B = (560, 1360)


@lru_cache(None)
def sil_b(n, inset=0):
    """mask of a doll of side n at scene-B scale, shrunk by `inset` px (wall), full-frame bool at its spot."""
    h = int(round(HB * n / 256))
    m, w = silhouette(h)
    if inset:
        mm = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(2 * inset + 1))
        m = np.asarray(mm) > 0
    return m, h, w


def put_mask(canvas, mask, cx, by, color, alpha=1.0, lift=0):
    h, w = mask.shape
    x, y = int(round(cx - w / 2)), int(round(by - h - lift))
    sub = canvas[y:y + h, x:x + w]
    a = mask[..., None].astype(np.float32) * alpha
    canvas[y:y + h, x:x + w] = sub * (1 - a) + np.asarray(color, np.float32) * a


def static_tex(seed):
    rng = np.random.default_rng(seed)
    s = rng.integers(70, 200, (H // 3 + 1, W // 3 + 1)).astype(np.float32)
    return np.repeat(np.repeat(s, 3, 0), 3, 1)[:H, :W]


WALL = 5


def cutaway(img, cx, sched, k, stat, ci_off=0):
    """nested shells of every size this schedule has used up to step k; static in the hollow, warm wood up to the
    emerged size 2 x frontier (clamped to the current doll)."""
    used = sorted(set(int(s) for s in sched[:k + 1]))
    outer = used[-1]
    emerged = int(np.clip(2 * FRONT[k], 0, outer))
    lift = 0
    # outer shells, from big to small; each inner doll sits on the floor of the one around it
    lifts = {}
    for i, n in enumerate(used[::-1]):
        lifts[n] = 0
    for i, n in enumerate(used[::-1]):
        ci = SIZES.index(n) if n in SIZES else (3 if n == 128 else 0)
        m, h, w = sil_b(n)
        put_mask(img, m, cx, BASE_B, BODY[(ci + ci_off) % len(BODY)], lift=lifts[n])
        mi, hi, wi = sil_b(n, WALL)
        # hollow: static
        hh_, ww_ = mi.shape
        x, y = int(round(cx - ww_ / 2)), int(round(BASE_B - hh_ - lifts[n]))
        a = mi[..., None].astype(np.float32)
        st = stat[y:y + hh_, x:x + ww_, None]
        img[y:y + hh_, x:x + ww_] = img[y:y + hh_, x:x + ww_] * (1 - a) + st * a
        # emerged detail inside this shell (warm wood), never bigger than the hollow
        e = min(emerged, n)
        if e > 8:
            me, he, we = sil_b(e, WALL + 1 if e >= n else 0)
            # clip to this shell's hollow by drawing inside; same base
            hh2, ww2 = me.shape
            x2, y2 = int(round(cx - ww2 / 2)), int(round(BASE_B - hh2 - lifts[n] - (0 if e >= n else WALL)))
            sub = img[y2:y2 + hh2, x2:x2 + ww2]
            yy = np.linspace(0, 1, hh2)[:, None, None]
            wood = np.array([236, 178, 96], np.float32) * (1 - 0.25 * yy) + np.array([0, 0, 0]) * yy
            a2 = me[..., None].astype(np.float32)
            img[y2:y2 + hh2, x2:x2 + ww2] = sub * (1 - a2) + wood * a2
    return outer, emerged


def noise_tokens(sched, k):
    outer = int(sched[k])
    e = int(np.clip(2 * FRONT[k], 0, outer))
    return tokens(outer) - tokens(e)


def step_b(t):
    """scene-B step clock: steps 0..24 fast, 25..48 slow (where the two schedules differ), then 49."""
    u = clamp((t - TB_CLK0) / (TB_CLK1 - TB_CLK0))
    if u < 0.15:
        return int(u / 0.15 * 24)
    if u < 0.95:
        return 24 + int((u - 0.15) / 0.8 * 24.999)
    return 49


def scene_b(t):
    img = background().copy()
    fade = clamp((t - TB0) / 0.35) * (1 - clamp((t - (TB1 - 0.1)) / 0.3))
    k = step_b(t)
    stat = static_tex(int(t * 60) % 997)
    a = img.copy()
    for side, (cx, sched, title) in enumerate(((CX_B[0], SCHED, "Spectral Tracing"),
                                               (CX_B[1], SPEED3, "fixed 2× stages"))):
        shadow(a, cx, BASE_B, HB * int(sched[k]) / 256 * 0.8, 0.55)
        outer, emerged = cutaway(a, cx, sched, k, stat, 0)
        col = AMBER if side == 0 else CREAM
        draw_text(a, (cx, 92), title, F("Cinzel.ttf", 58, "Bold"), col, anchor="mm", stroke=3)
        nd = len(set(int(s) for s in sched[:k + 1]))
        draw_text(a, (cx, 160), f"{nd} doll{'s' if nd > 1 else ''} so far", F("Baloo2.ttf", 38, "Medium"),
                  (240, 205, 150), anchor="mm")
        draw_text(a, (cx, 960), f"{fmt(tokens(outer))} of 16,384 tokens", F("Baloo2.ttf", 40, "Bold"), CREAM,
                  anchor="mm", stroke=2)
        nt = noise_tokens(sched, k)
        draw_text(a, (cx, 1012), f"{fmt(nt)} still noise", F("Baloo2.ttf", 36, "Medium"), (200, 200, 200),
                  anchor="mm", stroke=2)
        if t > TB_CLK1 + 0.15:
            c = C_OURS if side == 0 else C_S3
            al = clamp((t - TB_CLK1 - 0.15) / 0.25)
            draw_text(a, (cx, 222), f"{c * 100:.0f}% of full-res compute", F("Baloo2.ttf", 44, "Bold"),
                      AMBER if side == 0 else (255, 150, 140), anchor="mm", stroke=3, alpha=al)
    # step clock + legend
    draw_text(a, (W / 2, 300), f"step {k + 1} / 50", F("Baloo2.ttf", 44, "Bold"), CREAM, anchor="mm", stroke=2)
    lx, ly = W / 2 - 120, 400
    a[ly:ly + 34, int(lx):int(lx) + 34] = stat[ly:ly + 34, int(lx):int(lx) + 34, None]
    draw_text(a, (lx + 48, ly + 17), "noise inside", F("Baloo2.ttf", 34, "Medium"), CREAM, anchor="lm", stroke=2)
    a[ly + 54:ly + 88, int(lx):int(lx) + 34] = np.array([236, 178, 96])
    draw_text(a, (lx + 48, ly + 71), "detail", F("Baloo2.ttf", 34, "Medium"), CREAM, anchor="lm", stroke=2)
    return img * (1 - fade) + a * fade


# ------------------------------------------------------------------ scene C: family photo
def lineup_layout():
    hmax = 430
    hs = [int(round(hmax * n / 256)) for n in SIZES]
    ws = [int(round(0.84 * h)) for h in hs]
    gap = 6
    vis = [0.86 * w for w in ws]
    total = sum(vis) + gap * 11
    x = (W - total) / 2
    cxs = []
    for v in vis:
        cxs.append(x + v / 2)
        x += v + gap
    return hs, cxs


HS_C, CX_C = lineup_layout()
BASE_C = 935


def scene_c(t):
    img = background().copy()
    fade = clamp((t - TC0) / 0.3)
    a = img.copy()
    for i in range(12):
        tp = T_POP[i]
        if t < tp:
            continue
        p = back_out(clamp((t - tp) / 0.28))
        h = HS_C[i]
        key = ("final", 256, 49) if i == 11 else ("x0", SIZES[i], BORN[i])
        sp = doll_sprite(h, i, key)
        if p < 0.999:
            sh = max(2, int(sp.shape[0] * p))
            sw = max(2, int(sp.shape[1] * p))
            sp = np.asarray(Image.fromarray(sp, "RGBA").resize((sw, sh), Image.BILINEAR))
        shadow(a, CX_C[i], BASE_C, h * 0.8 * min(1, p), 0.5)
        blend(a, sp, CX_C[i] - sp.shape[1] / 2, BASE_C - sp.shape[0], clamp(p * 2))
        draw_text(a, (CX_C[i], BASE_C + 34), f"{SIZES[i]}", F("Baloo2.ttf", 30, "Bold"), CREAM, anchor="mm",
                  stroke=2, alpha=clamp((t - tp) / 0.2))
    draw_text(a, (W / 2, 100), "Spectral Tracing", F("Cinzel.ttf", 96, "Bold"), CREAM, anchor="mm", stroke=4)
    draw_text(a, (W / 2, 190), "12 dolls, one per growth, each just a little bigger",
              F("Baloo2.ttf", 42, "Medium"), (240, 205, 150), anchor="mm")
    draw_text(a, (CX_C[0] - 30, BASE_C + 80), "latent side", F("Baloo2.ttf", 28, "Medium"), (230, 190, 140),
              anchor="lm", alpha=clamp((t - T_POP[3]) / 0.3))
    if t > T_SPEED:
        al = clamp((t - T_SPEED) / 0.2)
        sc = back_out(clamp((t - T_SPEED) / 0.35))
        fs = max(10, int(120 * sc))
        draw_text(a, (560, 330), f"{SPEEDUP:.1f}× faster", F("Baloo2.ttf", fs, "ExtraBold"), PURPLE, anchor="mm",
                  stroke=6, stroke_fill=(250, 240, 225), alpha=al)
        draw_text(a, (560, 425), f"{PROMPTS[IDX]['t_ours']:.1f} s vs {PROMPTS[IDX]['t_full']:.1f} s at full res",
                  F("Baloo2.ttf", 40, "Bold"), CREAM, anchor="mm", stroke=2, alpha=clamp((t - T_SPEED - 0.3) / 0.3))
    return img * (1 - fade) + a * fade


def frame(t):
    if t < TB0:
        img = scene_a(t)
    elif t < TB1:
        img = scene_b(t)
        if t < TB0 + 0.35:
            img = scene_a(min(t, TB0 - 1e-3)) * (1 - clamp((t - TB0) / 0.35)) + img * clamp((t - TB0) / 0.35)
    elif t < TC0:
        img = scene_b(t)
    else:
        img = scene_c(t)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ sound
def clack(pitch=1.0, vol=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n) * np.exp(-t / 0.012)
    # crude band-pass: difference of two smoothings
    k1, k2 = 3, 18
    b = np.convolve(noise, np.ones(k1) / k1, "same") - np.convolve(noise, np.ones(k2) / k2, "same")
    body = np.sin(2 * np.pi * 520 * pitch * t) * np.exp(-t / 0.035) + 0.6 * np.sin(2 * np.pi * 1210 * pitch * t) * \
        np.exp(-t / 0.02)
    y = 0.9 * b / (np.abs(b).max() + 1e-6) + 0.7 * body
    return vol * y / np.abs(y).max()


def tick(vol=0.08):
    t = np.arange(int(0.03 * SR)) / SR
    return vol * np.sin(2 * np.pi * 1800 * t) * np.exp(-t / 0.006)


def build_audio(path):
    tr = Track(DUR)
    # folk melody (plucked, tremolo pairs) at 132 bpm in D minor
    beat = 60 / 132
    mel = ["D5", "E5", "F5", "A5", "G5", "F5", "E5", "D5", "C5", "D5", "E5", "F5", "E5", "D5", "C#5", "A4"]
    bass = ["D3", "A2", "D3", "A2", "C3", "G2", "A2", "E2"]
    t0 = 0.3
    nb = int((DUR - 1.2 - t0) / beat)
    for b in range(nb):
        t = t0 + b * beat
        nm = mel[b % len(mel)]
        tr.add(pluck(note(nm), 0.5, vol=0.11, damp=0.994, seed=b), t, pan=0.25)
        tr.add(pluck(note(nm), 0.4, vol=0.06, damp=0.994, seed=b + 500), t + beat / 2, pan=0.25)
        if b % 2 == 0:
            tr.add(pluck(note(bass[(b // 2) % len(bass)]), 0.9, vol=0.12, damp=0.997, seed=b + 900), t, pan=-0.25)
    # final strum
    for i, nm in enumerate(["D3", "A3", "D4", "F4", "A4", "D5"]):
        tr.add(pluck(note(nm), 1.4, vol=0.13, damp=0.998, seed=2000 + i), T_SPEED + 0.02 * i)
    # step ticks during the opening count
    for s in range(38):
        tr.add(tick(0.05), T_TICK0 + s * (T_TICK1 - T_TICK0) / 37)
    # clacks at each landing; bigger doll -> lower clack
    for j, g in enumerate(G_T0):
        tr.add(clack(1.35 - 0.06 * j, 0.42, j), g + 0.62 * DURS[j])
    # scene B: static hiss follows the noise tokens on screen, thunks at the 2x jumps, clicks at our growths
    rng = np.random.default_rng(7)
    n = int((TB1 - TB_CLK0) * SR)
    ts = TB_CLK0 + np.arange(n) / SR
    ks = np.array([step_b(x) for x in ts[::480]]).repeat(480)[:n]
    lvl = np.array([noise_tokens(SCHED, k) + noise_tokens(SPEED3, k) for k in range(50)], float)
    lvl = lvl / lvl.max()
    hiss = rng.normal(0, 1, n) * 0.05 * lvl[ks]
    tr.add(hiss, TB_CLK0)
    tgrid = np.arange(TB_CLK0, TB_CLK1 + 0.5, 1 / 600)
    kgrid = np.array([step_b(x) for x in tgrid])
    for k in range(1, 50):
        tk = float(tgrid[np.argmax(kgrid >= k)])
        if SPEED3[k] != SPEED3[k - 1]:
            tr.add(clack(0.55, 0.55, 100 + k), tk, pan=0.5)
        if SCHED[k] != SCHED[k - 1]:
            tr.add(clack(1.4, 0.22, 200 + k), tk, pan=-0.5)
    # family photo pops
    for i, tp in enumerate(T_POP):
        tr.add(clack(1.6 - 0.07 * i, 0.3, 300 + i), tp)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
