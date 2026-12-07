"""v4 textures: the same dolls, painted as a high-end lacquer miniature (env anim). Writes data/tex_v4/*.png (RGBA).

RGB = paint colour. A = gold-leaf mask (255 = gold leaf, rendered as metal under the clear coat; 0 = paint).
Same layout as v2/v3 (make_textures.py): 4096 x 2048, u = angle around the doll (front at u = 0.5), row 0 = top.
Same file names as v3, so scene_v4.py swaps them on the same times.

Look: deep lacquer colours (oxblood, black, midnight blue, emerald), fine gold filigree, painted roses, a painted
porcelain face (almond eyes with lashes and catchlights, soft blush, rosebud lips), and the belly picture as an oval
miniature in a gilt bead frame. Everything is drawn at 3x (front) or 2x (back) and scaled down, so edges are smooth.
Usage: python make_textures_v4.py [--fast]
"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import x0, final, token_mosaic  # noqa: E402
from timeline import SIZES, BORN  # noqa: E402
from make_textures import profile  # noqa: E402  (same doll shape as v2/v3)

IDX = 35
OUT = os.path.join(HERE, "data", "tex_v4")
HT, WT = 2048, 4096
HD = 2048
WD = int(0.84 * HD)
SSF, SSB = 3, 2                # supersampling of the front and the back drawings

GOLD = (236, 188, 98)
GOLD_D = (178, 128, 52)
INK = (34, 20, 16)
IVORY = (246, 234, 220)
OXBLOOD = (112, 14, 22)
BLACK = (17, 13, 12)
NAVY = (16, 30, 68)
EMERALD = (10, 60, 44)
# (body, scarf, rose kind) per colour index; the biggest doll (11 -> 5) is black with an oxblood scarf
COMBO = [(OXBLOOD, NAVY, "gold"), (NAVY, OXBLOOD, "red"), (EMERALD, OXBLOOD, "red"),
         (OXBLOOD, EMERALD, "gold"), (BLACK, EMERALD, "red"), (BLACK, OXBLOOD, "red")]
ROSE = {"red": ((168, 26, 36), (222, 84, 80), (92, 10, 18)),
        "cream": ((236, 214, 186), (253, 244, 230), (168, 132, 98)),
        "gold": ((226, 176, 86), (250, 220, 150), (160, 110, 40))}
LEAF = (34, 78, 52)
M0, M1 = 0.515, 0.935          # picture rows (fraction of doll height from the top), as in v3


class Painter:
    """draws on an RGB image and a gold mask at once (gold=True writes 255 in the mask, else 0)."""

    def __init__(self, w, h, fill):
        self.im = Image.new("RGB", (w, h), fill)
        self.mk = Image.new("L", (w, h), 0)
        self.d = ImageDraw.Draw(self.im)
        self.m = ImageDraw.Draw(self.mk)

    def _c(self, color, gold):
        return (GOLD if gold is True else color), (255 if gold else 0)

    def ell(self, cx, cy, rx, ry, color=None, gold=False):
        c, g = self._c(color, gold)
        box = [cx - rx, cy - ry, cx + rx, cy + ry]
        self.d.ellipse(box, fill=c)
        self.m.ellipse(box, fill=g)

    def poly(self, pts, color=None, gold=False):
        c, g = self._c(color, gold)
        self.d.polygon(pts, fill=c)
        self.m.polygon(pts, fill=g)

    def rect(self, x0_, y0, x1, y1, color=None, gold=False):
        c, g = self._c(color, gold)
        self.d.rectangle([x0_, y0, x1, y1], fill=c)
        self.m.rectangle([x0_, y0, x1, y1], fill=g)

    def line(self, pts, width, color=None, gold=False):
        c, g = self._c(color, gold)
        w = max(1, int(round(width)))
        self.d.line(pts, fill=c, width=w, joint="curve")
        self.m.line(pts, fill=g, width=w, joint="curve")
        r = w / 2
        for p in (pts[0], pts[-1]):
            self.d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=c)
            self.m.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=g)

    def taper(self, pts, w0, w1, color=None, gold=False):
        """stroke whose width goes from w0 to w1 (a brush stroke)."""
        n = len(pts)
        for k, p in enumerate(pts):
            r = 0.5 * (w0 + (w1 - w0) * k / max(1, n - 1))
            self.ell(p[0], p[1], r, r, color, gold)


# ------------------------------------------------------------------ motifs
def leaf(P, x, y, length, ang, width=0.36, color=None, gold=True, vein=True, sx=1.0):
    """pointed leaf from (x, y) toward angle ang (rad), lens shape."""
    pts_l, pts_r = [], []
    for k in range(17):
        s = k / 16
        half = width * length * 0.5 * math.sin(math.pi * s) ** 0.9
        px, py = s * length, half
        for sgn, pts in ((1, pts_l), (-1, pts_r)):
            qx = px * math.cos(ang) - sgn * py * math.sin(ang)
            qy = px * math.sin(ang) + sgn * py * math.cos(ang)
            pts.append((x + qx * sx, y + qy))
    P.poly(pts_l + pts_r[::-1], color, gold)
    if vein:
        P.line([(x, y), (x + 0.85 * length * math.cos(ang) * sx, y + 0.85 * length * math.sin(ang))],
               max(1, 0.06 * width * length), GOLD_D if gold else (18, 50, 32), GOLD_D if gold else False)


def rose(P, cx, cy, r, kind, sx=1.0):
    """folk-painted rose: an outer ring of cupped petals with light edges, an inner cup, a spiral heart."""
    base, light, dark = ROSE[kind]
    g = 1 if kind == "gold" else False
    P.ell(cx, cy, 1.02 * r * sx, 1.0 * r, dark, g)
    for k in range(5):
        a = k * 2 * math.pi / 5 - math.pi / 2 + 0.25
        ox, oy = math.cos(a), math.sin(a)
        P.ell(cx + 0.50 * r * ox * sx, cy + 0.50 * r * oy, 0.50 * r * sx, 0.47 * r, light, g)
        P.ell(cx + 0.44 * r * ox * sx, cy + 0.44 * r * oy, 0.47 * r * sx, 0.44 * r, base, g)
    P.ell(cx, cy + 0.04 * r, 0.56 * r * sx, 0.52 * r, dark, g)
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        ox, oy = math.cos(a), math.sin(a)
        P.ell(cx + 0.24 * r * ox * sx, cy + 0.24 * r * oy, 0.30 * r * sx, 0.28 * r, light, g)
        P.ell(cx + 0.20 * r * ox * sx, cy + 0.20 * r * oy, 0.28 * r * sx, 0.26 * r, base, g)
    pts = [(cx + (0.05 + 0.20 * u / 6.0) * r * math.cos(u + 2.0) * sx, cy + (0.05 + 0.20 * u / 6.0) * r * math.sin(u + 2.0))
           for u in np.linspace(0, 6.0, 40)]
    P.line(pts, 0.06 * r, light, g)
    P.ell(cx, cy, 0.06 * r * sx, 0.06 * r, dark, g)


def spray(P, cx, cy, r, kind, sx=1.0, leaves=((2.3, 1.0), (0.8, 1.0), (3.9, 0.8), (-0.6, 0.8))):
    """a rose with gold leaves behind it."""
    for a, s in leaves:
        leaf(P, cx, cy, 1.9 * r * s, a, width=0.46, sx=sx)
    rose(P, cx, cy, r, kind, sx)


def vine(P, x0_, x1, y, amp, period, width, sx_leaf=1.0, skip=None):
    """gold vine: a sine stroke with small leaves and curls (skip(x) -> True leaves a gap)."""
    xs = np.linspace(x0_, x1, max(8, int((x1 - x0_) / (period / 40))))
    seg = []
    for x in xs:
        if skip is not None and skip(x):
            if len(seg) > 1:
                P.line(seg, width, gold=True)
            seg = []
            continue
        seg.append((x, y + amp * math.sin(2 * math.pi * (x - x0_) / period)))
    if len(seg) > 1:
        P.line(seg, width, gold=True)
    k = 0
    x = x0_ + period / 4
    while x < x1:
        if skip is None or not skip(x):
            yy = y + amp * math.sin(2 * math.pi * (x - x0_) / period)
            up = 1 if k % 2 == 0 else -1
            leaf(P, x, yy, 2.4 * amp, -up * 1.1, width=0.42, sx=sx_leaf)
            P.ell(x + 0.8 * amp * sx_leaf, yy + up * 1.25 * amp, 0.22 * amp * sx_leaf, 0.22 * amp, gold=True)
        x += period / 2
        k += 1


def ditsy(P, x0_, x1, y0, y1, step, r, skip=None):
    """a fine scatter of four-dot gold flowers (brocade)."""
    j = 0
    y = y0 + step / 2
    while y < y1:
        x = x0_ + (step / 2 if j % 2 else 0) + step / 4
        while x < x1:
            if skip is None or not skip(x, y):
                for a in range(4):
                    P.ell(x + 1.6 * r * math.cos(a * math.pi / 2 + 0.785), y + 1.6 * r * math.sin(a * math.pi / 2 + 0.785),
                          r, r, gold=True)
            x += step
        y += step * 0.866
        j += 1


def bead_band(P, x0_, x1, ya, yb, dot_step, sx=1.0):
    """gold band with a thin dark line and engraved dots."""
    P.rect(x0_, ya, x1, yb, gold=True)
    h = yb - ya
    P.rect(x0_, ya + 0.46 * h, x1, ya + 0.54 * h, GOLD_D, gold=GOLD_D)
    x = x0_ + dot_step / 2
    while x < x1:
        P.ell(x, ya + 0.25 * h, 0.13 * h * sx, 0.13 * h, GOLD_D, gold=GOLD_D)
        P.ell(x, ya + 0.75 * h, 0.13 * h * sx, 0.13 * h, GOLD_D, gold=GOLD_D)
        x += dot_step


# ------------------------------------------------------------------ face (numpy, on the supersampled canvas)
def paint_face(rgb, mk, U, cx, wink):
    fy, frx, fry = 0.215 * U, 0.170 * U, 0.150 * U
    x0_, x1 = int(cx - frx - 4), int(cx + frx + 4)
    y0, y1 = int(fy - fry - 4), int(fy + fry + 4)
    Y, X = np.mgrid[y0:y1, x0_:x1].astype(np.float32)
    dx, dy = (X - cx) / frx, (Y - fy) / fry
    rr = np.sqrt(dx ** 2 + dy ** 2)
    inside = rr <= 1.0
    sub = rgb[y0:y1, x0_:x1].astype(np.float32)
    msub = mk[y0:y1, x0_:x1]

    def put(mask, color, alpha=1.0):
        a = (mask.astype(np.float32) * alpha)[..., None]
        sub[:] = sub * (1 - a) + np.asarray(color, np.float32) * a

    # porcelain: ivory, a soft warm shade toward the edge, a faint highlight on the forehead
    shade = 1 - 0.13 * np.clip(rr, 0, 1) ** 3.0
    face = np.asarray(IVORY, np.float32)[None, None, :] * shade[..., None]
    face = face * np.array([1.0, 0.985, 0.97], np.float32) ** (np.clip(rr, 0, 1)[..., None] * 3)
    sub[inside] = face[inside]
    msub[inside] = 0
    # blush (soft gaussian)
    for s in (-1, 1):
        g = np.exp(-(((X - (cx + s * 0.098 * U)) / (0.034 * U)) ** 2 + ((Y - 0.258 * U) / (0.024 * U)) ** 2))
        put(inside & (g > 0.01), (226, 120, 118), 0.42 * g)
    # hair: centre part, sweeping down to the temples, fine strands and a sheen
    px, py = cx, 0.072 * U
    hairline = 0.110 * U + 0.072 * U * np.sin(0.5 * np.pi * np.clip(np.abs(X - cx) / (0.165 * U), 0, 1)) ** 0.8
    hair = inside & (Y < hairline)
    ang = np.arctan2(Y - py, X - px)
    strands = 0.82 + 0.10 * np.sin(260 * ang) + 0.06 * np.sin(97 * ang + 1.3)
    sheen = 1 + 0.35 * np.exp(-((np.hypot(X - px, Y - py) - 0.075 * U) / (0.012 * U)) ** 2)
    hc = np.asarray((74, 40, 22), np.float32)[None, None, :] * (strands * sheen)[..., None]
    sub[hair] = hc[hair]
    edge = inside & (np.abs(Y - hairline) < 0.0022 * U) & (Y < 0.21 * U)
    put(edge, (44, 22, 12), 0.8)
    part = hair & (np.abs(X - cx) < 0.0016 * U) & (Y < 0.12 * U)
    put(part, (40, 20, 10), 0.9)

    # eyes
    for s in (-1, 1):
        ex, ey = cx + s * 0.062 * U, 0.214 * U
        w, hu, hl = 0.027 * U, 0.017 * U, 0.010 * U
        u = (X - ex) / w
        inner = np.clip(1 - u ** 2, 0, None)
        tilt = -s * 0.10 * (X - ex)                           # outer corners lift a little
        top = ey - hu * inner ** 0.75 + tilt * 0.0
        bot = ey + hl * inner ** 0.9
        if wink and s == 1:
            # closed, happy eye: a curved lid line with three lashes down and out
            arc_y = ey + 0.002 * U - 0.012 * U * inner ** 0.8
            lid = (np.abs(u) <= 1.05) & (np.abs(Y - arc_y) < 0.0034 * U * (0.4 + 0.6 * inner))
            put(lid, INK, 1.0)
            continue
        alm = (np.abs(u) < 1) & (Y > top) & (Y < bot)
        put(alm, (250, 247, 241), 1.0)
        put(alm & (Y < top + 0.004 * U), (205, 190, 180), 0.6)      # the lid's shadow on the eye white
        ix, iy, ir = ex + s * 0.001 * U, ey + 0.0015 * U, 0.0128 * U
        d_i = np.hypot(X - ix, Y - iy) / ir
        iris = alm & (d_i < 1)
        col = np.stack([88 - 40 * d_i, 60 - 28 * d_i, 40 - 18 * d_i], -1)
        sub[iris] = col[iris]
        put(alm & (d_i >= 0.86) & (d_i < 1.0), (30, 18, 12), 0.75)    # limbal ring
        put(alm & (d_i < 0.44), (14, 9, 8), 1.0)                      # pupil
        put(np.hypot(X - (ix - 0.0045 * U), Y - (iy - 0.0050 * U)) < 0.0036 * U, (255, 255, 252), 0.95)
        put(np.hypot(X - (ix + 0.0040 * U), Y - (iy + 0.0035 * U)) < 0.0015 * U, (255, 255, 252), 0.8)
        # upper lid line, thicker toward the outer corner, with a small flick
        thick = 0.0022 * U + 0.0026 * U * np.clip(s * u, 0, 1)
        lidl = (np.abs(u) < 1.02) & (np.abs(Y - top) < thick)
        put(lidl, INK, 1.0)
        put((np.abs(u) < 0.95) & (np.abs(Y - bot) < 0.0011 * U), (150, 104, 92), 0.7)
        # lashes on the outer half
        for k, uu in enumerate((0.35, 0.58, 0.80, 0.98)):
            lx0 = ex + s * uu * w
            ly0 = ey - hu * max(0.0, 1 - uu ** 2) ** 0.75
            L = (0.009 + 0.003 * k) * U
            a = -math.pi / 2 + s * (0.30 + 0.20 * k)
            t_ = np.linspace(0, 1, 40)
            for tt in t_:
                qx = lx0 + L * tt * math.cos(a) + s * 0.30 * L * tt ** 2
                qy = ly0 + L * tt * math.sin(a) + 0.15 * L * tt ** 2
                put(np.hypot(X - qx, Y - qy) < 0.0016 * U * (1 - 0.7 * tt), INK, 1.0)
    # brows: thin tapered arcs
    for s in (-1, 1):
        bx, by = cx + s * 0.064 * U, 0.180 * U
        for tt in np.linspace(-1, 1, 40):
            qx = bx + s * tt * 0.030 * U
            qy = by - 0.0075 * U * (1 - tt ** 2) + 0.002 * U * tt * 0
            put(np.hypot(X - qx, Y - qy) < 0.0026 * U * (1 - 0.55 * (tt + 1) / 2), (92, 56, 36), 0.85)
    # nose: two soft dots and a faint shade
    for s in (-1, 1):
        put(np.hypot(X - (cx + s * 0.0075 * U), Y - 0.254 * U) < 0.0024 * U, (196, 140, 122), 0.7)
    g = np.exp(-(((X - cx - 0.006 * U) / (0.006 * U)) ** 2 + ((Y - 0.240 * U) / (0.014 * U)) ** 2))
    put(inside, (214, 180, 160), 0.25 * g)
    # rosebud lips
    lx, ly, lw = cx, 0.294 * U, 0.023 * U
    u = (X - lx) / lw
    inl = np.clip(1 - u ** 2, 0, None)
    bow = 0.0095 * U * inl ** 0.6 * (1 - 0.35 * np.exp(-(u / 0.22) ** 2))
    upper = (np.abs(u) < 1) & (Y > ly - bow) & (Y <= ly)
    lower = (np.abs(u) < 0.92) & (Y > ly) & (Y < ly + 0.0115 * U * np.clip(1 - (u / 0.92) ** 2, 0, None) ** 0.7)
    put(upper, (166, 30, 44), 1.0)
    put(lower, (192, 46, 60), 1.0)
    put(lower & (np.hypot((X - lx) / (0.009 * U), (Y - ly - 0.0045 * U) / (0.0028 * U)) < 1), (236, 128, 128), 0.75)
    put((np.abs(u) < 0.95) & (np.abs(Y - ly) < 0.0010 * U), (100, 16, 26), 0.9)
    rgb[y0:y1, x0_:x1] = np.clip(sub, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ front and back
def rgba_down(rgb, mk, size):
    """scale RGB and mask separately (PIL premultiplies alpha when it resizes RGBA, which would erase the paint)."""
    a = np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))
    m = np.asarray(Image.fromarray(mk).resize(size, Image.LANCZOS))
    return np.dstack([a, m])


def front_design(ci, belly, wink=False):
    """front view (HD x WD RGB, gold mask) at supersampling SSF, then scaled down."""
    U = HD * SSF
    W = int(WD * SSF)
    body, scarf, rk = COMBO[ci % len(COMBO)]
    P = Painter(W, U, body)
    cx = W / 2
    P.rect(0, 0, W, 0.40 * U, scarf)
    fy, frx, fry = 0.215 * U, 0.170 * U, 0.150 * U

    def off_face(x, y, pad=0.035):
        return ((x - cx) / (frx + pad * U)) ** 2 + ((y - fy) / (fry + pad * U)) ** 2 < 1
    ditsy(P, 0, W, 0.0, 0.37 * U, 0.034 * U, 0.0023 * U, skip=lambda x, y: off_face(x, y, 0.045))
    # gold lace around the face: scallops and dots
    P.ell(cx, fy, frx + 0.013 * U, fry + 0.013 * U, gold=True)          # a thin gold rim, then lace beads
    P.ell(cx, fy, frx + 0.007 * U, fry + 0.007 * U, GOLD_D, gold=GOLD_D)
    for k in range(84):
        a = k * 2 * math.pi / 84
        P.ell(cx + (frx + 0.021 * U) * math.cos(a), fy + (fry + 0.021 * U) * math.sin(a), 0.0055 * U, 0.0055 * U,
              gold=True)
    for k in range(42):
        a = (k + 0.5) * 2 * math.pi / 42
        P.ell(cx + (frx + 0.034 * U) * math.cos(a), fy + (fry + 0.034 * U) * math.sin(a), 0.0030 * U, 0.0030 * U,
              gold=True)
    # scarf corners: small sprays at the temples
    for s in (-1, 1):
        spray(P, cx + s * 0.225 * U, 0.315 * U, 0.030 * U, rk,
              leaves=((math.pi / 2 - s * 0.9, 1.0), (math.pi / 2 + s * 1.9, 0.9), (-math.pi / 2 + s * 0.4, 0.7)))
    bead_band(P, 0, W, 0.383 * U, 0.405 * U, 0.030 * U)
    P.rect(0, 0.476 * U, W, 0.484 * U, gold=True)              # the seam line
    # a brooch under the chin
    spray(P, cx, 0.438 * U, 0.026 * U, rk, leaves=((2.6, 1.0), (0.55, 1.0)))
    P.ell(cx, 0.438 * U, 0.008 * U, 0.008 * U, gold=True)
    # the picture: oval miniature in a gilt frame
    my = 0.5 * (M0 + M1) * U
    ry = 0.5 * (M1 - M0) * U
    rx = 0.86 * ry
    P.ell(cx, my, rx + 0.040 * U, ry + 0.040 * U, gold=True)
    P.ell(cx, my, rx + 0.030 * U, ry + 0.030 * U, GOLD_D, gold=GOLD_D)
    P.ell(cx, my, rx + 0.024 * U, ry + 0.024 * U, gold=True)
    for k in range(72):                                       # bead ring
        a = k * 2 * math.pi / 72
        P.ell(cx + (rx + 0.050 * U) * math.cos(a), my + (ry + 0.050 * U) * math.sin(a), 0.0055 * U, 0.0055 * U,
              gold=True)
    P.ell(cx, my, rx + 0.006 * U, ry + 0.006 * U, INK)
    # crest leaves above and below the oval, rose sprays at its sides
    for sgn in (-1, 1):
        yc = my + sgn * (ry + 0.062 * U)
        for a, s in ((math.pi + 0.35, 1.0), (-0.35, 1.0), (math.pi + 0.95, 0.7), (-0.95, 0.7)):
            leaf(P, cx, yc, 0.045 * U * s, a if sgn < 0 else -a)
        P.ell(cx, yc, 0.010 * U, 0.010 * U, gold=True)
    for sx in (-1, 1):
        for yy, rr in ((0.60, 0.040), (0.86, 0.036)):
            xx = cx + sx * (rx + 0.085 * U)
            spray(P, xx, yy * U, rr * U, rk, leaves=((-math.pi / 2 - sx * 0.5, 1.0), (math.pi / 2 + sx * 0.6, 1.0),
                                                       (math.pi / 2 - sx * 1.6, 0.8), (-math.pi / 2 + sx * 1.9, 0.8)))
    bead_band(P, 0, W, 0.962 * U, 0.986 * U, 0.030 * U)
    rgb = np.asarray(P.im).copy()
    mk = np.asarray(P.mk).copy()
    paint_face(rgb, mk, U, cx, wink)
    # picture: fit the square image to the oval's height, crop the sides, soft inner shadow at the frame
    ph = int(2 * ry)
    b = np.asarray(Image.fromarray(belly).resize((ph, ph), Image.LANCZOS), np.float32)
    Y, X = np.mgrid[0:ph, 0:ph].astype(np.float32)
    e = np.sqrt(((X - ph / 2) / rx) ** 2 + ((Y - ph / 2) / ry) ** 2)
    a = np.clip((1 - e) * ry / 1.5, 0, 1)[..., None]
    inner = 1 - 0.35 * np.clip((e - 0.90) / 0.10, 0, 1) ** 1.5
    b = b * inner[..., None]
    y0, x0_ = int(my - ph / 2), int(cx - ph / 2)
    sub = rgb[y0:y0 + ph, x0_:x0_ + ph].astype(np.float32)
    rgb[y0:y0 + ph, x0_:x0_ + ph] = (sub * (1 - a) + b * a).astype(np.uint8)
    mk[y0:y0 + ph, x0_:x0_ + ph] = (mk[y0:y0 + ph, x0_:x0_ + ph] * (1 - a[..., 0])).astype(np.uint8)
    return rgba_down(rgb, mk, (WD, HD))


def back_design(ci):
    """(HT x WT RGBA) wrap-around: same scarf, bands and colours, a rose bouquet at the back, gold vines."""
    U = HT * SSB
    W = WT * SSB
    body, scarf, rk = COMBO[ci % len(COMBO)]
    P = Painter(W, U, body)
    P.rect(0, 0, W, 0.40 * U, scarf)
    ys, rs = profile(HT)

    def sxat(y):                                              # px-x per px-y on the surface at row y
        r = float(np.interp(y, ys, rs))
        return (1 / U) / (2 * math.pi * max(r, 0.05) / W)
    ditsy(P, 0, W, 0.0, 0.37 * U, 0.034 * U, 0.0023 * U)
    bead_band(P, 0, W, 0.383 * U, 0.405 * U, 0.030 * U * sxat(0.39), sx=sxat(0.39))
    P.rect(0, 0.476 * U, W, 0.484 * U, gold=True)
    bead_band(P, 0, W, 0.962 * U, 0.986 * U, 0.030 * U * sxat(0.97), sx=sxat(0.97))
    # gold vines around the body, a bouquet at the back (u = 0 and u = 1)
    sv = sxat(0.56)
    vine(P, 0, W, 0.545 * U, 0.016 * U, 0.16 * U * sv * 2.2, 0.0045 * U, sx_leaf=sv)
    sv = sxat(0.90)
    vine(P, 0, W, 0.915 * U, 0.014 * U, 0.14 * U * sv * 2.2, 0.0040 * U, sx_leaf=sv)
    for xb in (0, W):
        s7 = sxat(0.72)
        spray(P, xb, 0.72 * U, 0.060 * U, rk, s7, leaves=((2.4, 1.0), (0.7, 1.0), (4.0, 0.9), (-0.7, 0.9), (1.57, 0.8)))
        for dx, dy, rr in ((-0.10, -0.07, 0.036), (0.10, -0.06, 0.034), (-0.09, 0.08, 0.032), (0.095, 0.085, 0.030)):
            spray(P, xb + dx * U * s7, (0.72 + dy) * U, rr * U, rk, s7,
                  leaves=((math.atan2(dy, dx), 1.0), (math.atan2(dy, dx) + 2.4, 0.8)))
    for k in range(4):                                        # sprays at the sides of the body
        xb = (k + 0.5) / 4 * W
        if abs(xb / W - 0.5) < 0.2:
            continue
        s7 = sxat(0.72)
        spray(P, xb, 0.73 * U, 0.042 * U, rk, s7, leaves=((2.0, 1.0), (1.0, 1.0), (4.4, 0.8), (-1.3, 0.8)))
    for k in range(8):                                        # small sprays on the scarf
        xb = (k + 0.5) / 8 * W
        if abs(xb / W - 0.5) < 0.18:
            continue
        s2 = sxat(0.17)
        spray(P, xb, 0.17 * U, 0.024 * U, rk, s2, leaves=((2.3, 1.0), (0.8, 1.0)))
    return rgba_down(np.asarray(P.im), np.asarray(P.mk), (WT, HT))


def project(front, back):
    """front-projected design + back pattern -> texture (HT x WT x 4)."""
    ys, rs = profile(HT)
    u = (np.arange(WT) + 0.5) / WT
    phi = 2 * np.pi * (u - 0.5)
    x = rs[:, None] * np.sin(phi)[None, :]
    col = np.clip(((x / 0.84) + 0.5) * WD, 0, WD - 1).astype(int)
    row = np.clip((ys * HD).astype(int), 0, HD - 1)
    f = front[row[:, None], col].astype(np.float32)
    w = np.clip((np.cos(phi) - 0.12) / 0.25, 0, 1)[None, :, None]
    return (f * w + back.astype(np.float32) * (1 - w)).astype(np.uint8)


def belly_img(i, step, kind="mosaic"):
    n = SIZES[i]
    if kind == "final":
        return final(IDX, 1024)
    return token_mosaic(x0(IDX, step), n, 1024 if n < 200 else 1536, gap=0.07, bg=(28, 20, 16))


def job(args):
    i, step, kind, wink, name = args
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return name
    t = project(front_design(i, belly_img(i, step, kind), wink), back_design(i))
    Image.fromarray(t, "RGBA").save(p + ".tmp.png")
    os.replace(p + ".tmp.png", p)
    return name


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for s in range(38):
        jobs.append((0, s, "mosaic", False, f"d00_s{s:02d}.png"))
    for i in range(1, 12):
        jobs.append((i, BORN[i], "mosaic", False, f"d{i:02d}_s{BORN[i]:02d}.png"))
    jobs.append((11, 49, "mosaic", False, "d11_s49.png"))
    jobs.append((11, 49, "final", False, "d11_final.png"))
    jobs.append((11, 49, "final", True, "d11_final_wink.png"))
    if "--fast" in sys.argv:
        jobs = [j for j in jobs if (j[0] == 0 and j[1] in (0, 20, 37)) or j[0] == 11]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "24"))) as ex:
        for n in ex.map(job, jobs):
            print(n, flush=True)


if __name__ == "__main__":
    main()
