"""Textures and the doll profile for the v2 3D teaser (env anim). Writes data/tex/*.png and data/plan.json.

Texture layout: 4096 x 2048, u = angle around the doll (front at u = 0.5), row 0 = top of the doll (v = 1 in Blender).
The front design is drawn flat (like the v1 sprite, no shading) and projected onto the round body from the front; the
back gets the same bands and colours with a flower pattern. The belly medallion holds the real x0-hat of the doll's step
as a tile mosaic of (n/2)^2 tokens with gold grout (the final doll shows the real final image, no grout).
Usage: python make_textures.py [--fast]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import x0, final, token_mosaic  # noqa: E402
from timeline import SIZES, BORN  # noqa: E402

IDX = 35
OUT = os.path.join(HERE, "data", "tex")
HT, WT = 2048, 4096           # texture rows (doll height) and columns (angle)
HD = 2048                     # front design height
WD = int(0.84 * HD)

CREAM = (246, 231, 207)
GOLD = (226, 170, 52)
GOLD_D = (150, 98, 22)
INK = (43, 27, 23)
RED = (198, 40, 40)
HAIR = (92, 52, 28)
BODY = [(198, 40, 40), (34, 110, 80), (31, 78, 156), (224, 150, 30), (142, 27, 27), (214, 96, 34)]
SCARF = [(224, 150, 30), (198, 40, 40), (226, 170, 52), (142, 27, 27), (31, 78, 156), (34, 110, 80)]
M0, M1 = 0.515, 0.935         # medallion rows (fraction of doll height from the top)


def profile_raw(y):
    """half-width in doll heights at height y in [0, 1] from the top (v1 shape)."""
    y = np.asarray(y, float)
    hd = np.clip(1 - ((y - 0.205) / 0.205) ** 2, 0, None)
    head = 0.265 * np.sqrt(hd)
    d = np.clip(np.abs((y - 0.66) / 0.40), 0, 1)
    body = 0.40 * (1 - d ** 2.4) ** (1 / 2.4)
    body = np.where(y < 0.26, 0, body)
    return np.maximum(head, body)


def profile(n=HT):
    """smoothed profile at n rows (neck rounded, top of the head exact)."""
    ys = (np.arange(n) + 0.5) / n
    r = profile_raw(ys)
    k = max(1, int(0.022 * n))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    ker /= ker.sum()
    rs = np.convolve(np.pad(r, 3 * k, mode="edge"), ker, mode="valid")
    top = ys < 0.2
    rs[top] = r[top]
    return ys, rs


def ell(d, cx, cy, rx, ry, fill):
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)


def flower(d, cx, cy, r, petal, center, sx=1.0):
    for a in range(5):
        ang = a * 2 * np.pi / 5 - np.pi / 2
        ell(d, cx + 0.62 * r * np.cos(ang) * sx, cy + 0.62 * r * np.sin(ang), 0.42 * r * sx, 0.42 * r, petal)
    ell(d, cx, cy, 0.34 * r * sx, 0.34 * r, center)


def bands(d, w, U, scale_x=1.0):
    """horizontal bands shared by the front and the back (U = doll height in px)."""
    d.rectangle([0, 0.385 * U, w, 0.405 * U], fill=GOLD)
    d.rectangle([0, 0.474 * U, w, 0.486 * U], fill=GOLD_D)
    d.rectangle([0, 0.965 * U, w, 0.985 * U], fill=GOLD)


def front_design(ci, belly, wink=False):
    """flat front view (HD x WD RGB) of doll colour ci with the belly image (px x px RGB array) in the medallion."""
    U = HD
    body, scarf = BODY[ci % len(BODY)], SCARF[ci % len(SCARF)]
    im = Image.new("RGB", (WD, HD), body)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, WD, 0.40 * U], fill=scarf)
    bands(d, WD, U)
    cx = WD / 2
    for k in range(-8, 9):
        ell(d, cx + k * 0.052 * U, 0.395 * U, 0.008 * U, 0.008 * U, CREAM)
    for k in range(-12, 13):
        ell(d, cx + k * 0.04 * U, 0.975 * U, 0.006 * U, 0.006 * U, RED)
    # scarf flowers around the face
    for sx in (-1, 1):
        flower(d, cx + sx * 0.205 * U, 0.30 * U, 0.035 * U, CREAM, GOLD)
    # face
    ell(d, cx, 0.215 * U, 0.170 * U, 0.150 * U, CREAM)
    d.chord([cx - 0.17 * U, 0.065 * U, cx + 0.17 * U, 0.26 * U], 180, 360, fill=HAIR)
    d.chord([cx - 0.17 * U, 0.115 * U, cx + 0.17 * U, 0.20 * U], 0, 180, fill=CREAM)
    d.line([cx, 0.07 * U, cx, 0.16 * U], fill=(60, 32, 16), width=max(1, int(0.006 * U)))
    lw = max(2, int(0.006 * U))
    for s in (-1, 1):
        ex, ey = cx + s * 0.062 * U, 0.215 * U
        if wink and s == 1:
            d.arc([ex - 0.022 * U, ey - 0.016 * U, ex + 0.022 * U, ey + 0.016 * U], 200, 340, fill=INK, width=lw)
        else:
            ell(d, ex, ey, 0.016 * U, 0.021 * U, INK)
            ell(d, ex - 0.005 * U, ey - 0.006 * U, 0.0055 * U, 0.0055 * U, (255, 255, 255))
        d.arc([ex - 0.024 * U, 0.172 * U, ex + 0.024 * U, 0.20 * U], 200, 340, fill=INK, width=max(1, int(0.004 * U)))
        ell(d, cx + s * 0.098 * U, 0.262 * U, 0.030 * U, 0.024 * U, (236, 130, 128))
    ell(d, cx, 0.298 * U, 0.022 * U, 0.012 * U, (190, 30, 40))
    ell(d, cx, 0.293 * U, 0.016 * U, 0.004 * U, (230, 80, 80))
    flower(d, cx, 0.43 * U, 0.04 * U, CREAM, GOLD)
    # apron + medallion frame
    m0, m1 = M0 * U, M1 * U
    ms = m1 - m0
    d.rounded_rectangle([cx - ms / 2 - 0.035 * U, m0 - 0.03 * U, cx + ms / 2 + 0.035 * U, m1 + 0.03 * U],
                        radius=0.06 * U, fill=CREAM)
    d.rounded_rectangle([cx - ms / 2 - 0.018 * U, m0 - 0.014 * U, cx + ms / 2 + 0.018 * U, m1 + 0.014 * U],
                        radius=0.045 * U, fill=GOLD)
    for sx in (-1, 1):
        for fy in (0.50, 0.95):
            flower(d, cx + sx * (ms / 2 + 0.03 * U), fy * U, 0.05 * U, (250, 240, 220), RED if ci % 2 else GOLD_D)
    rgb = np.asarray(im).copy()
    px = int(ms)
    b = np.asarray(Image.fromarray(belly).resize((px, px), Image.LANCZOS))
    mi = Image.new("L", (px, px), 0)
    ImageDraw.Draw(mi).rounded_rectangle([0, 0, px - 1, px - 1], radius=0.035 * U, fill=255)
    ma = np.asarray(mi, float)[..., None] / 255
    y0, x0_ = int(m0), int(cx - px / 2)
    sub = rgb[y0:y0 + px, x0_:x0_ + px].astype(float)
    rgb[y0:y0 + px, x0_:x0_ + px] = (sub * (1 - ma) + b * ma).astype(np.uint8)
    return rgb


def back_design(ci):
    """(HT x WT RGB) wrap-around pattern: same bands, flowers around the body and the scarf."""
    U = HT
    body, scarf = BODY[ci % len(BODY)], SCARF[ci % len(SCARF)]
    im = Image.new("RGB", (WT, HT), body)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, WT, 0.40 * U], fill=scarf)
    bands(d, WT, U)
    ys, rs = profile(HT)
    for k in range(64):                                   # dots on the gold bands
        x = (k + 0.5) / 64 * WT
        ell(d, x, 0.395 * U, 0.008 * U * 0.82, 0.008 * U, CREAM)
    for k in range(96):
        ell(d, (k + 0.5) / 96 * WT, 0.975 * U, 0.006 * U * 0.8, 0.006 * U, RED)
    for row_y, cnt, rr in ((0.62, 14, 0.045), (0.80, 16, 0.04)):
        r = float(np.interp(row_y, ys, rs))
        sx = (1 / HT) / (2 * np.pi * r / WT)                 # px-x per px-y on the surface
        for k in range(cnt):
            if abs((k + 0.5 * (row_y > 0.7) + 0.25) / cnt - 0.5) < 0.3:      # front zone: the front design shows
                continue
            flower(d, (k + 0.5 * (row_y > 0.7) + 0.25) / cnt * WT, row_y * U, rr * U, (250, 240, 220),
                   GOLD if k % 2 else CREAM, sx)
    r = float(np.interp(0.15, ys, rs))
    sx = (1 / HT) / (2 * np.pi * r / WT)
    for k in range(10):
        if abs((k + 0.5) / 10 - 0.5) < 0.3:
            continue
        flower(d, (k + 0.5) / 10 * WT, 0.15 * U, 0.03 * U, CREAM, GOLD_D, sx)
    return np.asarray(im)


def project(front, back):
    """front-projected design + back pattern -> texture (HT x WT)."""
    ys, rs = profile(HT)
    u = (np.arange(WT) + 0.5) / WT
    phi = 2 * np.pi * (u - 0.5)
    x = rs[:, None] * np.sin(phi)[None, :]                         # in doll heights
    col = np.clip(((x / 0.84) + 0.5) * WD, 0, WD - 1).astype(int)
    row = np.clip((ys * HD).astype(int), 0, HD - 1)
    f = front[row[:, None], col]
    w = np.clip((np.cos(phi) - 0.12) / 0.25, 0, 1)[None, :, None]
    return (f * w + back * (1 - w)).astype(np.uint8)


def belly_img(i, step, kind="mosaic"):
    n = SIZES[i]
    if kind == "final":
        return final(IDX, 1024)
    return token_mosaic(x0(IDX, step), n, 1024 if n < 200 else 1536, gap=0.10, bg=GOLD_D)


def job(args):
    i, step, kind, wink, name = args
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return name
    t = project(front_design(i, belly_img(i, step, kind), wink), back_design(i))
    Image.fromarray(t).save(p + ".tmp.png")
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
        jobs = [j for j in jobs if j[0] != 0 or j[1] in (0, 20, 37)]
    with ProcessPoolExecutor(24) as ex:
        for n in ex.map(job, jobs):
            print(n, flush=True)
    ys, rs = profile(512)
    json.dump({"ys": ys.tolist(), "rs": rs.tolist(), "split": 0.48, "sizes": SIZES, "born": BORN},
              open(os.path.join(HERE, "data", "plan.json"), "w"))


if __name__ == "__main__":
    main()
