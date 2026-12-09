"""Paper textures for the lantern teaser (env anim). Writes data/tex/*.png.

Layout: 4096 x 2048, u = angle around the lantern (front at u = 0.5), row 0 = top ring (v = 1 in Blender).
The front (face + picture panel) is drawn flat and projected onto the round paper from the front; the back has the
same bands and hoop lines with painted blossoms. The panel shows the real x0-hat of the lantern's step as a mosaic of
(n/2)^2 tokens with thin lattice lines (the big lantern after the reveal shows the real final image, no lines).
The texture is the paper as it looks lit from inside: it is used as the emission colour.
Usage: python make_textures.py [--fast]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import x0, final, token_mosaic  # noqa: E402
import timeline as TL  # noqa: E402

OUT = os.path.join(HERE, "data", "tex")
HT, WT = 2048, 4096
HD = 2048
WD = int(2 * TL.RB * HD)

PAPER = np.array((255, 196, 120), float)
INK = (46, 24, 20)
BLUSH = (238, 120, 118)
BANDS = [(204, 52, 38), (44, 66, 132), (36, 108, 82), (132, 46, 92), (210, 146, 38)]
P0, P1 = 0.395, 0.845          # picture panel rows (fraction of the height)


def ell(d, cx, cy, rx, ry, fill):
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)


def washi(h, w, seed):
    """soft paper fibre noise around 1.0."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32)
    a = np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC))
    b = rng.normal(0, 1, (h // 2, w // 32)).astype(np.float32)        # long fibres along u
    b = np.asarray(Image.fromarray(b).resize((w, h), Image.BICUBIC))
    return 1 + 0.030 * a + 0.022 * b


def glow_rows(n):
    """vertical light falloff of a candle in the middle, and the hoop shadow lines (per row factor)."""
    y = (np.arange(n) + 0.5) / n
    g = 0.58 + 0.42 * np.sin(np.pi * y) ** 0.75
    rib = np.zeros(n)
    for k in range(1, TL.NRIB):
        rib = np.maximum(rib, np.exp(-0.5 * ((y - k / TL.NRIB) / 0.0021) ** 2))
    return g, rib


def bands(d, w, U, col):
    d.rectangle([0, 0, w, 0.072 * U], fill=col)
    d.rectangle([0, 0.072 * U, w, 0.080 * U], fill=INK)
    d.rectangle([0, 0.920 * U, w, 0.928 * U], fill=INK)
    d.rectangle([0, 0.928 * U, w, U], fill=col)


def blossom(d, cx, cy, r, col, sx=1.0):
    for a in range(5):
        ang = a * 2 * np.pi / 5 - np.pi / 2
        ell(d, cx + 0.58 * r * np.cos(ang) * sx, cy + 0.58 * r * np.sin(ang), 0.44 * r * sx, 0.44 * r, col)
    ell(d, cx, cy, 0.22 * r * sx, 0.22 * r, (250, 214, 120))


def finish(rgb, panel_mask, seed):
    """paper fibres, candle falloff and hoop lines (lighter over the picture)."""
    h, w = rgb.shape[:2]
    g, rib = glow_rows(h)
    a = 0.50 - 0.30 * panel_mask
    m = (1 - a * rib[:, None])[..., None] * g[:, None, None]
    out = rgb * m * washi(h, w, seed)[..., None]
    return np.clip(out, 0, 255)


def front_design(i, pic, eyes="happy"):
    """flat front view (HD x WD) of lantern i: bands, face and the picture panel (pic: px x px RGB)."""
    U = HD
    col = BANDS[i % len(BANDS)]
    im = Image.new("RGB", (WD, HD), tuple(int(c) for c in PAPER))
    d = ImageDraw.Draw(im)
    bands(d, WD, U, col)
    cx = WD / 2
    # face on the upper shoulder
    ey = 0.250 * U
    lw = max(2, int(0.013 * U))
    for s in (-1, 1):
        ex = cx + s * 0.088 * U
        closed = eyes == "happy" or (eyes == "wink" and s == 1)
        if closed:
            d.arc([ex - 0.034 * U, ey - 0.018 * U, ex + 0.034 * U, ey + 0.040 * U], 196, 344, fill=INK, width=lw)
        else:
            ell(d, ex, ey + 0.004 * U, 0.021 * U, 0.029 * U, INK)
            ell(d, ex - 0.007 * U, ey - 0.007 * U, 0.0075 * U, 0.0075 * U, (255, 255, 255))
            ell(d, ex + 0.008 * U, ey + 0.012 * U, 0.0035 * U, 0.0035 * U, (255, 255, 255))
    d.arc([cx - 0.026 * U, 0.272 * U, cx + 0.026 * U, 0.318 * U], 22, 158, fill=INK, width=max(2, int(0.008 * U)))
    rgb = np.asarray(im, float).copy()
    bl = Image.new("L", (WD, HD), 0)
    bd = ImageDraw.Draw(bl)
    for s in (-1, 1):
        ell(bd, cx + s * 0.150 * U, 0.300 * U, 0.036 * U, 0.021 * U, 200)
    bl = np.asarray(bl.filter(ImageFilter.GaussianBlur(0.006 * U)), float)[..., None] / 255
    rgb = rgb * (1 - bl) + np.array(BLUSH, float) * bl
    # picture panel: a soft print with a thin painted frame
    p0, p1 = P0 * U, P1 * U
    px = int(p1 - p0)
    y0, x0_ = int(p0), int(cx - px / 2)
    fr = Image.new("L", (WD, HD), 0)
    fd = ImageDraw.Draw(fr)
    m = 0.016 * U
    fd.rounded_rectangle([x0_ - m, y0 - m, x0_ + px + m, y0 + px + m], radius=0.04 * U, outline=255,
                         width=max(2, int(0.0065 * U)))
    fr = np.asarray(fr.filter(ImageFilter.GaussianBlur(1.2)), float)[..., None] / 255
    rgb = rgb * (1 - fr) + np.array(col, float) * fr
    b = np.asarray(Image.fromarray(pic).resize((px, px), Image.LANCZOS), float)
    b = 0.90 * b + 0.10 * PAPER                             # printed on paper: blacks lift a little
    mi = Image.new("L", (px, px), 0)
    ImageDraw.Draw(mi).rounded_rectangle([3, 3, px - 4, px - 4], radius=0.028 * U, fill=255)
    ma = np.asarray(mi.filter(ImageFilter.GaussianBlur(2.5)), float)[..., None] / 255
    sub = rgb[y0:y0 + px, x0_:x0_ + px]
    rgb[y0:y0 + px, x0_:x0_ + px] = sub * (1 - ma) + b * ma
    pm = np.zeros((HD, WD))
    pm[y0:y0 + px, x0_:x0_ + px] = ma[..., 0]
    return rgb, pm


def back_design(i):
    """(HT x WT) wrap-around paper: bands, hoops and blossoms on the sides and the back."""
    U = HT
    col = BANDS[i % len(BANDS)]
    im = Image.new("RGB", (WT, HT), tuple(int(c) for c in PAPER))
    d = ImageDraw.Draw(im)
    bands(d, WT, U, col)
    rng = np.random.default_rng(100 + i)
    pink = (236, 150, 150)
    for k in range(60):
        u = rng.uniform(0, 1)
        if abs(u - 0.5) < 0.26:                                # front zone: the front design shows
            continue
        y = rng.uniform(0.16, 0.84)
        r = rng.uniform(0.03, 0.065) * U
        rr = TL.prof(y, ribs=False)
        sx = (1 / HT) / (2 * np.pi * rr / WT)
        blossom(d, u * WT, y * U, r, pink if k % 3 else col, sx)
    return np.asarray(im, float)


def project(front, back):
    ys = (np.arange(HT) + 0.5) / HT
    rs = np.array([TL.prof(y, ribs=False) for y in ys])
    u = (np.arange(WT) + 0.5) / WT
    phi = 2 * np.pi * (u - 0.5)
    x = rs[:, None] * np.sin(phi)[None, :]
    col = np.clip(((x / (2 * TL.RB)) + 0.5) * WD, 0, WD - 1).astype(int)
    row = np.clip((ys * HD).astype(int), 0, HD - 1)
    w = np.clip((np.cos(phi) - 0.12) / 0.25, 0, 1)[None, :]
    f = front[row[:, None], col] if front.ndim == 3 else front[row[:, None], col]
    return f, w


def picture(i, step, kind):
    n = TL.SIZES[i]
    if kind == "final":
        return final(TL.IDX, 1536)
    return token_mosaic(x0(TL.IDX, step), n, 1024 if n < 200 else 1536, gap=0.07, bg=(120, 40, 30))


def job(args):
    i, step, kind, eyes, name = args
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return name
    fr, pm = front_design(i, picture(i, step, kind), eyes)
    f, w = project(fr, None)
    pmw, _ = project(pm, None)
    bk = back_design(i)
    rgb = f * w[..., None] + bk * (1 - w[..., None])
    rgb = finish(rgb, pmw * w, seed=i)
    Image.fromarray(rgb.astype(np.uint8)).save(p + ".tmp.png")
    os.replace(p + ".tmp.png", p)
    return name


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(0, s, "mosaic", "happy", f"l00_s{s:02d}.png") for s in range(27)]
    for i in range(1, TL.NL):
        jobs.append((i, TL.BORN[i], "mosaic", "happy", f"l{i:02d}_s{TL.BORN[i]:02d}.png"))
    for eyes in ("happy", "open", "wink"):
        jobs.append((TL.NL - 1, 49, "final", eyes, f"l10_final_{eyes}.png"))
    if "--fast" in sys.argv:
        jobs = [j for j in jobs if j[0] != 0 or j[1] in (0, 13, 26)]
    with ProcessPoolExecutor(24) as ex:
        for n in ex.map(job, jobs):
            print(n, flush=True)


if __name__ == "__main__":
    main()
