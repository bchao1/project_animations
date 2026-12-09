"""Cup textures for the stacking-cups teaser (env anim). Writes data/tex/*.png.

Texture layout: WT x HT, u = angle around the cup (front at u = 0.5), row 0 = top centre of the closed end, last row =
the rim (v = arc fraction of the profile in timeline.profile, v = 1 at the top centre). The front design (face and a
round picture sticker) is drawn flat and projected onto the round cup from the front, like the dolls. The back gets
soft polka dots. The sticker holds the real x0-hat of the cup's step as a mosaic of (n/2)^2 tokens with a faint grid
(the biggest cup shows the real final image after the reveal, no grid).
Usage: python make_textures.py [--fast]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import x0, final, xt  # noqa: E402
import timeline as TL  # noqa: E402

OUT = os.path.join(HERE, "data", "tex")
HT, WT = 2048, 4096
HD = 1600                     # front design px per unit of cup height
XW = 0.72                     # front design half width (units)
WD = int(2 * XW * HD)
INK = (58, 40, 46)
WHITE = (253, 250, 244)

# sticker and face layout (units: cup height, z from the rim)
SC_Z, SC_R, SC_RIN = 0.37, 0.30, 0.268
EYE_Z, EYE_X, EYE_RX, EYE_RY = 0.800, 0.205, 0.047, 0.060
CHEEK_Z, CHEEK_X = 0.725, 0.36
MOUTH_Z = 0.758


PALETTE = [(232, 136, 204), (192, 128, 220), (150, 128, 226), (118, 146, 232), (104, 182, 232), (100, 204, 186),
           (124, 206, 132), (186, 220, 104), (244, 222, 104), (248, 192, 100), (246, 156, 104), (240, 122, 124)]


def body_color(k):
    """pastel rainbow: the biggest cup (11) is coral red, the smallest (0) pink-lilac (same list in scene.py)."""
    return PALETTE[k]


def tint(c, f):
    """f > 0 towards white, f < 0 towards black."""
    c = np.asarray(c, float)
    return tuple(int(v) for v in (c + (255 - c) * f if f > 0 else c * (1 + f)))


def P(x, z):
    """design units -> design pixels."""
    return (x / XW * 0.5 + 0.5) * WD, (1 - z) * HD


def ell(d, x, z, rx, rz, fill):
    cx, cy = P(x, z)
    d.ellipse([cx - rx * HD, cy - rz * HD, cx + rx * HD, cy + rz * HD], fill=fill)


def mosaic(img, n, px):
    t = n // 2
    a = Image.fromarray(img).resize((t, t), Image.BOX).resize((px, px), Image.NEAREST)
    a = np.asarray(a, float)
    c = px / t
    e = np.arange(px)
    m = ((e % c) < c * 0.05) | ((e % c) > c * 0.95)
    g = np.ones(px)
    g[m] = 0.86
    return (a * g[:, None, None] * g[None, :, None]).astype(np.uint8)


def front_design(k, pic, eyes="open"):
    body = body_color(k)
    im = Image.new("RGB", (WD, HD), body)
    d = ImageDraw.Draw(im)
    # sticker: soft shadow ring, white border, picture
    ell(d, 0.0, SC_Z - 0.006, SC_R + 0.012, SC_R + 0.012, tint(body, -0.10))
    ell(d, 0.0, SC_Z, SC_R, SC_R, WHITE)
    # face
    lw = max(2, int(0.013 * HD))
    for s in (-1, 1):
        ex, ez = s * EYE_X, EYE_Z
        cx, cy = P(ex, ez)
        if eyes == "open" or (eyes == "wink" and s == -1):
            ell(d, ex, ez, EYE_RX, EYE_RY, INK)
            ell(d, ex - 0.014, ez + 0.021, 0.017, 0.017, (255, 255, 255))
            ell(d, ex + 0.017, ez - 0.024, 0.007, 0.007, (255, 255, 255))
        elif eyes == "wink":                                # happy closed eye ^
            d.arc([cx - 0.048 * HD, cy - 0.020 * HD, cx + 0.048 * HD, cy + 0.060 * HD], 200, 340, fill=INK, width=lw)
        else:                                               # blink: closed lids
            d.arc([cx - 0.045 * HD, cy - 0.045 * HD, cx + 0.045 * HD, cy + 0.020 * HD], 20, 160, fill=INK, width=lw)
        ell(d, s * CHEEK_X, CHEEK_Z, 0.070, 0.044, (255, 150, 165))
    mx, my = P(0.0, MOUTH_Z)
    d.arc([mx - 0.048 * HD, my - 0.040 * HD, mx + 0.048 * HD, my + 0.022 * HD], 25, 155, fill=INK, width=lw)
    rgb = np.asarray(im).copy()
    # picture inside the sticker (circle crop of the square image)
    px = int(2 * SC_RIN * HD)
    p = np.asarray(Image.fromarray(pic).resize((px, px), Image.LANCZOS))
    yy, xx = np.mgrid[0:px, 0:px]
    rr = np.hypot(xx - px / 2 + 0.5, yy - px / 2 + 0.5) / (px / 2)
    ma = np.clip((1 - rr) * px / 3, 0, 1)[..., None]       # 1.5 px soft edge
    cx, cy = P(0.0, SC_Z)
    y0, x0_ = int(cy - px / 2), int(cx - px / 2)
    sub = rgb[y0:y0 + px, x0_:x0_ + px].astype(float)
    rgb[y0:y0 + px, x0_:x0_ + px] = (sub * (1 - ma) + p * ma).astype(np.uint8)
    return rgb


PROF = np.asarray([(f, r, z) for f, r, z in TL.profile(2000)])


def rows():
    """per texture row (top centre -> rim): radius, height, arc fraction."""
    v = 1 - (np.arange(HT) + 0.5) / HT
    r = np.interp(v, PROF[:, 0], PROF[:, 1])
    z = np.interp(v, PROF[:, 0], PROF[:, 2])
    return r, z, v


def back_design(k):
    body = body_color(k)
    im = Image.new("RGB", (WT, HT), body)
    d = ImageDraw.Draw(im)
    r, z, v = rows()
    L = 1.0 / HT                                            # arc length per row is uniform: total / HT
    # total arc length of the unit profile
    pf = TL.profile(400)
    tot = sum(np.hypot(pf[i + 1][1] - pf[i][1], pf[i + 1][2] - pf[i][2]) for i in range(len(pf) - 1))
    dot = tint(body, 0.55)
    for row_z, cnt, rad in ((0.20, 22, 0.034), (0.45, 22, 0.034), (0.70, 22, 0.034)):
        j = int(np.argmin(np.abs(z - row_z) + (v > 0.9)))   # row on the side wall at that height
        ry = rad / tot * HT                                 # dot radius in rows
        rx = rad / (2 * np.pi * r[j]) * WT                  # dot radius in columns
        off = 0.5 if row_z == 0.45 else 0.0
        for i in range(cnt):
            u = (i + off + 0.5) / cnt
            d.ellipse([u * WT - rx, j - ry, u * WT + rx, j + ry], fill=dot)
    return np.asarray(im)


def project(front, back, k):
    r, z, v = rows()
    u = (np.arange(WT) + 0.5) / WT
    phi = 2 * np.pi * (u - 0.5)
    x = r[:, None] * np.sin(phi)[None, :]
    col = np.clip(((x / XW) * 0.5 + 0.5) * WD, 0, WD - 1).astype(int)
    row = np.clip(((1 - z) * HD).astype(int), 0, HD - 1)
    f = front[row[:, None], col]
    w = np.clip((np.cos(phi) - 0.30) / 0.22, 0, 1)[None, :, None]
    out = f * w + back * (1 - w)
    # rim band (all the way round) and a lighter top
    body = np.asarray(body_color(k), float)
    band = (z < 0.055) & (v < 0.5)
    out[band] = np.asarray(tint(body_color(k), 0.35), float)
    line = (z >= 0.055) & (z < 0.068) & (v < 0.5)
    out[line] = body * 0.93
    top = v > 0.985
    out[top] = out[top] * 0.0 + np.asarray(tint(body_color(k), 0.12), float)
    return out.astype(np.uint8)


def picture(k, kind, step, mix=1.0):
    n = TL.SIZES[k]
    if kind == "final":
        return final(TL.IDX, 1024)
    img = x0(TL.IDX, step).astype(float)
    if mix < 1:
        noi = xt(0, px=img.shape[0]).astype(float)
        img = mix * img + (1 - mix) * noi
    return mosaic(img.astype(np.uint8), n, 1024)


_BACK = {}


def job(args):
    k, kind, step, mix, eyes, name = args
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return name
    t = project(front_design(k, picture(k, kind, step, mix), eyes), back_design(k), k)
    Image.fromarray(t).save(p + ".tmp.png")
    os.replace(p + ".tmp.png", p)
    return name


NOISE_MIX = [0.30, 0.44, 0.58, 0.72, 0.86]


def jobs_list():
    J = []
    for i, m in enumerate(NOISE_MIX):
        J.append((0, "x0", 0, m, "open", f"c00_n{i}.png"))
    for s in range(20):
        J.append((0, "x0", s, 1.0, "open", f"c00_s{s:02d}.png"))
    sb = TL.sticker_step0(TL.T_BLINK_A + 0.05)
    J.append((0, "x0", sb, 1.0, "blink", f"c00_s{sb:02d}_blink.png"))
    J.append((0, "x0", 19, 1.0, "wink", "c00_s19_wink.png"))
    for k in range(1, 12):
        J.append((k, "x0", TL.BORN[k], 1.0, "open", f"c{k:02d}_s{TL.BORN[k]:02d}.png"))
    J.append((11, "final", 49, 1.0, "open", "c11_final.png"))
    J.append((11, "final", 49, 1.0, "blink", "c11_final_blink.png"))
    return J


def main():
    os.makedirs(OUT, exist_ok=True)
    J = jobs_list()
    if "--fast" in sys.argv:
        J = [j for j in J if not (j[0] == 0 and j[5][4] == "s" and j[2] not in (0, 10, 19))]
    with ProcessPoolExecutor(16) as ex:
        for n in ex.map(job, J):
            print(n, flush=True)


if __name__ == "__main__":
    main()
