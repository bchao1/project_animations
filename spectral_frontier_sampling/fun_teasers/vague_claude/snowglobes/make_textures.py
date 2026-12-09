"""Textures for the snowglobes teaser (env anim). Writes data/tex/*.png.

- pic_kKK_sSS.png: backdrop card of globe k = the real x0-hat of the mountain lake (idx 50) at step SS, RGBA with
  soft edges (the bottom melts into snow white). pic_k14_final.png = the real final image.
- window.png: the painted night window behind the sill (pre-blurred, used as an emission plane): cold blue night,
  frost in the corners, a few far warm windows, the window bars.
Usage: python make_textures.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE) + "/..")
sys.path.insert(0, HERE)
from common import x0, final  # noqa: E402
import timeline as TL  # noqa: E402

IDX = 50
OUT = os.path.join(HERE, "data", "tex")
PX = 1024


def card(img):
    """square RGB uint8 -> RGBA card with feathered sides/top and a bottom that fades into snow."""
    im = np.asarray(Image.fromarray(img).resize((PX, PX), Image.LANCZOS), float)
    y, x = np.mgrid[0:PX, 0:PX] / (PX - 1)
    side = np.clip(np.minimum(x, 1 - x) / 0.035, 0, 1)
    top = np.clip(y / 0.035, 0, 1)
    a = (side * top) ** 0.8
    snow = np.clip((y - 0.90) / 0.10, 0, 1)[..., None] ** 1.5           # bottom 10 % turns to snow
    im = im * (1 - snow) + np.array([232, 238, 248]) * snow
    out = np.concatenate([im, 255 * a[..., None]], -1)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGBA")


def job(args):
    name, kind, step = args
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return name
    img = final(IDX, PX) if kind == "final" else x0(IDX, step)
    card(img).save(p + ".tmp.png")
    os.replace(p + ".tmp.png", p)
    return name


def window():
    """night window, 2400 x 1350 (16:9), heavily blurred: it sits far behind the subject."""
    W, H = 2400, 1350
    y, x = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    top = np.array([0.020, 0.040, 0.105])
    bot = np.array([0.070, 0.120, 0.240])
    sky = top[None, None] * (1 - y[..., None]) ** 1.2 + bot[None, None] * y[..., None] ** 1.2
    # a soft moonlit glow up right, and the snow field outside a bit lighter at the bottom
    g = np.exp(-(((x - 0.72) / 0.30) ** 2 + ((y - 0.30) / 0.30) ** 2))
    sky += g[..., None] * np.array([0.06, 0.10, 0.20])
    field = np.clip((y - 0.62) / 0.3, 0, 1) ** 1.5
    sky += field[..., None] * np.array([0.05, 0.08, 0.14])
    im = Image.fromarray((np.clip(sky, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(5)
    # far houses: dark roof shapes with warm windows near the snow line
    for k in range(9):
        cx = rng.uniform(0.05, 0.95) * W
        cy = rng.uniform(0.60, 0.70) * H
        w = rng.uniform(40, 80)
        d.rectangle([cx - w, cy - 0.2 * w, cx + w, cy + 1.2 * w], fill=(16, 24, 48))
        d.polygon([(cx - 1.2 * w, cy - 0.2 * w), (cx, cy - 0.9 * w), (cx + 1.2 * w, cy - 0.2 * w)], fill=(60, 74, 110))
        for _ in range(rng.integers(1, 3)):
            wx, wy = cx + rng.uniform(-0.6, 0.6) * w, cy + rng.uniform(0.0, 0.8) * w
            c = (255, int(rng.uniform(150, 190)), int(rng.uniform(70, 110)))
            d.rectangle([wx - 11, wy - 10, wx + 11, wy + 10], fill=c)
    # dark pine silhouettes
    for k in range(26):
        cx = rng.uniform(0, 1) * W
        base = rng.uniform(0.64, 0.72) * H
        h = rng.uniform(90, 220)
        d.polygon([(cx, base - h), (cx - 0.33 * h, base), (cx + 0.33 * h, base)], fill=(10, 16, 34))
    im = im.filter(ImageFilter.GaussianBlur(34))
    a = np.asarray(im, float) / 255
    # window bars (blurred dark), frost in the corners
    bars = Image.new("L", (W, H), 0)
    db = ImageDraw.Draw(bars)
    db.rectangle([0.205 * W, 0, 0.235 * W, H], fill=255)
    db.rectangle([0.835 * W, 0, 0.865 * W, H], fill=255)
    db.rectangle([0, 0.115 * H, W, 0.15 * H], fill=255)
    bars = np.asarray(bars.filter(ImageFilter.GaussianBlur(30)), float)[..., None] / 255
    a = a * (1 - 0.88 * bars) + bars * np.array([0.045, 0.030, 0.028]) * 0.88
    fr = np.zeros((H, W))
    for cx, cy, r in ((0, 1, 0.55), (1, 1, 0.5), (0, 0, 0.35), (1, 0, 0.32)):
        fr = np.maximum(fr, np.exp(-(((x - cx) * 1.78) ** 2 + (y - cy) ** 2) / r ** 2 * 2.2))
    a = a + fr[..., None] * np.array([0.12, 0.16, 0.22])
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(os.path.join(OUT, "window.png"))


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(f"pic_k00_s{s:02d}.png", "x0", s) for s in range(29)]
    for k in range(1, TL.NG):
        jobs.append((f"pic_k{k:02d}_s{TL.BORN[k]:02d}.png", "x0", TL.BORN[k]))
    for s in (47, 48, 49):
        jobs.append((f"pic_k14_s{s:02d}.png", "x0", s))
    jobs.append(("pic_k14_final.png", "final", 49))
    with ProcessPoolExecutor(16) as ex:
        for n in ex.map(job, jobs):
            print(n, flush=True)
    window()
    print("window.png")


if __name__ == "__main__":
    main()
