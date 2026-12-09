"""Backdrop texture for the planet teaser (env anim): a dim nebula and a star field. Writes data/bg.png (3072 x 1728).
Usage: python make_bg.py
"""
import os

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 3072, 1728
rng = np.random.default_rng(35)


def cloud(scale, seed):
    """smooth random field in 0..1 (blurred noise at a few scales)."""
    r = np.random.default_rng(seed)
    acc = np.zeros((H, W))
    amp = 1.0
    for k in range(4):
        s = max(4, int(scale / 2 ** k))
        small = r.random((H // s + 2, W // s + 2))
        im = Image.fromarray((small * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        im = im.filter(ImageFilter.GaussianBlur(s * 0.6))
        acc += amp * np.asarray(im, float) / 255
        amp *= 0.5
    acc -= acc.min()
    return acc / acc.max()


yy, xx = np.mgrid[0:H, 0:W] / H
c1 = cloud(420, 1)
c2 = cloud(260, 2)
c3 = cloud(140, 3)
# two soft lanes of nebula: violet across the upper left, rose and teal low right
lane1 = np.exp(-((yy - 0.30 - 0.10 * np.sin(xx * 2.2)) / 0.28) ** 2)
lane2 = np.exp(-((yy - 0.78 + 0.08 * np.cos(xx * 1.7)) / 0.22) ** 2) * np.clip((xx - 0.5) / 0.9, 0, 1)
d1 = np.clip(c1 * 1.6 - 0.55, 0, 1) ** 1.6 * lane1
d2 = np.clip(c2 * 1.5 - 0.45, 0, 1) ** 1.5 * lane2
d3 = np.clip(c3 * 1.4 - 0.7, 0, 1) ** 2 * (lane1 + lane2)
img = np.zeros((H, W, 3))
img += d1[..., None] * np.array([0.30, 0.12, 0.42])
img += d2[..., None] * np.array([0.42, 0.13, 0.22])
img += d3[..., None] * np.array([0.10, 0.28, 0.34])
img += 0.012 * np.array([0.3, 0.35, 0.6])

# stars: many faint points, a few bright ones with soft halos
n = 2600
sx, sy = rng.uniform(0, W, n), rng.uniform(0, H, n)
mag = rng.pareto(2.2, n) * 0.08 + 0.03
col = np.array([[1.0, 0.86, 0.70], [0.85, 0.90, 1.0], [1.0, 0.95, 0.9], [1.0, 0.75, 0.55]])[rng.integers(0, 4, n)]
star = np.zeros((H, W, 3))
for x, y, m, c in zip(sx, sy, mag, col):
    rad = 1.2 + 2.2 * min(1.0, m)
    r0 = int(4 * rad) + 2
    x0, y0 = int(x), int(y)
    ys, xs = np.mgrid[max(0, y0 - r0):min(H, y0 + r0), max(0, x0 - r0):min(W, x0 + r0)]
    g = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * (0.55 * rad) ** 2))
    star[ys, xs] += min(1.0, m) * g[..., None] * c
img = img + star * 0.9
out = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
Image.fromarray(out).save(os.path.join(HERE, "data", "bg.png"))
Image.fromarray(out).resize((960, 540)).save(os.path.join(HERE, "scratch", "bg_small.png"))
print("wrote data/bg.png")
