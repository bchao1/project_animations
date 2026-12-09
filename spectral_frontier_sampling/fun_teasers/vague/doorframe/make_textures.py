"""Paper textures for the doorframe teaser (env anim). Writes data/tex/p<j>.png, one per entry of timeline.PAPERS.

Each paper is a square sheet of cream drawing paper. The real x0-hat of the climber (prompt 14) at that step (the last
one: the real final image) is laid on it like wax crayon: a white margin with a hand-drawn edge, wax grain that lets
a little paper show through, and paper fibres. The picture itself is never changed in shape or content.
Usage: python make_textures.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import x0, final  # noqa: E402
import timeline as TL  # noqa: E402

IDX = 14
OUT = os.path.join(HERE, "data", "tex")
PX = 1024
PAPER = np.array([246, 240, 226], float)


def smooth_noise(rng, n, cells):
    a = rng.normal(0, 1, (cells, cells))
    im = Image.fromarray(((a - a.min()) / (np.ptp(a) + 1e-9) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC)
    return np.asarray(im, float) / 255.0


def streaks(rng, n, angle, length=31):
    """wax-crayon grain: white noise smeared along one direction (made 1.5x larger, rotated, centre crop)."""
    from scipy.ndimage import convolve
    m = int(1.5 * n)
    a = convolve(rng.uniform(0, 1, (m, m)), np.ones((1, length)) / length, mode="wrap")
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)).rotate(angle, resample=Image.BILINEAR)
    o = (m - n) // 2
    arr = np.asarray(im, float)[o:o + n, o:o + n] / 255.0
    return (arr - arr.mean()) / (arr.std() + 1e-9)


def make(j):
    mark, step, _ = TL.PAPERS[j]
    rng = np.random.default_rng(100 + j)
    n = PX
    src = final(IDX, 1024) if step == "final" else x0(IDX, step, 1024)
    im = Image.fromarray(src)
    im = ImageEnhance.Color(im).enhance(1.12)
    im = ImageEnhance.Contrast(im).enhance(1.04)
    inner = int(0.88 * n)
    m0 = (n - inner) // 2
    img = np.asarray(im.resize((inner, inner), Image.LANCZOS), float)
    canvas = np.zeros((n, n, 3))
    canvas[m0:m0 + inner, m0:m0 + inner] = img
    # hand-drawn edge: the rectangle's border wobbles by about 1 % of the sheet
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    wob = (smooth_noise(rng, n, 9) - 0.5) * 0.024 * n
    wob2 = (smooth_noise(rng, n, 13) - 0.5) * 0.012 * n
    lo, hi = m0 + 2, m0 + inner - 2
    d = np.minimum.reduce([xx - lo + wob, hi - xx + wob.T, yy - lo + wob2, hi - yy + wob2.T])
    mask = np.clip(d / 3.0 + 0.5, 0, 1)
    # wax coverage: mostly covered, paper shows through in the streaks, more near the edge of the colouring
    g = 0.65 * streaks(rng, n, rng.uniform(25, 40)) + 0.35 * streaks(rng, n, rng.uniform(-60, -45), 15)
    edge = np.clip(d / (0.03 * n), 0, 1)
    cover = np.clip(0.90 + 0.10 * g - 0.12 * (1 - edge), 0, 1) * mask
    # paper: cream with fibres and a faint darker rim
    fib = rng.normal(0, 1, (n, n))
    fib = np.asarray(Image.fromarray(np.clip(128 + 40 * fib, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)),
                     float) / 255.0 - 0.5
    low = smooth_noise(rng, n, 5) - 0.5
    r = np.maximum(np.abs(xx / n - 0.5), np.abs(yy / n - 0.5)) * 2
    paper = PAPER[None, None] * (1 + 0.035 * fib[..., None] + 0.03 * low[..., None] - 0.05 * r[..., None] ** 6)
    wax = canvas * (1 + 0.06 * g[..., None]) * (1 + 0.02 * fib[..., None])
    out = paper * (1 - cover[..., None]) + wax * cover[..., None]
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(os.path.join(OUT, f"p{j:02d}.png"))
    return j


def tape():
    """masking tape strip with torn ends (RGBA)."""
    rng = np.random.default_rng(5)
    w, h = 512, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    tear = 10 + 8 * (smooth_noise(rng, max(w, h), 40)[:h, :w] - 0.5) + 6 * rng.uniform(0, 1, (h, 1))
    a = np.clip(np.minimum(xx - tear, (w - 1 - xx) - tear[:, ::-1]) / 2.0, 0, 1)
    fib = rng.normal(0, 1, (h, w))
    col = np.array([236, 222, 186], float)[None, None] * (1 + 0.03 * fib[..., None])
    rgba = np.concatenate([np.clip(col, 0, 255), (a * 215)[..., None]], 2).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(OUT, "tape.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tape()
    with ProcessPoolExecutor(8) as ex:
        for j in ex.map(make, range(len(TL.PAPERS))):
            print("paper", j, flush=True)
