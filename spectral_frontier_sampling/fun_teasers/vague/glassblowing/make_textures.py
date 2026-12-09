"""Cane-work pattern textures for the glassblowing teaser (env anim). Writes data/tex/p_sXX.png (steps 0..49) and
data/tex/p_final.png, RGBA (RGB = thread colour, A = thread cover; Blender reads them channel-packed).

Layout: 2048 x 1024, u (columns) = angle around the piece, rows = position along the piece from the pipe end (row 0)
to the tip. The full pattern has three scales, all in a slow spiral:
  coarse: 6 broad tinted bands (colours of the astronaut final image: dune orange, sky blue, sun gold, dusk blue),
  medium: 24 white and gold threads, fine: 96 thin white threads twisted the other way (a net, like reticello).
Step k keeps only detail up to the real spectral frontier of step k: a Gaussian low-pass in the Fourier domain with
cutoff fc = max(1, 2.6 * frontier(35)[k]) cycles per turn. Step 0 (frontier 0) is a plain average; step 37 (frontier
29) shows the 24 threads soft; steps 45..49 (frontier 116..128) are sharp.
Usage: python make_textures.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import frontier, final  # noqa: E402
from timeline import IDX  # noqa: E402

OUT = os.path.join(HERE, "data", "tex")
WT, HT = 2048, 1024
ASPECT = 0.55               # length of the piece along its axis / its circumference (for the low-pass in v)
FC_PER_RING = 2.6


def palette():
    """four band colours picked from the real final image (dune, sky, sun, dusk), as 0..1 sRGB."""
    im = final(IDX, 256).astype(float) / 255
    dune = im[180:250, 120:240].reshape(-1, 3).mean(0)
    sky = im[5:40, 60:200].reshape(-1, 3).mean(0)
    sun = np.array([1.0, 0.78, 0.36])
    dusk = im[0:12, 0:256].reshape(-1, 3).mean(0) * 0.85
    cols = np.stack([dune, sky, sun, dusk])
    # glass colours are clear and saturated: push away from grey a little
    g = cols.mean(1, keepdims=True)
    return np.clip(g + 1.35 * (cols - g), 0, 1)


def full_pattern():
    u = (np.arange(WT) + 0.5) / WT
    v = (np.arange(HT) + 0.5) / HT
    U, V = np.meshgrid(u, v)
    pal = palette()
    rgb = np.zeros((HT, WT, 3))
    a = np.zeros((HT, WT))

    def over(col, cov):
        nonlocal rgb, a
        cov = np.clip(cov, 0, 1)
        rgb = rgb * (1 - cov[..., None]) + np.asarray(col)[None, None] * cov[..., None]
        a = a + (1 - a) * cov

    def stripes(n, phase, width, soft=0.6):
        """cover of n stripes around the turn, each `width` of its spacing wide, edges `soft` texels wide."""
        x = (n * phase) % 1.0
        d = np.abs(x - 0.5) * WT / n                    # distance from stripe centre in texels
        return np.clip((width * WT / n / 2 - d) / soft + 0.5, 0, 1)

    # coarse: 6 broad bands, slow right-hand spiral
    ph = U + 0.18 * V
    k = np.floor(6 * ph).astype(int) % 6
    band_cols = [pal[0], pal[1], pal[2], pal[0], pal[3], pal[2]]
    for j in range(6):
        m = (k == j).astype(float)
        over(band_cols[j], 0.42 * m)
    # medium: 24 threads, alternating white and gold, same spiral
    ph2 = U + 0.18 * V + 0.5 / 24
    x = (24 * ph2) % 2.0
    white = stripes(24, ph2, 0.20) * (x < 1)
    gold = stripes(24, ph2, 0.20) * (x >= 1)
    over((0.97, 0.96, 0.92), 0.92 * white)
    over((1.0, 0.80, 0.38), 0.88 * gold)
    # fine: 96 thin white threads, left-hand spiral (net)
    ph3 = U - 0.42 * V
    over((0.98, 0.98, 0.96), 0.80 * stripes(96, ph3, 0.22))
    return rgb, a


def lowpass(rgb, a, fc):
    """Gaussian low-pass in cycles per turn (u periodic, v mirrored); premultiplied so colours do not bleed dark."""
    if fc >= 1e3:
        return rgb, a
    pre = np.concatenate([rgb * a[..., None], a[..., None]], 2)
    pre = np.concatenate([pre, pre[::-1]], 0)            # mirror in v -> periodic
    fu = np.fft.fftfreq(WT, 1.0 / WT)                     # cycles per turn
    fv = np.fft.fftfreq(2 * HT, 1.0 / (2 * HT)) / (2 * ASPECT)   # cycles per turn-length along v
    H = np.exp(-0.5 * (fu[None] ** 2 + fv[:, None] ** 2) / fc ** 2)
    out = np.real(np.fft.ifft2(np.fft.fft2(pre, axes=(0, 1)) * H[..., None], axes=(0, 1)))[:HT]
    al = np.clip(out[..., 3], 0, 1)
    col = np.clip(out[..., :3] / np.maximum(al[..., None], 1e-3), 0, 1)
    return col, al


def save(path, rgb, a):
    img = np.concatenate([rgb, a[..., None]], 2)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(path)


def one(step):
    rgb, a = full_pattern()
    fr = int(frontier(IDX)[step])
    fc = max(1.0, FC_PER_RING * fr)
    c, al = lowpass(rgb, a, fc)
    save(os.path.join(OUT, f"p_s{step:02d}.png"), c, al)
    return step, fr, fc


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rgb, a = full_pattern()
    save(os.path.join(OUT, "p_final.png"), rgb, a)
    with ProcessPoolExecutor(8) as ex:
        for s, fr, fc in ex.map(one, range(50)):
            print(f"step {s:2d} frontier {fr:3d} fc {fc:6.1f}")
