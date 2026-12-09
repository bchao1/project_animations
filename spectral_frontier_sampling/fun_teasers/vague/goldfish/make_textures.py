"""PIL textures for the goldfish teaser (env anim): python make_textures.py -> data/tex/*.png

body_base.png   colour pattern of the body (red back, orange sides, cream belly, gill arc). u = angle around the body
                (0 = back, 0.5 = belly), image row 0 = nose, last row = tail end.
body_scales.png the same with fine overlapping scales; body_bump.png = scale height (grey).
fin_plain.png / fin_rays.png  RGBA, u = across the fin, row 0 = fin tip, last row = fin base. Rays are lines of
                constant u that split near the tip.
garden.png      the sunny garden seen through the window (blurred).
"""
import os

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "tex")
os.makedirs(OUT, exist_ok=True)


def smooth(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def body():
    H, W = 1024, 2048
    s = (np.arange(H)[:, None] + 0.5) / H              # 0 nose .. 1 tail
    u = (np.arange(W)[None, :] + 0.5) / W              # 0 back .. 0.5 belly .. 1 back
    c = np.cos(2 * np.pi * u)                          # 1 back, -1 belly
    back = np.array([196, 52, 16.0])
    side = np.array([246, 118, 22.0])
    gold = np.array([252, 170, 50.0])
    belly = np.array([252, 214, 150.0])
    w_back = smooth(c, 0.25, 0.95)[..., None]
    w_belly = smooth(-c, 0.15, 0.85)[..., None]
    col = side * (1 - w_back) + back * w_back
    col = col * (1 - w_belly) + belly * w_belly
    head = smooth(0.30 - s, 0.0, 0.18)[..., None] * (1 - w_back) * 0.6
    col = col * (1 - head) + gold * head
    # soft mottling so the base is not flat
    rng = np.random.default_rng(3)
    n = Image.fromarray((rng.uniform(0, 255, (64, 128))).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    n = (np.asarray(n, float) / 255 - 0.5)[..., None]
    col = col * (1 + 0.06 * n)
    # gill arc: curve on both sides at s about 0.27, bowed toward the tail at the mid side
    side_amt = np.abs(np.sin(2 * np.pi * u))
    gs = 0.25 + 0.05 * side_amt
    gill = np.exp(-((s - gs) / 0.006) ** 2) * smooth(side_amt, 0.2, 0.6)
    col = col * (1 - 0.35 * gill[..., None])
    base = np.clip(col, 0, 255)

    # scales: disc of radius rad at each (row, col) of an offset grid; the most anterior disc that covers a pixel is on
    # top (fish scales overlap toward the tail)
    NR, NC = 16, 34
    s0, s1 = 0.28, 0.99
    p = (s - s0) / (s1 - s0) * NR + 0 * u               # row coordinate
    q = u * NC + 0 * s
    rad = 0.78
    hgt = np.zeros((H, W))
    edge = np.zeros((H, W))
    done = np.zeros((H, W), bool)
    base_row = np.floor(p).astype(int)
    for dr in (-1, 0):
        r = base_row + dr
        off = 0.5 * (np.mod(r, 2))
        qq = q + off
        cq = np.floor(qq) + 0.5
        for dc in (-1, 0, 1):
            cc = cq + dc
            d = np.sqrt(((p - r) / 1.0) ** 2 + ((qq - cc) / 0.95) ** 2)
            inside = (d < rad) & (p - r > -0.05) & ~done
            hgt[inside] = (d[inside] / rad) ** 1.5
            edge[inside] = smooth(d[inside] / rad, 0.80, 1.0)
            done |= inside
    valid = (s > s0 - 0.01) & (s < s1)
    valid = valid & np.ones_like(u, bool)
    hgt[~valid] = 0.0
    edge[~valid] = 0.0
    fade = smooth(s, s0 - 0.02, s0 + 0.06) * (1 - smooth(s, 0.93, 0.995))
    fade = fade * np.ones_like(u)
    rim = smooth(hgt, 0.55, 0.85) * (1 - edge)         # bright rim just inside the free edge
    sc = base * (1 - 0.30 * edge[..., None] * fade[..., None]) + (255 - base) * 0.32 * (rim * fade)[..., None]
    sc = np.clip(sc, 0, 255)
    Image.fromarray(base.astype(np.uint8)).save(os.path.join(OUT, "body_base.png"))
    Image.fromarray(sc.astype(np.uint8)).save(os.path.join(OUT, "body_scales.png"))
    bump = np.clip(0.5 + 0.5 * (hgt - 0.6 * edge) * fade, 0, 1)
    Image.fromarray((bump * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)).save(
        os.path.join(OUT, "body_bump.png"))


def fins():
    H, W = 1024, 1024
    v = 1 - (np.arange(H)[:, None] + 0.5) / H          # 0 base .. 1 tip (row 0 = tip)
    u = (np.arange(W)[None, :] + 0.5) / W
    c_base = np.array([240, 104, 24.0])
    c_mid = np.array([250, 150, 66.0])
    c_tip = np.array([255, 226, 196.0])
    a = smooth(v, 0.0, 0.55)[..., None]
    b = smooth(v, 0.45, 1.0)[..., None]
    col = c_base * (1 - a) + c_mid * a
    col = col * (1 - b) + c_tip * b
    alpha = 0.92 - 0.42 * smooth(v, 0.2, 1.0)
    col = col * np.ones((H, W, 1))
    alpha = alpha * np.ones((H, W))
    plain = np.dstack([col, alpha * 255])
    Image.fromarray(np.clip(plain, 0, 255).astype(np.uint8), "RGBA").save(os.path.join(OUT, "fin_plain.png"))
    # rays: N lines, each splits in two above v = 0.6; slight waviness
    N = 26
    x = u * N + 0.08 * np.sin(v * 9.0)
    f = np.abs(x - np.round(x))
    ray = np.exp(-(f / 0.07) ** 2)
    x2 = u * N * 2 + 0.5
    f2 = np.abs(x2 - np.round(x2))
    ray2 = np.exp(-(f2 / 0.09) ** 2) * smooth(v, 0.55, 0.75)
    r = np.maximum(ray * (1 - 0.6 * smooth(v, 0.6, 0.8)), ray2 * 0.8)
    r = r * (1 - smooth(v, 0.93, 1.0))
    rays = col * (1 - 0.40 * r[..., None]) + np.array([180, 60, 10.0]) * 0.0
    rays = rays + (np.array([255, 245, 225.0]) - rays) * (0.25 * smooth(v, 0.7, 1.0) * (1 - r))[..., None]
    al = np.clip(alpha * (1 - 0.25 * smooth(v, 0.5, 1.0) * (1 - r)) + 0.15 * r, 0, 1)
    img = np.dstack([rays, al * 255])
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA").save(os.path.join(OUT, "fin_rays.png"))


def garden():
    H, W = 1024, 2048
    rng = np.random.default_rng(5)
    y = (np.arange(H)[:, None] + 0.5) / H
    sky_t = np.array([170, 205, 240.0])
    sky_h = np.array([250, 240, 220.0])
    img = sky_t * (1 - y[..., None] ** 0.7) + sky_h * y[..., None] ** 0.7
    img = img * np.ones((H, W, 1))
    im = Image.fromarray(img.astype(np.uint8))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(im, "RGBA")
    greens = [(70, 120, 50), (95, 150, 60), (130, 175, 70), (170, 200, 90), (60, 100, 45), (200, 215, 120)]
    for k in range(260):
        cx = rng.uniform(0, W)
        cy = rng.uniform(0.28, 1.05) * H
        r = rng.uniform(30, 130) * (0.6 + 0.6 * cy / H)
        g = greens[rng.integers(len(greens))]
        lit = rng.uniform(0, 1) < 0.3
        c = (min(255, g[0] + 60), min(255, g[1] + 50), min(255, g[2] + 20)) if lit else g
        dr.ellipse([cx - r, cy - r * 0.8, cx + r, cy + r * 0.8], fill=(*c, 210))
    # a few warm flowers / sunlit spots
    for k in range(60):
        cx, cy = rng.uniform(0, W), rng.uniform(0.6, 1.0) * H
        r = rng.uniform(6, 16)
        c = [(255, 220, 140), (255, 180, 170), (255, 250, 220)][rng.integers(3)]
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*c, 230))
    im = im.filter(ImageFilter.GaussianBlur(10))
    a = np.asarray(im, float)
    # sun glow upper left
    yy, xx = np.mgrid[0:H, 0:W]
    g = np.exp(-(((xx - 0.22 * W) / (0.25 * W)) ** 2 + ((yy - 0.08 * H) / (0.35 * H)) ** 2))
    a = a + (255 - a) * 0.75 * g[..., None]
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(OUT, "garden.png"))


if __name__ == "__main__":
    body()
    fins()
    garden()
    print("wrote", sorted(os.listdir(OUT)))
