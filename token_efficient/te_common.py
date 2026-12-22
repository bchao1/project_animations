"""Shared engine for the token-efficient generation teaser (10 styles, 1536x1024, 8 s).

Frames are composited in numpy and piped to ffmpeg (see render.py). Not manim: the brief fixes pixel sizes
(Arial 56 / 28 px), diagonal 10 px dividers and video panels clipped to slanted polygons, which are exact and
cheap here and awkward in manim.

Brief (Brian, 2026-12-16):
  title        Arial Bold 56 px, cardinal red #8C1515, on an off-white #F8F8F4 header
  paper labels Arial Regular 28 px, white #FFFFFF, soft dark shadow, at the bottom of each panel
  dividers     diagonal, 10 px wide, off-white #F8F8F4
  size         1536 x 1024 (3:2)
Font: fonts/Arial*.ttf when present, else Liberation Sans (same glyph widths as Arial).
"""
import glob
import json
import math
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

# ---------------------------------------------------------------- brief constants (full-res pixels)
W0, H0 = 1536, 1024
HEADER_H = 128
TITLE = "Token-Efficient Generation"
TITLE_PX, LABEL_PX = 56, 28
DIVIDER_PX = 10
CARDINAL = np.array([0x8C, 0x15, 0x15], np.float32) / 255
OFFWHITE = np.array([0xF8, 0xF8, 0xF4], np.float32) / 255
WHITE = np.array([1, 1, 1], np.float32)
DARK_BG = np.array([0x10, 0x11, 0x14], np.float32) / 255
DUR = 8.0

# Papers in play order. Label text is exact (copied into storyboard.md).
PAPERS = [
    dict(key="fov", label="Foveated Diffusion"),
    dict(key="lot", label="Level-of-Token Diffusion"),
    dict(key="spd", label="Spectral Progressive Diffusion"),
    dict(key="st", label="Spectral Tracing"),
]
KEYS = [p["key"] for p in PAPERS]
LABELS = {p["key"]: p["label"] for p in PAPERS}


def font_path(bold):
    names = ["Arial Bold.ttf", "arialbd.ttf", "Arial-Bold.ttf"] if bold else ["Arial.ttf", "arial.ttf"]
    for n in names:
        p = os.path.join(ROOT, "fonts", n)
        if os.path.exists(p):
            return p
    return os.path.join(ROOT, "fonts", "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf")


# ---------------------------------------------------------------- easing
def clamp01(x):
    return max(0.0, min(1.0, x))


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def ease_io(x):
    x = clamp01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def lerp(a, b, u):
    return a + (b - a) * u


def ramp(t, t0, t1, f=smooth):
    return f((t - t0) / max(1e-6, t1 - t0))


# ---------------------------------------------------------------- render context
class R:
    """Render context: scale s (1.0 = 1536x1024), canvas as float32 RGB."""

    def __init__(self, scale=1.0):
        self.s = scale
        self.W, self.H = int(round(W0 * scale)), int(round(H0 * scale))
        self.HH = HEADER_H * scale
        self.canvas = np.zeros((self.H, self.W, 3), np.float32)

    def px(self, v):
        return v * self.s

    def clear(self, color=OFFWHITE):
        self.canvas[:] = color

    def out(self):
        return (np.clip(self.canvas, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- text sprites
@lru_cache(maxsize=256)
def text_sprite(text, size, bold, color, shadow, scale):
    """Premultiplied RGBA sprite (P, A) as float32 arrays. color: hex string. shadow: soft dark drop shadow."""
    fs = max(6, int(round(size * scale)))
    font = ImageFont.truetype(font_path(bold), fs)
    lines = text.split("\n")
    asc, desc = font.getmetrics()
    lh = int(round(fs * 1.18))
    pad = int(round(18 * scale))
    tw = max(int(math.ceil(font.getlength(l))) for l in lines)
    w, h = tw + 2 * pad, lh * (len(lines) - 1) + asc + desc + 2 * pad
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for i, l in enumerate(lines):
        d.text((pad, pad + i * lh), l, font=font, fill=255)
    a_t = np.asarray(m, np.float32) / 255
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
    if shadow:
        sh = m.filter(ImageFilter.GaussianBlur(radius=5 * scale))
        a_s = np.asarray(sh, np.float32) / 255
        a_s = np.roll(a_s, int(round(2 * scale)), axis=0) * 0.85
        a_s = np.clip(a_s * 1.6, 0, 0.85)
        A = a_t + a_s * (1 - a_t)
    else:
        A = a_t
    P = a_t[..., None] * rgb
    return P, A, pad, asc


def text_size(text, size, bold, scale):
    fs = max(6, int(round(size * scale)))
    font = ImageFont.truetype(font_path(bold), fs)
    return max(font.getlength(l) for l in text.split("\n")), fs


def blit(r, sprite, x, y, alpha=1.0):
    """Blit sprite so the text origin (top-left of first line box) lands at (x, y)."""
    if alpha <= 0.003:
        return
    P, A, pad, _ = sprite
    x0, y0 = int(round(x)) - pad, int(round(y)) - pad
    h, w = A.shape
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(r.W, x0 + w), min(r.H, y0 + h)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    a = A[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, None] * alpha
    p = P[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] * alpha
    reg = r.canvas[cy0:cy1, cx0:cx1]
    reg *= (1 - a)
    reg += p


def draw_header(r, title_alpha=1.0, title_dx=0.0, centered=False, height=None, title=TITLE):
    hh = int(round(r.HH if height is None else height * r.s))
    if hh > 0:
        r.canvas[:hh] = OFFWHITE
    sp = text_sprite(title, TITLE_PX, True, "#8C1515", False, r.s)
    tw, fs = text_size(title, TITLE_PX, True, r.s)
    _, _, _, asc = sp
    x = (r.W - tw) / 2 if centered else r.px(64)
    # vertical: centre the cap height in the header (cap height of Arial ~0.716 em)
    cap = 0.716 * fs
    y = (r.HH - cap) / 2 - (asc - cap)
    blit(r, sp, x + r.px(title_dx), y, title_alpha)


def label_lines(text, maxw, r):
    """Wrap the label to two lines if it does not fit maxw (px at current scale)."""
    w, _ = text_size(text, LABEL_PX, False, r.s)
    if w <= maxw or " " not in text:
        return text
    words = text.split(" ")
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        m = max(text_size(a, LABEL_PX, False, r.s)[0], text_size(b, LABEL_PX, False, r.s)[0])
        if best is None or m < best[0]:
            best = (m, a + "\n" + b)
    return best[1]


def draw_label(r, text, x, y_bottom, alpha=1.0, maxw=None, align="left"):
    """Paper label: Arial 28 px white with soft shadow. y_bottom = baseline area bottom (px, current scale)."""
    if maxw is not None:
        text = label_lines(text, maxw, r)
    sp = text_sprite(text, LABEL_PX, False, "#FFFFFF", True, r.s)
    tw, fs = text_size(text, LABEL_PX, False, r.s)
    n = text.count("\n") + 1
    lh = int(round(fs * 1.18))
    h = lh * (n - 1) + fs
    if align == "center":
        x = x - tw / 2
    elif align == "right":
        x = x - tw
    blit(r, sp, x, y_bottom - h, alpha)
    return tw, h


# ---------------------------------------------------------------- geometry: convex polygons with analytic AA
def clip_poly(poly, a, b, c):
    """Sutherland-Hodgman: keep the part with a*x + b*y + c >= 0."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if fp >= 0:
            out.append(p)
        if (fp >= 0) != (fq >= 0):
            u = fp / (fp - fq)
            out.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])))
    return out


def edges_of(poly):
    """Half-planes (a, b, c), normalised, inside >= 0, for a polygon given in screen coords (clockwise on screen)."""
    hs = []
    n = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    sgn = 1 if area > 0 else -1
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        a, b = -(y1 - y0) * sgn, (x1 - x0) * sgn
        L = math.hypot(a, b)
        if L < 1e-9:
            continue
        a, b = a / L, b / L
        hs.append((a, b, -(a * x0 + b * y0)))
    return hs


def poly_mask(poly, x0, y0, x1, y1):
    """AA coverage of a convex polygon over the pixel box [x0,x1) x [y0,y1)."""
    ys = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
    xs = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5
    m = np.ones((y1 - y0, x1 - x0), np.float32)
    for a, b, c in edges_of(poly):
        m *= np.clip(a * xs + b * ys + c + 0.5, 0, 1)
    return m


def shrink_line(p, q, d):
    """Offset the segment p->q by d along its left normal (screen coords)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy)
    nx, ny = dy / L, -dx / L
    return (p[0] + nx * d, p[1] + ny * d), (q[0] + nx * d, q[1] + ny * d)


def slanted_columns(r, xs_top, xs_bot, y0=None, y1=None, gap=DIVIDER_PX):
    """Column polygons between boundary lines from (xs_top[i], y0) to (xs_bot[i], y1).
    xs_top/xs_bot include the outer edges. Interior boundaries leave a gap (off-white divider) of `gap` px
    measured perpendicular to the divider."""
    y0 = r.HH if y0 is None else y0
    y1 = r.H if y1 is None else y1
    g = gap * r.s / 2
    n = len(xs_top) - 1
    polys = []
    for i in range(n):
        lt, lb = (xs_top[i], y0), (xs_bot[i], y1)
        rt, rb = (xs_top[i + 1], y0), (xs_bot[i + 1], y1)
        if i > 0:
            lt, lb = _offset_x(lt, lb, +g)
        if i < n - 1:
            rt, rb = _offset_x(rt, rb, -g)
        polys.append([lt, rt, rb, lb])
    return polys


def _offset_x(p, q, d):
    """Move the line p-q horizontally so its perpendicular distance changes by d (d>0 moves right)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy)
    sx = d * L / abs(dy) if abs(dy) > 1e-6 else d
    return (p[0] + sx, p[1]), (q[0] + sx, q[1])


def poly_x_range(poly, y):
    """Horizontal extent of the polygon at height y (None if outside)."""
    xs = []
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 - y) * (y1 - y) <= 0 and y0 != y1:
            xs.append(x0 + (y - y0) / (y1 - y0) * (x1 - x0))
    if len(xs) < 2:
        return None
    return min(xs), max(xs)


def bbox(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def fill_poly(r, poly, color, alpha=1.0):
    x0, y0, x1, y1 = bbox(poly)
    X0, Y0, X1, Y1 = max(0, int(x0)), max(0, int(y0)), min(r.W, int(math.ceil(x1))), min(r.H, int(math.ceil(y1)))
    if X1 <= X0 or Y1 <= Y0:
        return
    m = poly_mask(poly, X0, Y0, X1, Y1)[..., None] * alpha
    reg = r.canvas[Y0:Y1, X0:X1]
    reg *= (1 - m)
    reg += m * color


def divider_band(r, p, q, width=DIVIDER_PX, color=OFFWHITE, alpha=1.0):
    """Draw a straight band (off-white divider) of `width` px centred on the line p-q (extended to the canvas)."""
    w = width * r.s / 2
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    ext = 3 * max(r.W, r.H)
    P0 = (p[0] - ux * ext, p[1] - uy * ext)
    P1 = (q[0] + ux * ext, q[1] + uy * ext)
    a, b = shrink_line(P0, P1, w), shrink_line(P0, P1, -w)
    poly = [a[0], a[1], b[1], b[0]]
    rect = [(0, 0), (r.W, 0), (r.W, r.H), (0, r.H)]
    for hp in edges_of(poly):
        rect = clip_poly(rect, *hp)
        if len(rect) < 3:
            return
    fill_poly(r, rect, color, alpha)


# ---------------------------------------------------------------- image helpers
def cover(img, w, h, fx=0.5, fy=0.5, zoom=1.0):
    """Crop-and-resize img (HxWx3 uint8/float) to cover w x h around focus (fx, fy) in [0,1]."""
    H, W = img.shape[:2]
    s = max(w / W, h / H) * zoom
    cw, ch = w / s, h / s
    cx = min(max(fx * W, cw / 2), W - cw / 2)
    cy = min(max(fy * H, ch / 2), H - ch / 2)
    x0, y0 = cx - cw / 2, cy - ch / 2
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (int(w), int(h)), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def to_f(img):
    return img.astype(np.float32) / 255 if img.dtype == np.uint8 else img


def load_rgb(path, max_side=None):
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    return np.asarray(im)


# ---------------------------------------------------------------- demo sources
class VideoSource:
    fps = 15.0

    def __init__(self, key, scale):
        files = sorted(glob.glob(f"{DATA}/clips/{key}/*.jpg"))
        mx = int(1280 * max(scale, 0.75))
        self.frames = [load_rgb(f, mx) for f in files]
        self.n = len(self.frames)
        self.dur = self.n / self.fps

    def idx(self, t):
        i = int(math.floor(t * self.fps))
        # ping-pong loop keeps motion continuous when a style needs more than the clip length
        period = 2 * (self.n - 1)
        i %= period
        return i if i < self.n else period - i


class FovSource(VideoSource):
    """Foveated Diffusion: generated cheetah video (ours), fovea circle drawn by the project page. The crop follows
    the tracked fovea centre so the circle stays in view in narrow panels."""

    def __init__(self, scale):
        super().__init__("fov", scale)
        self.track = json.load(open(f"{DATA}/clips/fov/track.json"))
        self.W0 = 1280.0

    def render(self, t, w, h, zoom=1.0, **kw):
        i = self.idx(t)
        img = self.frames[i]
        cx, cy, rr = self.track[i]
        fx = cx / self.W0
        fy = 0.5 if h < w * 0.7 else cy / 736.0
        return to_f(cover(img, w, h, fx, fy, zoom))


class LotSource(VideoSource):
    """Level-of-Token Diffusion: generated night-street video (ours) with its level-of-token layout drawn on top
    (lines from the layout-cue video of the same sample)."""

    def __init__(self, scale):
        super().__init__("lot", scale)
        files = sorted(glob.glob(f"{DATA}/clips/lot_grid/*.png"))
        mx = int(1280 * max(scale, 0.75))
        self.grid = [np.asarray(Image.open(f).resize(self.frames[0].shape[1::-1], Image.BILINEAR)) for f in files]

    def render(self, t, w, h, zoom=1.0, grid=1.0, **kw):
        i = self.idx(t)
        img = to_f(cover(self.frames[i], w, h, 0.48, 0.5, zoom))
        if grid > 0.003:
            g = to_f(cover(self.grid[i], w, h, 0.48, 0.5, zoom))
            if g.ndim == 3:
                g = g[..., 0]
            a = (g * 0.75 * grid)[..., None]
            img = img * (1 - a) + a * 1.0
        return img


def _grid_overlay(img, x0, y0, side, cells, alpha, color=1.0):
    """Draw a cells x cells token grid over the square [x0, x0+side) on img (in place), AA-free thin lines."""
    if alpha <= 0.01 or cells <= 0:
        return
    H, W = img.shape[:2]
    step = side / cells
    lw = 1
    for k in range(cells + 1):
        x = int(round(x0 + k * step))
        y = int(round(y0 + k * step))
        ys0, ys1 = max(0, int(y0)), min(H, int(y0 + side))
        xs0, xs1 = max(0, int(x0)), min(W, int(x0 + side))
        if 0 <= x < W and ys1 > ys0:
            img[ys0:ys1, x:x + lw] = img[ys0:ys1, x:x + lw] * (1 - alpha) + color * alpha
        if 0 <= y < H and xs1 > xs0:
            img[y:y + lw, xs0:xs1] = img[y:y + lw, xs0:xs1] * (1 - alpha) + color * alpha


def _dashed_square(img, x0, y0, side, alpha=0.45, dash=10, color=1.0):
    H, W = img.shape[:2]
    x0, y0, side = int(round(x0)), int(round(y0)), int(round(side))
    for k in range(0, side, 2 * dash):
        for (xa, ya, xb, yb) in ((x0 + k, y0, x0 + min(k + dash, side), y0 + 1),
                                 (x0 + k, y0 + side - 1, x0 + min(k + dash, side), y0 + side),
                                 (x0, y0 + k, x0 + 1, y0 + min(k + dash, side)),
                                 (x0 + side - 1, y0 + k, x0 + side, y0 + min(k + dash, side))):
            xa, xb, ya, yb = max(0, xa), min(W, xb), max(0, ya), min(H, yb)
            if xb > xa and yb > ya:
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - alpha) + color * alpha


def _arrange(n_max, w, h):
    """How many square samples to show, and their boxes, for a panel of w x h."""
    asp = w / h
    if asp > 2.3 and n_max >= 3:
        n, cols = 3, 3
    elif asp > 1.45:
        n, cols = 2, 2
    elif asp < 1 / 2.3 and n_max >= 3:
        n, cols = 3, 1
    elif asp < 1 / 1.45:
        n, cols = 2, 1
    else:
        n, cols = 1, 1
    if n > n_max:
        n, cols = 1, 1
    rows = n // cols
    cw, ch = w / cols, h / rows
    side = min(cw, ch) * 0.84
    boxes = []
    for k in range(n):
        cx = (k % cols + 0.5) * cw
        cy = (k // cols + 0.5) * ch
        boxes.append((cx - side / 2, cy - side / 2, side))
    return boxes


class GrowSource:
    """SPEED / Spectral Tracing: the latent starts small and grows. Each sample is drawn as its x0-hat at the
    current latent size inside a dashed square that marks the full size (token cells keep a fixed size, so the
    picture grows with the token count). A whole generation runs over `gen` seconds, holds, then restarts."""

    def __init__(self, kind, keys, scale):
        self.kind = kind
        self.samples = []
        for k in keys:
            d = f"{DATA}/{kind}/{k}"
            meta = json.load(open(f"{d}/meta.json"))
            frames = [load_rgb(f) for f in sorted(glob.glob(f"{d}/x0_*.jpg"))]
            final = load_rgb(f"{d}/final.jpg")
            if kind == "spd":
                frac = [p / meta["full_px"] for p in meta["res_px"]]
                cells = [int(round(p / 16)) for p in meta["res_px"]]          # FLUX: 16 px per token
            else:
                frac = [n / meta["full_n"] for n in meta["n"]]
                cells = [int(round(n / 2)) for n in meta["n"]]                # klein: 2x2 latent patch per token
            self.samples.append(dict(frames=frames, final=final, frac=frac, cells=cells))
        self.steps = len(self.samples[0]["frac"])

    def _size_at(self, frac, s):
        """Continuous displayed fraction at step position s (eases each jump over ~0.8 step)."""
        i = int(min(len(frac) - 1, max(0, math.floor(s))))
        if i == 0:
            return frac[0]
        u = ease_out((s - i) / 0.8)
        return lerp(frac[i - 1], frac[i], u) if frac[i] != frac[i - 1] else frac[i]

    wants_poly = True

    def render(self, t, w, h, gen=3.0, hold=1.0, n_max=3, grid=1.0, outline=1.0, bg=DARK_BG, loop=True, warp=None,
               poly_local=None, **kw):
        if warp is None:
            warp = 2.2 if self.kind == "spd" else 1.25
        img = np.empty((int(h), int(w), 3), np.float32)
        img[:] = bg
        rng0 = poly_x_range(poly_local, h / 2) if poly_local is not None else None
        ratio = ((rng0[1] - rng0[0]) if rng0 else w) / h
        f_fill = clamp01((0.29 - ratio) / 0.07)
        period = gen + hold
        tt = (t % period) if loop else min(t, period)
        # display-time warp: early (small, cheap) steps get more screen time so the growth is visible
        s = clamp01(tt / gen) ** warp * self.steps
        done = tt >= gen
        if poly_local is not None:
            rng = poly_x_range(poly_local, h / 2)
            w_eff = (rng[1] - rng[0]) if rng else w
            boxes = []
            for (bx, by, side) in _arrange(n_max, w_eff, h):
                cy = by + side / 2
                ra, rb = poly_x_range(poly_local, by), poly_x_range(poly_local, by + side)
                if not ra or not rb:
                    continue
                lo, hi = max(ra[0], rb[0]), min(ra[1], rb[1])
                side = min(side, (hi - lo) * 0.9)
                cx = (lo + hi) / 2
                boxes.append((cx - side / 2, cy - side / 2, side))
        else:
            boxes = _arrange(n_max, w, h)
        for (bx, by, side), smp in zip(boxes, self.samples):
            frac = smp["frac"]
            if done:
                f, src = 1.0, smp["final"]
                cells = smp["cells"][-1]
            else:
                i = int(min(self.steps - 1, math.floor(s)))
                f, src = self._size_at(frac, s), smp["frames"][i]
                cells = smp["cells"][i]
            side_i = max(4, side * f)
            ox, oy = bx + (side - side_i) / 2, by + (side - side_i) / 2
            if outline > 0:
                _dashed_square(img, bx, by, side, 0.38 * outline)
            tile = to_f(cv2.resize(src, (max(1, int(round(side_i))),) * 2, interpolation=cv2.INTER_AREA
                                   if src.shape[0] > side_i else cv2.INTER_LINEAR))
            X0, Y0 = int(round(ox)), int(round(oy))
            th, tw = tile.shape[:2]
            ya, yb, xa, xb = max(0, Y0), min(img.shape[0], Y0 + th), max(0, X0), min(img.shape[1], X0 + tw)
            if yb > ya and xb > xa:
                img[ya:yb, xa:xb] = tile[ya - Y0:yb - Y0, xa - X0:xb - X0]
            cell_px = side_i / max(1, cells)
            ga = grid * 0.22 * clamp01((cell_px - 3.0) / 6.0)
            _grid_overlay(img, X0, Y0, tile.shape[0], cells, ga, 0.0)
        if f_fill > 0:
            # very narrow panel: show the first sample's current image edge to edge instead of a tiny square
            smp = self.samples[0]
            src = smp["final"] if done else smp["frames"][int(min(self.steps - 1, math.floor(s)))]
            fx = 0.5
            if rng0:
                fx = ((rng0[0] + rng0[1]) / 2) / w
            fill = to_f(cover(src, int(w), int(h), fx, 0.5))
            img = img * (1 - f_fill) + fill * f_fill
        return img


def load_sources(scale):
    return {
        "fov": FovSource(scale),
        "lot": LotSource(scale),
        "spd": GrowSource("spd", ["lighthouse", "canyon", "buddha"], scale),
        "st": GrowSource("st", ["12", "35", "50"], scale),
    }


# Local-clock windows per source for a slot that starts at slot_t0 (seconds into the source).
START = {"fov": 0.4, "lot": 0.6, "spd": 0.0, "st": 0.0}


# ---------------------------------------------------------------- panels
def bottom_shade(img, frac=0.28, strength=0.42):
    """Darken the bottom of a panel image so the white label reads on bright footage."""
    h = img.shape[0]
    n = int(h * frac)
    if n <= 1:
        return img
    ramp_ = np.linspace(0, 1, n, dtype=np.float32) ** 1.6 * strength
    img[h - n:] *= (1 - ramp_)[:, None, None]
    return img


def draw_panel(r, poly, src, t, opts=None, shade=True, dim=0.0, alpha=1.0, frame_box=None):
    """Render `src` at local time t into the convex polygon `poly`.
    frame_box: (x0, y0, x1, y1) of the image frame (defaults to the polygon bbox). Use it to keep footage fixed
    while the polygon slides or shrinks over it."""
    opts = opts or {}
    if len(poly) < 3:
        return
    fx0, fy0, fx1, fy1 = frame_box if frame_box else bbox(poly)
    ox, oy = int(math.floor(fx0)), int(math.floor(fy0))
    fw, fh = max(2, int(math.ceil(fx1)) - ox), max(2, int(math.ceil(fy1)) - oy)
    px0, py0, px1, py1 = bbox(poly)
    X0, Y0 = max(0, int(math.floor(px0)), ox), max(0, int(math.floor(py0)), oy)
    X1 = min(r.W, int(math.ceil(px1)), ox + fw)
    Y1 = min(r.H, int(math.ceil(py1)), oy + fh)
    if X1 <= X0 or Y1 <= Y0:
        return
    if getattr(src, "wants_poly", False) and "poly_local" not in opts:
        opts = dict(opts, poly_local=[(x - ox, y - oy) for x, y in poly])
    img = src.render(t, fw, fh, **opts)
    if shade:
        img = bottom_shade(img)
    if dim > 0:
        img = img * (1 - dim)
    sub = img[Y0 - oy:Y1 - oy, X0 - ox:X1 - ox]
    m = poly_mask(poly, X0, Y0, X1, Y1)[..., None] * alpha
    sub = sub[:m.shape[0], :m.shape[1]]
    m = m[:sub.shape[0], :sub.shape[1]]
    reg = r.canvas[Y0:Y0 + sub.shape[0], X0:X0 + sub.shape[1]]
    reg *= (1 - m)
    reg += sub * m


def label_for_poly(r, poly, text, alpha=1.0, margin=26, bottom=30, align="left", dy=0.0):
    """Place a paper label at the bottom-left (or centre) of a panel polygon, wrapped to fit."""
    if alpha <= 0.003:
        return
    yb = bbox(poly)[3] - r.px(bottom) + r.px(dy)
    probe = yb - r.px(LABEL_PX * 2.3)
    rng_b, rng_t = poly_x_range(poly, yb), poly_x_range(poly, probe)
    if not rng_b or not rng_t:
        return
    xl = max(rng_b[0], rng_t[0]) + r.px(margin)
    xr = min(rng_b[1], rng_t[1]) - r.px(margin)
    if xr - xl < r.px(60):
        return
    if align == "center":
        draw_label(r, text, (xl + xr) / 2, yb, alpha, maxw=xr - xl, align="center")
    else:
        draw_label(r, text, xl, yb, alpha, maxw=xr - xl)


def content_rect(r):
    return [(0, r.HH), (r.W, r.HH), (r.W, r.H), (0, r.H)]


class Style:
    """Base class: subclasses implement frame(r, t) drawing onto r.canvas."""
    name = "base"

    def __init__(self, scale):
        self.src = load_sources(scale)

    def frame(self, r, t):
        raise NotImplementedError


# ---------------------------------------------------------------- shared style helpers
GROW = dict(gen=1.35, hold=0.6, loop=False)


def local_t(key, t, start):
    """Source clock for a paper whose slot starts at `start`. Videos run continuously (offset so the slot opens on
    the best moment). SPEED / Spectral Tracing show their final images until the slot starts, then regrow."""
    if key in ("spd", "st"):
        return t - start if t >= start else 1e3
    return t - start + START[key]


def opts_for(key, **kw):
    return dict(GROW, **kw) if key in ("spd", "st") else kw


def cols_from_bottom(r, xb, slant=120, y0=None, y1=None):
    """Slanted columns from bottom x positions (outer edges included); interior tops are shifted by `slant`."""
    top = [xb[0]] + [x + r.px(slant) for x in xb[1:-1]] + [xb[-1]]
    return slanted_columns(r, top, list(xb), y0, y1)


def shift(poly, dx=0.0, dy=0.0):
    return [(x + dx, y + dy) for x, y in poly]


def clip_to(poly, rect):
    """Intersect convex poly with convex rect (both lists of points)."""
    out = poly
    for hp in edges_of(rect):
        out = clip_poly(out, *hp)
        if len(out) < 3:
            return []
    return out


def halfplane_poly(r, hps, rect=None):
    """Polygon = content rect cut by half-planes [(a, b, c)], inside a*x + b*y + c >= 0."""
    poly = rect or content_rect(r)
    for hp in hps:
        poly = clip_poly(poly, *hp)
        if len(poly) < 3:
            return []
    return poly


def line_hp(p, q, side, offset=0.0):
    """Half-plane on one side of line p->q. side=+1 keeps the right side in screen coords (y down), offset moves
    the boundary into the kept side by `offset` px (half the divider width)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy)
    a, b = -dy / L * side, dx / L * side
    a, b = -a, -b
    c = -(a * p[0] + b * p[1]) - offset
    return a, b, c
