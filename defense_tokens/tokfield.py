"""Token-field engine: every frame is a pure function of time.

Copied on 2026-12-22 from ../defense_intro/tokfield.py (the title and structure clips), so both clip sets share one
token look. Changes here: Field.draw takes per-atom alpha (`st["a"]`) and `plain=True` (fill = extent colour, as the
LoT layout mask), and the pixels per unit follow the render resolution.

A field is an N x N grid of atoms (cells). A layout gives every atom the token (leaf r, c, s) that covers it;
layouts are aligned quadtrees, so for two layouts one leaf always contains the other. A frame is drawn from
per-atom geometry (centre and side in cell units) and colour. A morph between two layouts lerps each atom from
its token in A to its token in B, with one shared eased alpha per block of size max(sA, sB), so merging children
converge into their parent and splitting children grow out of it (the 3b1b move of the deck's tokenfield.js
and the manim TokenGrid.merge). Atoms that land on the same token are drawn once.

Look: house tokens (rounded squares, one constant gap for every size, so edges of 1x, 2x, 4x, 8x tokens line up),
each filled with the mean colour of the image under it (colourised tokens, as in the LoT and Foveated clips),
with a thin outline in the extent colour (blue 1x1, green 2x2, darker greens 4x4 and 8x8).

Because frames depend only on t, a clip whose state at t = T equals the state at t = 0 loops without a seam.
"""
import numpy as np
from PIL import Image
from manim import VGroup, VMobject, color_to_rgb

from house import HR, LR, LR3, LR4

LEVEL_RGB = np.array([color_to_rgb(c) for c in (HR, LR, LR3, LR4, "#0B3D1D")])
KAPPA = 0.5523


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease(x):
    """Smoother step (zero first and second derivative at both ends)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def seg(t, a, b):
    """0 before a, 1 after b, linear in between."""
    return float(np.clip((t - a) / (b - a), 0.0, 1.0))


# ------------------------------------------------------------------ rounded-square point template
def _template():
    """32 bezier points (8 cubic curves) of a rounded square, each point = (ax*h + bx*r, ay*h + by*r)."""
    k = KAPPA
    P = []

    def line(p, q):
        p, q = np.array(p, float), np.array(q, float)
        P.extend([p, p + (q - p) / 3, p + 2 * (q - p) / 3, q])

    def arc(p, h1, h2, q):
        P.extend([np.array(v, float) for v in (p, h1, h2, q)])

    # coefficients (ax, bx, ay, by)
    line((1, 0, -1, 1), (1, 0, 1, -1))
    arc((1, 0, 1, -1), (1, 0, 1, -1 + k), (1, -1 + k, 1, 0), (1, -1, 1, 0))
    line((1, -1, 1, 0), (-1, 1, 1, 0))
    arc((-1, 1, 1, 0), (-1, 1 - k, 1, 0), (-1, 0, 1, -1 + k), (-1, 0, 1, -1))
    line((-1, 0, 1, -1), (-1, 0, -1, 1))
    arc((-1, 0, -1, 1), (-1, 0, -1, 1 - k), (-1, 1 - k, -1, 0), (-1, 1, -1, 0))
    line((-1, 1, -1, 0), (1, -1, -1, 0))
    arc((1, -1, -1, 0), (1, -1 + k, -1, 0), (1, 0, -1, 1 - k), (1, 0, -1, 1))
    return np.array(P)


TPL = _template()


# ------------------------------------------------------------------ image + layouts
class Atoms:
    def __init__(self, path, n=64, seed=0):
        self.n = n
        a = np.asarray(Image.open(path).convert("RGB").resize((n, n), Image.BOX), float) / 255.0
        self.img = a
        # integral image for mean colour over any aligned block
        self.S = np.zeros((n + 1, n + 1, 3))
        self.S[1:, 1:] = a.cumsum(0).cumsum(1)
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.i, self.j = ii.ravel(), jj.ravel()
        self.seed = seed

    def mean(self, r, c, s):
        S = self.S
        tot = S[r + s, c + s] - S[r, c + s] - S[r + s, c] + S[r, c]
        return tot / (s * s)[:, None]

    def noise(self, r, c, s):
        """Deterministic grey-ish noise colour per token (house noise_colors look)."""
        h = (r * 73856093) ^ (c * 19349663) ^ (s * 83492791) ^ (self.seed * 2654435761)
        u = np.abs(np.sin(h.astype(float)) * 43758.5453) % 1.0
        v = np.abs(np.sin(h.astype(float) * 1.37 + 1.0) * 12345.678) % 1.0
        w = np.abs(np.sin(h.astype(float) * 2.11 + 2.0) * 23456.789) % 1.0
        g = 0.12 + 0.76 * u
        tint = np.stack([v, w, 1 - 0.5 * (v + w)], 1) - 0.5
        return np.clip(g[:, None] + 0.18 * tint, 0.05, 0.95)

    # per-atom leaves (r, c, s) arrays
    def uniform(self, s):
        return (self.i // s) * s, (self.j // s) * s, np.full(self.i.shape, s)

    def from_list(self, leaves):
        n = self.n
        R = np.zeros((n, n), int); C = np.zeros((n, n), int); Sz = np.zeros((n, n), int)
        for r, c, s in leaves:
            R[r:r + s, c:c + s] = r; C[r:r + s, c:c + s] = c; Sz[r:r + s, c:c + s] = s
        return R.ravel(), C.ravel(), Sz.ravel()

    def geom(self, L, noise=0.0):
        """Per-atom state of a layout: dict(x, y, s, rgb, leaf) in cell units."""
        r, c, s = L
        rgb = self.mean(r, c, s)
        if noise > 0:
            rgb = (1 - noise) * rgb + noise * self.noise(r, c, s)
        return dict(x=c + s / 2.0, y=r + s / 2.0, s=s.astype(float), rgb=rgb, leaf=(r * 4096 + c) * 64 + s)


def lerp_state(A, B, w):
    """w: scalar or per-atom weights in [0, 1]."""
    w = np.asarray(w, float)
    wc = w[..., None] if w.ndim else w
    out = {k: A[k] + (B[k] - A[k]) * w for k in ("x", "y", "s")}
    out["rgb"] = A["rgb"] + (B["rgb"] - A["rgb"]) * wc
    out["leaf"] = np.where(w >= 0.5, B["leaf"], A["leaf"])
    if "a" in A or "a" in B:
        aA, aB = A.get("a", 1.0), B.get("a", 1.0)
        out["a"] = aA + (np.asarray(aB, float) - aA) * w
    return out


def morph_weights(at, LA, LB, t, focus, lag=0.4, reverse=False, maxd=None):
    """Eased per-atom alpha for a morph A -> B at progress t in [0, 1], lagged by the distance of the
    shared block (size max(sA, sB)) from `focus` (row, col). reverse=True: far blocks move first."""
    K = np.maximum(LA[2], LB[2])
    br, bc = (at.i // K) * K + K / 2.0, (at.j // K) * K + K / 2.0
    d = np.hypot(br - focus[0], bc - focus[1])
    maxd = maxd or np.hypot(at.n, at.n) * 0.75
    d = np.clip(d / maxd, 0, 1)
    if reverse:
        d = 1 - d
    return ease((t - lag * d) / (1 - lag))


def fovea_state(at, gaze, rad, fine, coarse, width=2.5, noise=0.0):
    """Moving fovea, two levels: blocks of `coarse` cells split into `fine` tokens when their centre is
    within `rad` cells of the gaze. The split weight ramps over `width` cells of distance, so as the gaze
    glides only the few boundary blocks it crosses merge or split, each smoothly."""
    A = at.geom(at.uniform(coarse), noise)
    B = at.geom(at.uniform(fine), noise)
    br = (at.i // coarse) * coarse + coarse / 2.0
    bc = (at.j // coarse) * coarse + coarse / 2.0
    d = np.hypot(br - gaze[0], bc - gaze[1])
    w = smooth((rad - d) / width + 0.5)
    return lerp_state(A, B, w)


def count_tokens(st):
    return int(np.unique(st["leaf"]).size)


# ------------------------------------------------------------------ the drawn field
class Field(VGroup):
    """Pool of token VMobjects; draw(state) shows one frame of a per-atom state."""

    def __init__(self, n, size, center, gap_cells=0.2, pool=4096, **kw):
        super().__init__(**kw)
        self.n, self.size = n, size
        self.cell = size / n
        self.center_pt = np.array([center[0], center[1], 0.0])
        self.gap_cells = gap_cells
        self.pool = [VMobject() for _ in range(pool)]
        for m in self.pool:
            m.set_points(np.zeros((32, 3)))
        from manim import config
        self.px_per_unit = config.pixel_height / config.frame_height

    def draw(self, st, gap_cells=None, level_ref=1.0, alpha=1.0, plain=False):
        gap = (self.gap_cells if gap_cells is None else gap_cells) * self.cell
        x, y, s = st["x"], st["y"], st["s"]
        key = np.stack([np.round(x * 1e3), np.round(y * 1e3), np.round(s * 1e3)], 1).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_index=True)
        idx = idx[np.argsort(-s[idx], kind="stable")]           # big tokens first, small on top
        x, y, s, rgb = x[idx], y[idx], s[idx], st["rgb"][idx]
        aa = alpha * (np.asarray(st["a"], float)[idx] if "a" in st else np.ones(len(idx)))
        cx = self.center_pt[0] - self.size / 2 + x * self.cell
        cy = self.center_pt[1] + self.size / 2 - y * self.cell
        side = np.maximum(s * self.cell - gap, 1e-4)
        # outline: thin, inside the edge, extent colour by level log2(s / level_ref)
        side_px = side * self.px_per_unit
        lw_px = np.where(side_px < 5, 0.0, np.clip(side_px * 0.03, 0.4, 2.4))
        sw = lw_px / self.px_per_unit * 100        # manim stroke width units (1 = 0.01 unit)
        inner = side - lw_px / self.px_per_unit    # path in the middle of the stroke, so the outline stays inside
        h = inner / 2
        r = np.minimum(0.1 * inner, 0.03)
        px = cx[:, None] + TPL[None, :, 0] * h[:, None] + TPL[None, :, 1] * r[:, None]
        py = cy[:, None] + TPL[None, :, 2] * h[:, None] + TPL[None, :, 3] * r[:, None]
        lev = np.clip(np.log2(np.maximum(s, 1e-3) / level_ref), 0, len(LEVEL_RGB) - 1)
        lo = np.floor(lev).astype(int); hi = np.minimum(lo + 1, len(LEVEL_RGB) - 1); f = (lev - lo)[:, None]
        ocol = LEVEL_RGB[lo] * (1 - f) + LEVEL_RGB[hi] * f
        if plain:
            rgb = ocol
        # fill fully covers the side (stroke path is inset by half a stroke, and the fill is the path area)
        # so add half the stroke back to the fill path size: draw fill and stroke on the same path, and
        # enlarge the path by lw/2 for fill-only tokens.
        mobs = []
        for k in range(len(idx)):
            m = self.pool[k]
            pts = m.points
            pts[:, 0] = px[k]; pts[:, 1] = py[k]
            m.fill_rgbas = np.array([[rgb[k, 0], rgb[k, 1], rgb[k, 2], aa[k]]])
            m.stroke_rgbas = np.array([[ocol[k, 0], ocol[k, 1], ocol[k, 2], aa[k]]])
            m.stroke_width = float(sw[k])
            mobs.append(m)
        # Pool items no longer used are made transparent, not only dropped: during a play the Cairo renderer keeps
        # drawing every mobject that was in the family when the play started, with its last state.
        for k in range(len(idx), getattr(self, "_nmax", 0)):
            m = self.pool[k]
            m.fill_rgbas = np.array([[0.0, 0.0, 0.0, 0.0]])
            m.stroke_rgbas = np.array([[0.0, 0.0, 0.0, 0.0]])
        self._nmax = max(len(idx), getattr(self, "_nmax", 0))
        self.submobjects = mobs
        return len(idx)
