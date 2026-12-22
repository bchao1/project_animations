"""Token raster engine v2 (2026-12-22): the Spectral Tracing (SFS) token look for the defense clips.

v1 (tokfield.py) morphs by lerping every atom from its token in layout A to its token in B. In a 4 -> 1 merge the four
children slide and scale into the parent and overlap, so for about 1 s the tokens look soft, stacked and see-through,
and the colours lerp. v2 draws every frame as a valid tiling of opaque rounded squares instead:

- Frames are rasterised in numpy at their on-screen pixel size and shown as one ImageMobject (as the SFS clips
  x_clips_m4_v7.py and x_explainers_e11_v8.py). Supersampled 3x when a tile is under 6 px, so dense grids have no moire.
- Colour = the mean of the image under the region a tile covers at that frame (summed-area table with fractional,
  bilinear box sums, so colours change continuously as edges move). Noise, when asked for, comes from one fixed
  Gaussian field at fine resolution; its box mean is scaled by sqrt(area), so every tile size gets unit-variance noise
  and a coarse tile's noise is the sum of its children's (as downsampling a latent and renormalising).
- Uniform re-tiling m1 -> m2 (UniformGrid): the SFS edge-sliding morph. Both states use max(m1, m2) tiles; the coarse
  grid holds the extra tiles as zero-width tiles spread evenly and mirrored about the centre, and every edge slides
  linearly to the even spacing (morph_edges, copied from x_clips_m4_v7.py). Gap 0.2 of each tile, fading to 0 below
  about 2.5 px per tile (gap_for, from x_explainers_e11_v8.py); the corner radius fades with the gap, so a gapless grid
  is a clean pixel mosaic (no dark dots at the corners).
- Non-uniform quadtree layouts (QuadMorph): a per-axis edge slide does not apply, so a merge keeps every child in its
  own cell. The gaps between siblings close to 0 while each child grows to fill its cell, the inner corners square
  off and the block's outer corners round to the parent's radius. Each child's colour is the mean over a window that
  grows from its own cell to the whole block, so at the end all children have the parent's colour and the frame is
  pixel-identical to the parent token. A split is the same move backwards. No alpha stacking, no lerped colours, no
  duplicated tokens. Blocks can start with a gentle lag by distance from a focus point.
- plain=True fills each tile with its extent colour (blue 1x, green 2x, darker greens 4x, 8x) for the layout masks.
- Additions for the full v2 port (2026-12-22, backward compatible): bg= fills gaps and the canvas outside the grid with a
  background colour (a panel colour instead of black); raster_uniform(scale=) shrinks single tiles about their centres
  (opaque reveal, no alpha); UniformChain gives every tile of a chain of uniform re-tilings a persistent id per axis, so
  noise can stay fixed per token while the grid grows (no shimmer from re-averaging a noise field under moving edges).
- Constant gap (Brian, 2026-12-22: coarse gaps were far too big): raster_uniform(gap_px=) and QuadMorph.frame(gap_const=)
  give every token size the same gap, the thin gap of the finest tokens, as v1 (edges line up). A tile narrower than
  5 gaps gets 0.2 of its width, so zero-width tiles in an edge slide still grow in cleanly.

Every frame is a pure function of its inputs, so clips stay a pure function of time.
"""
import numpy as np
from PIL import Image

from house import HR, LR, LR3, LR4
from manim import color_to_rgb

LEVEL_RGB = np.array([color_to_rgb(c) for c in (HR, LR, LR3, LR4, "#0B3D1D")])


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def seg(t, a, b):
    return float(np.clip((t - a) / (b - a), 0.0, 1.0))


def gap_for(pitch_px):
    """tile gap as a fraction of the tile: 0.2 at >= 4 px per tile, 0 at <= 2.5 px (SFS E11 v8)."""
    return 0.2 * float(np.clip((pitch_px - 2.5) / 1.5, 0, 1))


def even(m):
    return np.linspace(0.0, 1.0, m + 1)


def morph_edges(m1, m2, u):
    """edges of a uniform re-tiling from m1 to m2 tiles per side at u in 0..1 (copy of x_clips_m4_v7.morph_edges)."""
    if m1 == m2:
        return even(m1)
    lo, M = min(m1, m2), max(m1, m2)
    k = np.arange(M + 1)
    h = M // 2
    b = np.empty(M + 1)
    b[:h + 1] = np.floor(k[:h + 1] * lo / M + 0.5) / lo
    b[h + 1:] = 1.0 - b[M - k[h + 1:]]
    b = np.maximum.accumulate(b)
    a0, a1 = (b, k / M) if m2 > m1 else (k / M, b)
    return a0 + (a1 - a0) * float(np.clip(u, 0, 1))


def rgba(a):
    out = np.empty(a.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.clip(a * 255 + 0.5, 0, 255)
    out[..., 3] = 255
    return out


# ------------------------------------------------------------------ colour source
def _sat(a):
    S = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:])
    S[1:, 1:] = a.cumsum(0).cumsum(1)
    return S


def _boxsum(S, x0, y0, x1, y1):
    """exact integral of the piecewise-constant image over [x0, x1] x [y0, y1] (pixel units, fractional)."""
    H, W = S.shape[0] - 1, S.shape[1] - 1

    def at(x, y):
        x = np.clip(x, 0, W)
        y = np.clip(y, 0, H)
        i, j = np.minimum(np.floor(y).astype(int), H - 1), np.minimum(np.floor(x).astype(int), W - 1)
        fy, fx = (y - i)[..., None], (x - j)[..., None]
        return (S[i, j] * (1 - fy) * (1 - fx) + S[i + 1, j] * fy * (1 - fx)
                + S[i, j + 1] * (1 - fy) * fx + S[i + 1, j + 1] * fy * fx)

    return at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)


class Source:
    """An image (RGB 0..1) plus an optional fixed noise field. Boxes are in normalised coordinates (0..1, y down)."""

    def __init__(self, img, size=None, noise_res=512, seed=0):
        if isinstance(img, str):
            im = Image.open(img).convert("RGB")
            if size:
                im = im.resize((size, size), Image.LANCZOS)
            img = np.asarray(im, np.float64) / 255.0
        self.img = img
        self.H, self.W = img.shape[:2]
        self.S = _sat(img)
        self.F = noise_res
        self.E = _sat(np.random.default_rng(seed).standard_normal((noise_res, noise_res, 3))) if noise_res else None

    @staticmethod
    def _grow(a0, a1, minw, hi):
        """widen boxes thinner than minw about their centre, kept inside [0, hi]."""
        c = (a0 + a1) / 2
        w = np.maximum(a1 - a0, minw)
        lo = np.clip(c - w / 2, 0, hi - w)
        return lo, lo + w

    def mean(self, x0, y0, x1, y1):
        """mean image colour over each box (degenerate boxes get a 1-px sample)."""
        X0, X1 = self._grow(np.asarray(x0) * self.W, np.asarray(x1) * self.W, 1.0, self.W)
        Y0, Y1 = self._grow(np.asarray(y0) * self.H, np.asarray(y1) * self.H, 1.0, self.H)
        return _boxsum(self.S, X0, Y0, X1, Y1) / ((X1 - X0) * (Y1 - Y0))[..., None]

    def noise(self, x0, y0, x1, y1):
        """unit-variance noise per box: box sum of the fixed white field / sqrt(area in noise pixels)."""
        F = self.F
        X0, X1 = self._grow(np.asarray(x0) * F, np.asarray(x1) * F, 1.0, F)
        Y0, Y1 = self._grow(np.asarray(y0) * F, np.asarray(y1) * F, 1.0, F)
        return _boxsum(self.E, X0, Y0, X1, Y1) / np.sqrt((X1 - X0) * (Y1 - Y0))[..., None]


def mix_noise(src, nz, x0, y0, x1, y1, amp=0.21):
    """house noisy token colour (as tokfield.Atoms.noise): image mean blended toward grey noise with a small tint.
    amp = std of the grey noise (0.21 default; tint scales with it)."""
    c = src.mean(x0, y0, x1, y1)
    if nz <= 0:
        return c
    n = src.noise(x0, y0, x1, y1)
    tint = np.stack([n[..., 1], n[..., 2], -0.5 * (n[..., 1] + n[..., 2])], -1)
    nc = np.clip(0.5 + amp * n[..., :1] + 0.06 * amp / 0.21 * tint, 0.05, 0.95)
    return (1 - nz) * c + nz * nc


def level_rgb(size, ref=1.0):
    lev = np.clip(np.log2(np.maximum(size, 1e-3) / ref), 0, len(LEVEL_RGB) - 1)
    lo = np.floor(lev).astype(int)
    hi = np.minimum(lo + 1, len(LEVEL_RGB) - 1)
    f = (lev - lo)[..., None]
    return LEVEL_RGB[lo] * (1 - f) + LEVEL_RGB[hi] * f


# ------------------------------------------------------------------ uniform grid (SFS edge slide)
def raster_uniform(cols, e, P, o=0.0, side=None, gap=None, ss=None, bg=None, scale=None, gap_px=None):
    """P x P px canvas, black, with the token mosaic of edges e (same on both axes) drawn in the square
    [o, o + side] px (float, so a growing grid moves smoothly). Tile (i, j) spans [e_i, e_i+1] x [e_j, e_j+1]; gap is a
    fraction of each tile (default gap_for the finest pitch); corner radius 10 % of the visible tile (raster_e)."""
    e = np.asarray(e, float)
    m = len(e) - 1
    side = P if side is None else side
    pitch = side / m
    gap = gap_for(pitch) if gap is None else gap
    ss = ss or (1 if pitch >= 6 else 3)
    Q = P * ss
    x = (np.arange(Q) + 0.5) / ss                      # canvas px
    g = (x - o) / side                                 # grid coordinate
    ix = np.clip(np.searchsorted(e, g, side="right") - 1, 0, m - 1)
    w = np.diff(e) * side * ss
    cen = (o + (e[:-1] + e[1:]) / 2 * side) * ss
    u = np.abs(np.arange(Q) + 0.5 - cen[ix])
    wi = w[ix]
    if gap_px is None:
        fade = min(1.0, gap / 0.2)
        s = (1 - gap) * wi / 2 + 0.5 * (1 - fade) * (wi > 0)     # gapless: edges reach past the subpixel seam
        r = 0.1 * (1 - gap) * np.minimum.outer(wi, wi) * fade   # corners square off as the gap fades
    else:
        # constant gap in px for every tile size (v1 rule: edges line up), but at most 0.2 of a narrow tile so
        # zero-width tiles still grow in cleanly; corner radius capped at that of a fine tile (0.4 x gap)
        G = gap_px * ss
        s = (wi - np.minimum(G, 0.2 * wi)) / 2
        r = np.minimum(0.1 * np.minimum.outer(2 * s, 2 * s), 0.4 * G)
    r = np.minimum(r, 0.5 * np.minimum.outer(s, s))
    if scale is None:
        qx = u[None, :] - (s[None, :] - r)
        qy = u[:, None] - (s[:, None] - r)
    else:
        sc = np.asarray(scale, float)[ix][:, ix]
        r = r * sc
        qx = u[None, :] - (s[None, :] * sc - r)
        qy = u[:, None] - (s[:, None] * sc - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    cov = np.clip(0.5 - d, 0, 1)
    out = cols[ix][:, ix] * cov[..., None]
    if bg is not None:
        out = out + np.asarray(bg, float) * (1 - cov[..., None])
    if ss > 1:
        out = out.reshape(P, ss, P, ss, 3).mean((1, 3))
    return out


def uniform_boxes(e):
    """(x0, y0, x1, y1) arrays of shape (m, m) for edges e."""
    e = np.asarray(e, float)
    m = len(e) - 1
    x0 = np.broadcast_to(e[None, :-1], (m, m))
    x1 = np.broadcast_to(e[None, 1:], (m, m))
    return x0, x0.T, x1, x1.T


def uniform_frame(colour, m1, m2, u, P, o=0.0, side=None, gap=None, ss=None, bg=None, gap_px=None):
    """one frame of the uniform re-tiling m1 -> m2 at u; colour(x0, y0, x1, y1) -> (m, m, 3) block colours."""
    e = morph_edges(m1, m2, u) if 0 < u < 1 else even(m2 if u >= 1 else m1)
    return raster_uniform(colour(*uniform_boxes(e)), e, P, o, side, gap, ss, bg, gap_px=gap_px)


class UniformChain:
    """A chain of uniform re-tilings m_0 -> m_1 -> ... (tiles per side). Every tile gets a persistent id per axis: a tile
    keeps its id through each re-tiling, and the zero-width tiles that open in a growth get new ids. noise(j, u) gives a
    fixed unit Gaussian per token (row id, column id), so noise never shimmers while the edges slide."""

    def __init__(self, ms, seed=0):
        self.ms = [int(m) for m in ms]
        ids = list(range(self.ms[0]))
        nxt = self.ms[0]
        self.ids = []                       # ids of the max(m_j, m_j+1) tiles of transition j
        for m1, m2 in zip(self.ms, self.ms[1:]):
            if m2 > m1:
                nz = np.diff(morph_edges(m1, m2, 0.0)) > 0
                new = np.empty(m2, int)
                new[nz] = ids
                k = int((~nz).sum())
                new[~nz] = np.arange(nxt, nxt + k)
                nxt += k
                ids = list(new)
            elif m2 < m1:
                raise ValueError("UniformChain: growth only")
            self.ids.append(np.array(ids))
        self.G = np.random.default_rng(seed).standard_normal((nxt, nxt, 3))

    def edges(self, j, u):
        """edges of transition j at u in 0..1 (at u = 0 the new tiles are still zero-width)."""
        m1, m2 = self.ms[j], self.ms[j + 1]
        return even(m1) if m1 == m2 else morph_edges(m1, m2, float(np.clip(u, 0, 1)))

    def noise(self, j):
        i = self.ids[j]
        return self.G[i[:, None], i[None, :]]


# ------------------------------------------------------------------ quadtree layouts
def uniform_layout(n, s):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return ((i // s) * s).ravel(), ((j // s) * s).ravel(), np.full(n * n, s)


def layout_from_list(n, leaves):
    R = np.zeros((n, n), int)
    C = np.zeros((n, n), int)
    Sz = np.zeros((n, n), int)
    for r, c, s in leaves:
        R[r:r + s, c:c + s] = r
        C[r:r + s, c:c + s] = c
        Sz[r:r + s, c:c + s] = s
    return R.ravel(), C.ravel(), Sz.ravel()


def scale_layout(L, k):
    """per-atom layout of an n-atom field -> the same leaves on a (k n)-atom field."""
    r, c, s = L
    n = int(np.sqrt(len(r)))
    R, C, S = r.reshape(n, n), c.reshape(n, n), s.reshape(n, n)
    up = lambda a: np.repeat(np.repeat(a, k, 0), k, 1).ravel() * k
    return up(R), up(C), up(S)


def _sdf_box(px, py, x0, y0, x1, y1, r):
    """signed distance to a rounded box (same radius on all corners)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = np.maximum((x1 - x0) / 2, 0), np.maximum((y1 - y0) / 2, 0)
    r = np.minimum(r, np.minimum(hx, hy))
    qx = np.abs(px - cx) - (hx - r)
    qy = np.abs(py - cy) - (hy - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


class QuadMorph:
    """Non-overlapping morph between two nested quadtree layouts of an n x n-atom field (per-atom (r, c, s) arrays).

    For every block of size K = max(sA, sB) one layout is the single K leaf and the other subdivides it. The cells of
    the finer layout never move; a block's progress u (0 = fine, 1 = merged) closes the inner gaps, squares the inner
    corners, rounds the block's outer corners to the parent radius and grows each child's colour window from its own
    cell to the block. Pass the same layout twice for a static layout."""

    def __init__(self, n, LA, LB):
        self.n = n
        rA, cA, sA = LA
        rB, cB, sB = LB
        fine = sA <= sB
        rf, cf, sf = np.where(fine, rA, rB), np.where(fine, cA, cB), np.where(fine, sA, sB)
        rK, cK, K = np.where(fine, rB, rA), np.where(fine, cB, cA), np.maximum(sA, sB)
        sign = np.where(sA < sB, 1, np.where(sA > sB, -1, 0))        # +1 merge, -1 split, 0 static
        key = rf * (n + 1) + cf
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        self.owner = inv.reshape(n, n)
        f = first
        self.r, self.c, self.s = rf[f].astype(float), cf[f].astype(float), sf[f].astype(float)
        self.R, self.C, self.K = rK[f].astype(float), cK[f].astype(float), K[f].astype(float)
        self.sign = sign[f]
        self.finA, self.finB = float(sA.min()), float(sB.min())
        self.count_A = int(np.unique(rA * (n + 1) + cA).size)
        self.count_B = int(np.unique(rB * (n + 1) + cB).size)

    def weights(self, p, focus=None, lag=0.0, reverse=False):
        """per-leaf eased A -> B weight at global progress p, lagged by block distance from focus (row, col in atoms)."""
        if focus is None or lag <= 0:
            return np.full(self.r.shape, float(ease(p)))
        br, bc = self.R + self.K / 2, self.C + self.K / 2
        d = np.clip(np.hypot(br - focus[0], bc - focus[1]) / (np.hypot(self.n, self.n) * 0.75), 0, 1)
        if reverse:
            d = 1 - d
        return ease((p - lag * d) / (1 - lag))

    def progress(self, p, focus=None, lag=0.0, reverse=False):
        """per-leaf block progress u (0 = fine cells, 1 = merged)."""
        w = self.weights(p, focus, lag, reverse)
        return np.where(self.sign > 0, w, np.where(self.sign < 0, 1 - w, 0.0))

    def frame(self, p, P, colour=None, plain=False, focus=None, lag=0.0, gap=None, ss=None, level_ref=1.0, bg=None,
              gap_const=None):
        """P x P px frame at global progress p in 0..1. colour(x0, y0, x1, y1) gives the RGB of normalised boxes.
        gap (atoms): default gap_for(finest pitch) of A and B, eased per block between them.
        gap_const (atoms): one gap for every token size (v1 rule, edges line up), at most 0.2 of a token; corner radius
        capped at that of a fine token (0.4 x gap_const). Overrides gap."""
        n = self.n
        apx = P / n
        w = self.weights(p, focus, lag)
        u = np.where(self.sign > 0, w, np.where(self.sign < 0, 1 - w, 0.0))
        if gap_const is not None:
            gs, gK = np.minimum(gap_const, 0.2 * self.s), np.minimum(gap_const, 0.2 * self.K)
            gap = gs + (gK - gs) * u
        elif gap is None:
            # one gap per block, moving with that block (so a block's outer gap widens as its inner gaps close)
            ga = gap_for(self.finA * apx) * self.finA
            gb = gap_for(self.finB * apx) * self.finB
            gap = ga + (gb - ga) * np.where(self.sign != 0, w, float(ease(p)))
        r, c, s, R, C, K = self.r, self.c, self.s, self.R, self.C, self.K
        fin = min(self.finA, self.finB) * apx
        ss = ss or (1 if fin >= 6 else 3)
        Q = P * ss
        eps = 0.75 / (apx * ss)                                 # a little under one subpixel, in atoms
        hg = gap / 2
        rk = np.clip(gap / (0.2 * min(self.finA, self.finB)), 0, 1)      # corners square off as the gap fades
        if gap_const is not None:
            rk = np.ones_like(np.asarray(gap, float)) if gap_const > 0 else np.zeros_like(np.asarray(gap, float))
        inner = (hg + eps) * (1 - u) - eps                      # inset of a side inside the block
        ext = hg - eps * (1 - rk)                               # gapless: edges reach past the subpixel seam
        x0 = c + np.where(c == C, ext, inner)
        x1 = c + s - np.where(c + s == C + K, ext, inner)
        y0 = r + np.where(r == R, ext, inner)
        y1 = r + s - np.where(r + s == R + K, ext, inner)
        r_s, r_K = np.maximum(0.1 * (s - gap), 0) * rk, np.maximum(0.1 * (K - gap), 0) * rk
        if gap_const is not None:
            r_s, r_K = np.minimum(r_s, 0.4 * gap_const), np.minimum(r_K, 0.4 * gap_const)
        rl = r_s * (1 - u)
        ro = r_s + (r_K - r_s) * u
        # colour window: own cell -> block
        wx0, wy0 = c + (C - c) * u, r + (R - r) * u
        wx1, wy1 = c + s + (C + K - c - s) * u, r + s + (R + K - r - s) * u
        if plain:
            col = level_rgb(wx1 - wx0, level_ref)
        else:
            col = colour(wx0 / n, wy0 / n, wx1 / n, wy1 / n)
        # per-pixel owner
        xs = (np.arange(Q) + 0.5) / ss / apx                    # atom coordinate of subpixel centres
        ai = np.minimum(xs.astype(int), n - 1)
        own = self.owner[ai][:, ai]
        PX, PY = xs[None, :], xs[:, None]
        d1 = _sdf_box(PX, PY, x0[own], y0[own], x1[own], y1[own], rl[own])
        d2 = _sdf_box(PX, PY, (C + ext)[own], (R + ext)[own], (C + K - ext)[own], (R + K - ext)[own], ro[own])
        d = np.maximum(d1, d2) * apx * ss                       # in subpixels
        cov = np.clip(0.5 - d, 0, 1)
        out = col[own] * cov[..., None]
        if bg is not None:
            out = out + np.asarray(bg, float) * (1 - cov[..., None])
        if ss > 1:
            out = out.reshape(P, ss, P, ss, 3).mean((1, 3))
        return out
