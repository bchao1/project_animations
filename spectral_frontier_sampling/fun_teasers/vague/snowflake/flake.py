"""Snowflake geometry (numpy only, runs in the bpy env and in the anim env).

The flake is a thin ice plate. Its thickness h(x, y) is a height field built from features in one 30-degree wedge
(arm along +x), folded to six-fold mirror symmetry. Feature generations, coarse to fine:
  0 hexagon plate (sharpens from a soft disc, then ribs and an inner hexagon appear)
  1 six main arms (tip at the current radius R)
  2 side branches at 60 degrees (fixed places along the arm, tips on a hexagon envelope of the current R)
  3 sub-branches on the side branches and short twigs on the arm
  4 frost needles on all outer branches, small hexagon plates at the arm tips
Units: radius 1 = latent side 64 (the first plate). R = n / 64.
"""
import math

import numpy as np

S3 = math.sqrt(3.0)
DX = 0.004                       # wedge image pixel
XM = 4.35                        # wedge image extent in x (final radius 4 + margin)
YM = XM * math.tan(math.radians(30)) + 0.05
NWX, NWY = int(XM / DX) + 2, int(YM / DX) + 2


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


# ------------------------------------------------------------------ state from size
def gens(n):
    """generation weights for latent side n."""
    return dict(g1=clamp((n - 64.5) / 3.0), g2=clamp((n - 86) / 14), g3=clamp((n - 116) / 24),
                g4=clamp((n - 158) / 30), g5=clamp((n - 196) / 60))


def stage(n, sharp=1.0, fin=0.0):
    d = gens(n)
    d.update(R=n / 64.0, n=n, sharp=sharp, fin=fin)
    return d


# ------------------------------------------------------------------ feature list (one wedge)
ARM_A = [1.15, 1.5, 1.85, 2.2, 2.55, 2.9, 3.22, 3.5]
RNG_SEED = 5


def _rot(phi):
    return math.cos(math.radians(phi)), math.sin(math.radians(phi))


def _clip_len(x0, y0, phi, L, max_deg=29.0):
    """shorten a segment so its end stays inside the wedge (angle <= max_deg, y >= -0.01)."""
    c, s = _rot(phi)
    for _ in range(40):
        x1, y1 = x0 + L * c, y0 + L * s
        if math.degrees(math.atan2(y1, max(x1, 1e-6))) <= max_deg and y1 >= -0.02:
            return L
        L *= 0.9
    return 0.0


def features(st):
    """list of capsules (x0, y0, x1, y1, w0, w1, thick, ridge) in the wedge, for state st."""
    R, g1, g2, g3, g4, g5 = st["R"], st["g1"], st["g2"], st["g3"], st["g4"], st["g5"]
    caps = []
    # 1 main arm
    if R > 1.004:
        wa = lambda x: 0.165 - 0.016 * (x - 0.8)                         # noqa: E731  taper
        k1 = 0.4 + 0.6 * g1
        w1 = wa(R) * k1
        caps.append((0.72, 0.0, max(0.73, R - w1), 0.0, wa(0.75) * k1, w1, 0.060, 0.030))
    rnd = np.random.default_rng(RNG_SEED)
    for k, a in enumerate(ARM_A):
        Lk = min(0.62 * a, 0.85 * (4.0 - a))
        L = min(Lk, 0.85 * (R - a - 0.02)) * g2
        jit = rnd.uniform(-0.03, 0.03, 64)
        if L <= 0.01:
            continue
        c, s = _rot(60)
        wb = 0.072 - 0.004 * k
        caps.append((a, 0.0, a + L * c, L * s, wb, wb * 0.75, 0.046, 0.016))
        # 3 sub-branches on the side branch
        for m, u in enumerate((0.34, 0.58, 0.8)):
            sp = u * Lk
            if sp > L - 0.06:
                continue
            bx, by = a + sp * c, sp * s
            for phi, kk in ((0, 0.34), (120, 0.26)):
                ell = min(kk * Lk, 0.9 * (L - sp)) * g3 * (1 + jit[m * 2 + (phi > 0)])
                ell = _clip_len(bx, by, phi, ell)
                if ell > 0.01:
                    cc, ss = _rot(phi)
                    caps.append((bx, by, bx + ell * cc, by + ell * ss, 0.036, 0.026, 0.036, 0.010))
                    # 4 frost needles on the sub-branch (two directions, every 0.09)
                    if g4 > 0:
                        for q in range(1, 6):
                            t = 0.09 * q
                            if t > ell - 0.02:
                                break
                            px, py = bx + t * cc, by + t * ss
                            for dphi in (60, -60):
                                ln = min(0.12, 0.55 * (ell - t) + 0.02) * g4 * (1 + jit[(10 + q * 2 + (dphi > 0)) % 64])
                                ln = _clip_len(px, py, phi + dphi, ln)
                                if ln > 0.01:
                                    c2, s2 = _rot(phi + dphi)
                                    caps.append((px, py, px + ln * c2, py + ln * s2, 0.020, 0.013, 0.026, 0.0))
        # 4 frost needles along the side branch itself, outer part
        if g4 > 0:
            for q in range(1, 30):
                sp = 0.1 * q + 0.05
                if sp > L - 0.03:
                    break
                if sp < 0.25 * Lk:
                    continue
                px, py = a + sp * c, sp * s
                for phi in (0, 120):
                    ln = min(0.15, 0.4 * (L - sp) + 0.04) * g4 * (1 + jit[(30 + q) % 64])
                    ln = _clip_len(px, py, phi, ln)
                    if ln > 0.01:
                        c2, s2 = _rot(phi)
                        caps.append((px, py, px + ln * c2, py + ln * s2, 0.022, 0.014, 0.028, 0.0))
    # 3 short twigs on the main arm between the side branches
    for k in range(len(ARM_A) - 1):
        a = 0.5 * (ARM_A[k] + ARM_A[k + 1])
        if a > R - 0.12:
            break
        ell = min(0.2, 0.5 * (R - a)) * g3
        ell = _clip_len(a, 0.0, 60, ell)
        if ell > 0.01:
            c, s = _rot(60)
            caps.append((a, 0.0, a + ell * c, ell * s, 0.034, 0.024, 0.034, 0.008))
    # 4 frost on the outer arm, beyond the last side branch
    if g4 > 0:
        x = max(ARM_A[-1] + 0.1, 0.0)
        while x < R - 0.18:
            ln = 0.11 * g4
            c, s = _rot(60)
            caps.append((x, 0.0, x + ln * c, ln * s, 0.022, 0.014, 0.028, 0.0))
            x += 0.1
    return caps


# ------------------------------------------------------------------ height field in the wedge
def _edge(inside, e):
    """rounded edge profile: 0 outside, sqrt ramp over e, 1 inside."""
    return np.sqrt(np.clip(inside / e, 0.0, 1.0))


def _sd_hex(px, py, rc):
    """signed distance to a hexagon with circumradius rc, corner on +x, for points in the wedge."""
    qx, qy = px - rc, py
    ex, ey = -0.5, S3 / 2
    t = np.clip(qx * ex + qy * ey, 0.0, rc)
    dx, dy = qx - t * ex, qy - t * ey
    d = np.sqrt(dx * dx + dy * dy)
    sgn = np.sign(px * (S3 / 2) + py * 0.5 - rc * (S3 / 2))
    return d * np.where(sgn == 0, 1, sgn)


_WX = (np.arange(NWX) * DX).astype(np.float32)
_WY = (np.arange(NWY) * DX).astype(np.float32)


def wedge_height(st):
    """thickness image (NWY, NWX) of the wedge for state st."""
    H = np.zeros((NWY, NWX), np.float32)
    s = st["sharp"]
    # 0 plate (only near the centre: bbox radius 1.1)
    nx, ny = int(1.12 / DX), int(0.62 / DX)
    X, Y = np.meshgrid(_WX[:nx], _WY[:ny])
    rr = 0.62 * (1 - s) + 0.03 * s
    sd = _sd_hex(X, Y, 1.0 - rr) - rr
    th = 0.050 + 0.020 * s
    s2 = ease((s - 0.35) / 0.65)
    det = (0.024 * np.exp(-(_sd_hex(X, Y, 0.60) / 0.022) ** 2)                   # raised inner hexagon ring
           + 0.020 * _edge(-_sd_hex(X, Y, 0.30), 0.02)                            # central plateau
           + 0.022 * np.exp(-(Y / 0.028) ** 2) * (X < 0.98))                       # ribs to the corners
    H[:ny, :nx] = _edge(-sd, 0.045) * (th + s2 * det)
    # capsules
    for (x0, y0, x1, y1, w0, w1, thk, rdg) in features(st):
        wmax = max(w0, w1)
        i0 = max(0, int((min(x0, x1) - wmax) / DX) - 1)
        i1 = min(NWX, int((max(x0, x1) + wmax) / DX) + 2)
        j0 = max(0, int((min(y0, y1) - wmax) / DX) - 1)
        j1 = min(NWY, int((max(y0, y1) + wmax) / DX) + 2)
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(_WX[i0:i1], _WY[j0:j1])
        bx, by = x1 - x0, y1 - y0
        L2 = bx * bx + by * by + 1e-12
        t = np.clip(((X - x0) * bx + (Y - y0) * by) / L2, 0, 1)
        dxx, dyy = X - (x0 + t * bx), Y - (y0 + t * by)
        d = np.sqrt(dxx * dxx + dyy * dyy)
        w = w0 + t * (w1 - w0)
        h = _edge(w - d, np.minimum(w, 0.03)) * thk
        if rdg > 0:
            h = h + rdg * np.clip(1 - (d / (0.4 * w)) ** 2, 0, 1)
        sub = H[j0:j1, i0:i1]
        np.maximum(sub, h.astype(np.float32), out=sub)
    # 4 small hexagon plates at the arm tip (frost stage)
    if st["g4"] > 0.3 and st["R"] > 2.5:
        R = st["R"]
        rc = 0.17 * ease((st["g4"] - 0.3) / 0.7)
        cx = R - 0.13
        i0, i1 = max(0, int((cx - rc - 0.05) / DX)), min(NWX, int((cx + rc + 0.05) / DX) + 1)
        j1 = min(NWY, int((rc + 0.05) / DX) + 1)
        X, Y = np.meshgrid(_WX[i0:i1], _WY[:j1])
        # local fold of the small hexagon about its own centre (6-fold): use |angle| folding
        lx, ly = X - cx, Y
        r = np.sqrt(lx * lx + ly * ly)
        a = np.mod(np.arctan2(ly, lx), math.pi / 3)
        a = np.minimum(a, math.pi / 3 - a)
        hx, hy = r * np.cos(a), r * np.sin(a)
        sdh = _sd_hex(hx, hy, max(rc, 1e-3))
        h = (_edge(-sdh, 0.025) * 0.034 + 0.012 * np.exp(-(hy / 0.02) ** 2) * (sdh < 0)).astype(np.float32)
        sub = H[:j1, i0:i1]
        np.maximum(sub, h, out=sub)
    return H


# ------------------------------------------------------------------ full grid: fold + bilinear gather
class Grid:
    """fixed square grid of N x N vertices over [-ext, ext]^2 with precomputed fold + bilinear weights."""

    def __init__(self, N, ext):
        self.N, self.ext = N, ext
        v = np.linspace(-ext, ext, N).astype(np.float32)
        X, Y = np.meshgrid(v, v, indexing="xy")              # X[j, i] = v[i]
        self.X, self.Y = X, Y
        r = np.sqrt(X * X + Y * Y)
        th = np.mod(np.arctan2(Y, X), math.pi / 3)
        th = np.minimum(th, math.pi / 3 - th)
        fx, fy = r * np.cos(th) / DX, r * np.sin(th) / DX
        fx = np.clip(fx, 0, NWX - 1.001)
        fy = np.clip(fy, 0, NWY - 1.001)
        i0, j0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        ax, ay = (fx - i0).astype(np.float32), (fy - j0).astype(np.float32)
        self.k00 = (j0 * NWX + i0).ravel()
        self.ax, self.ay = ax.ravel(), ay.ravel()
        self.r = r

    def height(self, Hw):
        f = Hw.ravel()
        k = self.k00
        ax, ay = self.ax, self.ay
        h = (f[k] * (1 - ax) + f[k + 1] * ax) * (1 - ay) + (f[k + NWX] * (1 - ax) + f[k + NWX + 1] * ax) * ay
        return h.reshape(self.N, self.N)


def mesh_arrays(grid, h, zscale=1.0, hmin=1e-4):
    """closed thin-plate mesh from the thickness grid: verts (V, 3) float32, quads (F, 4) int32, plus per-vertex
    thickness (V,) for shading. Top at +h/2, bottom at -h/2, rim vertices (h = 0) shared."""
    act = h > hmin
    qa = act[:-1, :-1] | act[1:, :-1] | act[:-1, 1:] | act[1:, 1:]
    used = np.zeros_like(act)
    used[:-1, :-1] |= qa
    used[1:, :-1] |= qa
    used[:-1, 1:] |= qa
    used[1:, 1:] |= qa
    N = grid.N
    top = -np.ones(N * N, np.int64)
    uf = used.ravel()
    nu = int(uf.sum())
    top[uf] = np.arange(nu)
    bot = top.copy()
    bmask = (used & act).ravel()
    nb = int(bmask.sum())
    bot[bmask] = nu + np.arange(nb)
    hx = h.ravel() * zscale
    xs, ys = grid.X.ravel(), grid.Y.ravel()
    V = np.empty((nu + nb, 3), np.float32)
    V[:nu, 0], V[:nu, 1], V[:nu, 2] = xs[uf], ys[uf], 0.5 * hx[uf]
    V[nu:, 0], V[nu:, 1], V[nu:, 2] = xs[bmask], ys[bmask], -0.5 * hx[bmask]
    T = np.concatenate([hx[uf], hx[bmask]])
    jj, ii = np.nonzero(qa)
    a = jj * N + ii
    b, c, d = a + 1, a + N + 1, a + N
    Ft = np.stack([top[a], top[b], top[c], top[d]], 1)
    Fb = np.stack([bot[a], bot[d], bot[c], bot[b]], 1)
    F = np.concatenate([Ft, Fb]).astype(np.int32)
    return V, F, T
