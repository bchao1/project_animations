"""Spectral Tracing concept clips C2 and C3 (rows C2, C3 of concepts_storyboard.md), v2 (2026-12-06).

v2 changes from v1 (coordinator review of the v1 finals; C2 is unchanged and not re-rendered):
- C3: in v1 SPEED-3 reaches full size first (step 37 vs our step 47), so it looked ahead. Under each grid a running
  "compute so far" bar now grows left to right (the track is 100% = the full-res run, 50 steps at n = 256), with the
  value "X% of full-res compute" (SPEED-3 white, ours amber). It is accumulated step by step with the per-step FLOP
  model of the paper (x_clips_v6.cost: F(n) = aT + bT², T = (n/2)² + 512, relative to n = 256), which reproduces
  sfs_v3.json's climber shares from the two schedules: ours 17.2%, SPEED-3 34.7%. SPEED's bar races ahead after each
  pop. At the end a purple line under ours gives the ratio of the two drawn totals ("≈2× less compute than 2× stages"
  when it rounds to 2.0, else the true ratio).
- C3: the pop is softer (overshoot 2.2 -> 1.2, white flash 0.4 -> 0.25). Panels sit higher (y 0.55, side 4.2) to
  make room for the bars; the "toy" label moves under the left column.

v1 (2026-12-06):

C2_TwoViews  Left: a toy token grid over the climber (cinematic prompt 14; each token is the mean color of its pixels in
             our final image). Right: the 2D log power spectrum of the same image (real FFT, centered, paper RdBu_r
             colors) with an amber ring of radius n/2: the frequencies a latent of side n can hold. The grid follows
             our real schedule on the climber. Each added row + column of tokens (amber "zipper teeth") grows the disc
             by one band (amber), so the two views move together. Counts: "N of 16,384 tokens" and
             "frequencies up to n/2 of 128", both from the real schedule.
C3_Zipper    Two copies of the grid on the climber, one shared step clock (not shown). Left "2× stages" = SPEED-3's
             schedule (latent 64, 128, 256; the jumps at steps 28 and 37): at each jump every token splits into four at
             once (per-group split with a pop). Right "Spectral Tracing" = our real schedule on the climber: rows and
             columns slide in a few at a time (a zipper) while the image stays steady. Both counts name the total.
             No speedups at the end: the data has no SPEED-3 wall time for the climber (sfs_v3.json "fig3" holds SPEED-3
             times only for prompts 40, 66, 8, 79).

Toy grid vs real counts. The real latent at 2K has side n = 256, i.e. (n/2)² = 128 × 128 = 16,384 image tokens (2×2
patches); too many to draw. The toy grid is the token grid at 1/4 scale per side: toy side t = round(n/2 / 4)
(half up), so 32 × 32 toy squares stand for 128 × 128 tokens and one toy square is about 4 × 4 = 16 tokens. Our schedule
n/2 = 32, 37, 39, 42, 46, 51, 55, 66, 78, 90, 107, 128 becomes t = 8, 9, 10, 11, 12, 13, 14, 17, 20, 23, 27, 32;
SPEED-3's 32, 64, 128 becomes 8, 16, 32 (exact). The rounding is at most half a toy row (2 real rows). On screen the
counts and the ring radius always show the real values ((n/2)² tokens, n/2 frequencies); a small dim "toy" label says
the squares are a toy. The ring radius is the real n/2 in units of the full spectrum radius 128.

Data: data/sfs_v3.npz (ours_14 = our per-step latent side on the climber, speed3 = SPEED-3's per-step side),
data/capture_v3/14/final.png (our final 2048² image of the climber; tokens and spectrum).

Engine: tokens are house rounded squares (radius min(0.1·side, 0.03), one constant gap of 0.2 cell), drawn from numpy
every frame (a pool of VMobjects whose bezier points are set directly), so a zipper or a split moves every token on its
own path with no whole-grid morph.

    ./render_clips.sh l x_concepts_b_v2.py C2_TwoViews C3_Zipper    (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, data)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

FIN14 = os.path.join(CAP, "14", "final.png")          # our final image of the climber (cont_mode, 2048²)
TOTAL = TOK(NF)                                        # 16,384 tokens at full res
SCALE = 4                                              # toy grid: 1/4 of the rows and columns
AMB_RGB = hexrgb(AMB)
KAPPA = 0.5523


def toy(half):
    """real tokens per side (n/2) -> toy squares per side, rounded half up."""
    return int(np.floor(half / SCALE + 0.5))


def fmt_tok(half):
    return f"{half * half:,} of {TOTAL:,} tokens"


# ------------------------------------------------------------------ mean colors of the climber per toy size
_COLS = {}


def colors(t):
    if t not in _COLS:
        from PIL import Image
        if "src" not in _COLS:
            _COLS["src"] = Image.open(FIN14).convert("RGB")
        _COLS[t] = np.asarray(_COLS["src"].resize((t, t), Image.BOX), float) / 255.0
    return _COLS[t]


# ------------------------------------------------------------------ token pool (numpy-driven rounded squares)
def rr_points(x0, y0, x1, y1):
    """bezier points (K, 32, 3) of K rounded rectangles, corner radius min(0.1 * short side, 0.03)."""
    r = np.minimum(0.1 * np.minimum(x1 - x0, y1 - y0), 0.03)
    k = KAPPA * r
    z = np.zeros_like(x0)

    def P(x, y):
        return np.stack([x, y, z], -1)

    def line(a, b):
        return [a, a + (b - a) / 3, a + 2 * (b - a) / 3, b]

    segs = []
    segs += line(P(x0 + r, y1), P(x1 - r, y1))
    segs += [P(x1 - r, y1), P(x1 - r + k, y1), P(x1, y1 - r + k), P(x1, y1 - r)]
    segs += line(P(x1, y1 - r), P(x1, y0 + r))
    segs += [P(x1, y0 + r), P(x1, y0 + r - k), P(x1 - r + k, y0), P(x1 - r, y0)]
    segs += line(P(x1 - r, y0), P(x0 + r, y0))
    segs += [P(x0 + r, y0), P(x0 + r - k, y0), P(x0, y0 + r - k), P(x0, y0 + r)]
    segs += line(P(x0, y0 + r), P(x0, y1 - r))
    segs += [P(x0, y1 - r), P(x0, y1 - r + k), P(x0 + r - k, y1), P(x0 + r, y1)]
    return np.stack(segs, 1)


class Pool(VGroup):
    def __init__(self, n):
        super().__init__(*[VMobject(fill_color=BLACK, fill_opacity=1, stroke_width=0) for _ in range(n)])
        for m in self.submobjects:
            m.points = np.zeros((32, 3))

    def draw(self, rects, cols):
        """rects (K, 4) = x0, y0, x1, y1 in scene units; cols (K, 3) in 0..1. Unused tokens are hidden."""
        rects = np.asarray(rects, float).reshape(-1, 4)
        ok = (rects[:, 2] - rects[:, 0] > 0.004) & (rects[:, 3] - rects[:, 1] > 0.004)
        rects, cols = rects[ok], np.asarray(cols, float).reshape(-1, 3)[ok]
        pts = rr_points(*rects.T) if len(rects) else np.zeros((0, 32, 3))
        for i, m in enumerate(self.submobjects):
            if i < len(rects):
                m.points = pts[i]
                m.fill_rgbas = np.array([[*np.clip(cols[i], 0, 1), 1.0]])
            elif m.fill_rgbas[0, 3] > 0 or m.points.size:
                m.points = np.zeros((0, 3))
                m.fill_rgbas = np.array([[0.0, 0.0, 0.0, 0.0]])


# ------------------------------------------------------------------ grid layouts (unit square, y down)
def spread(m, T, off):
    """m distinct new indices spread over T cells (zipper seams), shifted by off in [0, 1)."""
    out = sorted({int(np.clip(np.floor((j + off) * T / m), 0, T - 1)) for j in range(m)})
    j = 0
    while len(out) < m:                                  # rare duplicates: fill the first free index
        if j not in out:
            out.append(j)
        j += 1
    return sorted(out)


def zip_axis(t, T, new, p):
    """t cells -> T cells with new cells at indices `new`: starts, widths, old index (-1 = new) per new cell."""
    isnew = np.zeros(T, bool)
    isnew[new] = True
    w = np.where(isnew, p / T, (1 - p) / t + p / T)
    old = np.full(T, -1)
    old[~isnew] = np.arange(t)
    return np.concatenate([[0], np.cumsum(w)[:-1]]), w, old


def glow(p):
    """amber share of the new teeth: full until p = 0.35, then fades to the image color at p = 1."""
    q = np.clip((p - 0.35) / 0.65, 0, 1)
    return 1 - q * q * (3 - 2 * q)


def zipper_state(t, T, p, roff, coff, g=None):
    """rects (unit square) and colors of a zipper move t -> T at progress p (0..1)."""
    m = T - t
    rs, rw, ro = zip_axis(t, T, spread(m, T, roff), p)
    cs, cw, co = zip_axis(t, T, spread(m, T, coff), p)
    gap = 0.2 * ((1 - p) / t + p / T)
    ca, cb = colors(t), colors(T)
    R, C = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    x0 = cs[C] + gap / 2
    x1 = cs[C] + cw[C] - gap / 2
    y0 = rs[R] + gap / 2
    y1 = rs[R] + rw[R] - gap / 2
    new = (ro[R] < 0) | (co[C] < 0)
    oc = ca[np.clip(ro[R], 0, t - 1), np.clip(co[C], 0, t - 1)]
    col = np.where(new[..., None], cb, (1 - p) * oc + p * cb)
    g = glow(p) if g is None else g
    col = np.where(new[..., None], g * AMB_RGB + (1 - g) * col, col)
    return np.stack([x0, y0, x1, y1], -1).reshape(-1, 4), col.reshape(-1, 3)


def _static(t):
    c = 1.0 / t
    g = 0.2 * c
    R, C = np.meshgrid(np.arange(t), np.arange(t), indexing="ij")
    rect = np.stack([C * c + g / 2, R * c + g / 2, (C + 1) * c - g / 2, (R + 1) * c - g / 2], -1)
    return rect.reshape(-1, 4), colors(t).reshape(-1, 3)


def back_out(x, s=1.2):
    x = np.clip(x, 0, 1) - 1
    return x * x * ((s + 1) * x + s) + 1


def split_state(t, p):
    """every token of a t-grid splits into its 2 x 2 children (per group), p in 0..1 with a pop (overshoot)."""
    T = 2 * t
    q = back_out(p)
    cp, cc = 1.0 / t, 1.0 / T
    gp, gc = 0.2 * cp, 0.2 * cc
    R, C = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    pi, pj = R // 2, C // 2
    a = np.stack([pj * cp + gp / 2, pi * cp + gp / 2, (pj + 1) * cp - gp / 2, (pi + 1) * cp - gp / 2], -1)
    b = np.stack([C * cc + gc / 2, R * cc + gc / 2, (C + 1) * cc - gc / 2, (R + 1) * cc - gc / 2], -1)
    # each child grows from the parent's centre side: start as the whole parent, end as its quadrant
    rect = (1 - q) * a + q * b
    ca, cb = colors(t)[pi, pj], colors(T)
    w = float(np.clip(p * 1.6, 0, 1))
    col = (1 - w) * ca + w * cb
    flash = float(np.exp(-((p - 0.25) / 0.18) ** 2)) * 0.25    # a brief white flash: the pop
    col = (1 - flash) * col + flash * 1.0
    return rect.reshape(-1, 4), col.reshape(-1, 3)


def to_scene(rect, center, S):
    """unit-square rects (x right, y down) -> scene rects inside a square of side S at center."""
    r = np.asarray(rect, float)
    x0 = center[0] - S / 2 + r[:, 0] * S
    x1 = center[0] - S / 2 + r[:, 2] * S
    y1 = center[1] + S / 2 - r[:, 1] * S
    y0 = center[1] + S / 2 - r[:, 3] * S
    return np.stack([x0, y0, x1, y1], -1)


def label(s, x, base_y, size=26, color=WHITE):
    """a label whose baseline sits at base_y (labels with and without descenders line up across panels)."""
    t = tx(s, size, color)
    depth = tx("xp", size).height - tx("x", size).height if any(c in s for c in "gjpqy") else 0.0
    return t.move_to([x, base_y - depth + t.height / 2, 0])


class Swap(VGroup):
    """a text that is rebuilt only when its string changes (counts change instantly)."""

    def __init__(self, fn, place, size=28, color=AMB):
        super().__init__()
        self.fn, self.place, self.size, self.color, self.s = fn, place, size, color, None
        self.refresh()
        self.add_updater(lambda m, dt: m.refresh())

    def refresh(self):
        s = self.fn()
        if s != self.s:
            self.s = s
            t = self.place(tx(s, self.size, self.color))
            if self.submobjects:                 # keep the same child: the play() moving list holds it
                self.submobjects[0].become(t)
            else:
                self.add(t)
        return self


# ------------------------------------------------------------------ real schedules (toy events)
OURS_H = (np.asarray(Z["ours_14"], int) // 2)          # n/2 per step, steps 0..49 (0-based)
S3_H = (np.asarray(Z["speed3"], int) // 2)
EV_OURS = [(i, int(OURS_H[i - 1]), int(OURS_H[i])) for i in range(1, N) if OURS_H[i] != OURS_H[i - 1]]
EV_S3 = [(i, int(S3_H[i - 1]), int(S3_H[i])) for i in range(1, N) if S3_H[i] != S3_H[i - 1]]
assert [e[0] for e in EV_S3] == [27, 36] and all(b == 2 * a for _, a, b in EV_S3)


# ------------------------------------------------------------------ 2D spectrum of the climber
def logpower2d(path=FIN14, side=NF):
    """real FFT of the grey image at 256² (Hann window, 5 × 5 smoothing), centred; log10 power, NaN outside r > 128."""
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L").resize((side, side), Image.LANCZOS), float) / 255.0
    g -= g.mean()
    g *= np.outer(np.hanning(side), np.hanning(side))
    pw = np.abs(np.fft.fftshift(np.fft.fft2(g, norm="ortho"))) ** 2
    pp = np.pad(pw, 2, mode="wrap")
    pw = sum(pp[2 + dy:2 + dy + side, 2 + dx:2 + dx + side] for dy in range(-2, 3) for dx in range(-2, 3)) / 25.0
    f = np.arange(-side // 2, side // 2)
    r = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    lp = np.log10(np.maximum(pw, 1e-30))
    lp[r > side // 2] = np.nan
    return lp, r


class SpecDisc:
    """the 2D log power in RdBu_r (red = strong, blue = weak); frequencies outside radius R (in rings) are dimmed;
    the band between R_old and R glows amber while it is added. Upsampled 2x per axis for a smooth edge."""
    UP = 2

    def __init__(self, center, S):
        lp, r = logpower2d()
        ok = ~np.isnan(lp)
        lo, hi = np.percentile(lp[ok], 1.0), np.percentile(lp[ok], 99.7)
        t = np.clip((np.nan_to_num(lp, nan=lo) - lo) / (hi - lo), 0, 1)
        rgb = LUT[np.round(t * 255).astype(int)]
        rgb[~ok] = 0.0
        U = self.UP
        self.rgb = np.repeat(np.repeat(rgb, U, 0), U, 1)
        f = (np.arange(NF * U) + 0.5) / U - NF / 2
        self.r = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
        self.out = self.r > NF / 2
        self.center, self.S = np.array(center, float), S
        self.im = ImageMobject(self.px(32.0))
        self.im.height = S
        self.im.move_to(self.center)

    def px(self, R, band=None, g=0.0):
        a = self.rgb.copy()
        dim = self.r > R
        a[dim] *= 0.22
        if band is not None and g > 0:
            m = (self.r > band[0]) & (self.r <= band[1])
            a[m] = (1 - 0.85 * g) * a[m] + 0.85 * g * AMB_RGB
        a[self.out] = 0.0
        return rgba(a)

    def ring(self, R):
        rad = max(0.01, R / (NF / 2) * self.S / 2)
        c = Circle(radius=rad).move_to(self.center)
        return VGroup(c.copy().set_stroke(BLACK, 8).set_fill(opacity=0), c.set_stroke(AMB, 4).set_fill(opacity=0))


# ================================================================== C2
class C2_TwoViews(Scene):
    """Left the toy token grid, right the 2D spectrum with the amber ring at n/2; our real schedule on the climber."""
    S = 4.4
    A = np.array([-3.4, 0.3, 0])
    B = np.array([3.4, 0.3, 0])

    def construct(self):
        S, A, B = self.S, self.A, self.B
        # moves: one toy row + column each; (t, ring from, ring to, real half-side after the event, first move of event)
        moves = []
        for _, h0, h1 in EV_OURS:
            t0, t1 = toy(h0), toy(h1)
            for j in range(t1 - t0):
                moves.append((t0 + j, h0 + (h1 - h0) * j / (t1 - t0), h0 + (h1 - h0) * (j + 1) / (t1 - t0), h1, j == 0))
        # timing: the first growth slow, then faster as the schedule speeds up (no step counter on screen)
        dur, gapt = [], []
        for k, mv in enumerate(moves):
            ev = sum(1 for m in moves[:k + 1] if m[4]) - 1      # event index 0..10
            if ev == 0:
                d, g = 0.8, 1.0
            elif ev <= 5:
                d, g = 0.45, 0.3
            else:
                d, g = 0.24, 0.04 if not (k + 1 < len(moves) and moves[k + 1][4]) else 0.3
            dur.append(d)
            gapt.append(g)
        T0 = 1.6
        starts = T0 + np.concatenate([[0], np.cumsum(np.array(dur) + np.array(gapt))[:-1]])
        T_end = float(starts[-1] + dur[-1])
        rng = np.random.default_rng(14)
        offs = rng.random((len(moves), 2))

        clock = ValueTracker(0.0)

        def state():
            T = clock.get_value()
            k = int(np.searchsorted(starts, T, side="right")) - 1
            if k < 0:
                return _static(8), 32.0, None, 0.0, 16
            t, r0, r1, h, _ = moves[k]
            p = float(np.clip((T - starts[k]) / dur[k], 0, 1))
            e = p * p * (3 - 2 * p)
            # amber on the new teeth and the new band: on while they open, then fades over the pause after the move
            tail = min(0.5, gapt[k])
            g = 1.0 if p < 1 else float(np.clip(1 - (T - starts[k] - dur[k]) / max(tail, 1e-3), 0, 1))
            if tail < 0.1:
                g = glow(e)                                   # fast moves: the fade happens inside the move
            vis = float(np.clip(e / 0.3, 0, 1))
            rect, col = zipper_state(t, t + 1, e, *offs[k], g=g)
            return (rect, col), r0 + (r1 - r0) * e, (r0, r1), g * vis, h

        pool = Pool(TOY_MAX * TOY_MAX)
        sd = SpecDisc(B, S)

        def upd_pool(m, dt=0):
            (rect, col), *_ = state()
            m.draw(to_scene(rect, A, S), col)

        def upd_spec(m, dt=0):
            _, R, band, g, _ = state()
            m.pixel_array = sd.px(R, band, g)

        upd_pool(pool)
        ring = always_redraw(lambda: sd.ring(state()[1]))

        def half_now():
            T = clock.get_value()
            k = int(np.searchsorted(starts, T, side="right")) - 1
            if k < 0:
                return 32
            j = k
            while not moves[j][4]:
                j -= 1
            return moves[j][3]                               # counts jump to the real value when an event starts

        cnt_l = Swap(lambda: fmt_tok(half_now()), lambda m: m.next_to(A + DOWN * S / 2, DOWN, buff=0.28))
        cnt_r = Swap(lambda: f"frequencies up to {half_now()} of {NF // 2}",
                     lambda m: m.next_to(B + DOWN * S / 2, DOWN, buff=0.28))
        lab_l = label("latent tokens", A[0], A[1] + S / 2 + 0.27)
        lab_r = label("2D spectrum", B[0], B[1] + S / 2 + 0.27)
        toy_l = tx("toy grid: 1 square ≈ 4 × 4 tokens", 18, DIM).next_to(cnt_l, DOWN, buff=0.16)
        self.add(pool, sd.im, ring, lab_l, lab_r, cnt_l, cnt_r, toy_l)
        pool.add_updater(upd_pool)
        sd.im.add_updater(upd_spec)
        self.wait(T0)
        clock.set_value(T0)
        self.play(clock.animate.set_value(T_end + 0.01), run_time=T_end - T0, rate_func=linear)
        self.wait(2.4)


TOY_MAX = toy(NF // 2)


# ================================================================== C3
class C3_Zipper(Scene):
    """Two grids on the climber, one step clock. Left: SPEED-3's 2x stages (every token splits into four at once).
    Right: our schedule (rows and columns slide in a few at a time). v2: a running compute bar under each grid."""
    S = 4.2
    A = np.array([-3.4, 0.55, 0])
    B = np.array([3.4, 0.55, 0])
    SPEED_W = "#E0E0E0"

    def construct(self):
        S, A, B = self.S, self.A, self.B
        T0, FAST, SLOW = 1.4, 0.06, 0.25           # poster hold; seconds per step before / from our first growth
        first = EV_OURS[0][0]
        tstep = np.array([T0 + FAST * min(i, first) + SLOW * max(0, i - first) for i in range(N + 1)])
        rng = np.random.default_rng(3)

        # our zipper moves: one per event, all its rows and columns at once, within one step
        zmoves = []
        for i, h0, h1 in EV_OURS:
            d = 0.6 if i == first else 0.9 * SLOW
            zmoves.append((tstep[i], d, toy(h0), toy(h1), *rng.random(2), h1))
        smoves = [(tstep[i], 0.5, toy(h0), h1) for i, h0, h1 in EV_S3]

        # compute so far: per-step FLOP model relative to a full-res step, summed and divided by the 50 full-res steps
        c_s3 = np.array([cost(2 * h) for h in S3_H]) / N
        c_ours = np.array([cost(2 * h) for h in OURS_H]) / N
        tot_s3, tot_ours = float(c_s3.sum()), float(c_ours.sum())
        cum_s3 = np.concatenate([[0], np.cumsum(c_s3)])
        cum_ours = np.concatenate([[0], np.cumsum(c_ours)])
        sh = PM[RUN]["compute"]
        assert abs(tot_s3 - sh["speed3"]) < 1e-4 and abs(tot_ours - sh["ours"]) < 1e-4, (tot_s3, tot_ours, sh)

        clock = ValueTracker(0.0)

        def done(cum):
            """compute so far at the clock: steps fill one by one, each over its own clock interval."""
            T = clock.get_value()
            k = int(np.clip(np.searchsorted(tstep, T, side="right") - 1, 0, N))
            if k >= N:
                return float(cum[N])
            f = float(np.clip((T - tstep[k]) / (tstep[k + 1] - tstep[k]), 0, 1))
            return float(cum[k] + f * (cum[k + 1] - cum[k]))

        def ours():
            T = clock.get_value()
            k = max([j for j, m in enumerate(zmoves) if m[0] <= T], default=-1)
            if k < 0:
                return _static(toy(OURS_H[0])), int(OURS_H[0])
            t0, d, ta, tb, ro, co, h = zmoves[k]
            p = (T - t0) / d
            if p >= 1:
                return _static(tb), h
            e = p * p * (3 - 2 * p)
            return zipper_state(ta, tb, e, ro, co), h

        def speed():
            T = clock.get_value()
            k = max([j for j, m in enumerate(smoves) if m[0] <= T], default=-1)
            if k < 0:
                return _static(toy(S3_H[0])), int(S3_H[0])
            t0, d, ta, h = smoves[k]
            p = (T - t0) / d
            if p >= 1:
                return _static(2 * ta), h
            return split_state(ta, p), h

        pl, pr = Pool(TOY_MAX * TOY_MAX), Pool(TOY_MAX * TOY_MAX)
        pl.add_updater(lambda m, dt: m.draw(to_scene(speed()[0][0], A, S), speed()[0][1]))
        pr.add_updater(lambda m, dt: m.draw(to_scene(ours()[0][0], B, S), ours()[0][1]))
        pl.update(0)
        pr.update(0)
        lab_l = label("2× stages", A[0], A[1] + S / 2 + 0.27)
        lab_r = label("Spectral Tracing", B[0], B[1] + S / 2 + 0.27, color=AMB)
        cnt_l = Swap(lambda: fmt_tok(speed()[1]), lambda m: m.next_to(A + DOWN * S / 2, DOWN, buff=0.25))
        cnt_r = Swap(lambda: fmt_tok(ours()[1]), lambda m: m.next_to(B + DOWN * S / 2, DOWN, buff=0.25))

        # the compute bars: dim track = 100% (the full-res run), bar grows left to right at full height
        BY, BH = A[1] - S / 2 - 0.98, 0.17

        def bar(c, cum, color):
            x0 = c[0] - S / 2
            track = Rectangle(width=S, height=BH, stroke_width=0, fill_color="#3A3A3A", fill_opacity=1).move_to([c[0], BY, 0])
            b = always_redraw(lambda: Rectangle(width=max(1e-3, S * done(cum)), height=BH, stroke_width=0,
                                                fill_color=color, fill_opacity=1).move_to([x0, BY, 0], aligned_edge=LEFT))
            val = Swap(lambda: f"{100 * done(cum):.1f}% of full-res compute",
                       lambda m: m.next_to([c[0], BY - BH / 2, 0], DOWN, buff=0.16), size=24, color=color)
            return track, b, val

        tl, bl, vl = bar(A, cum_s3, self.SPEED_W)
        tr, br, vr = bar(B, cum_ours, AMB)
        toy_t = tx("toy grids: 1 square ≈ 4 × 4 tokens", 18, DIM).next_to(vl, DOWN, buff=0.3)
        self.add(pl, pr, lab_l, lab_r, cnt_l, cnt_r, tl, tr, bl, br, vl, vr, toy_t)
        self.wait(T0)
        clock.set_value(T0)
        T_end = float(tstep[N] + 0.05)
        self.play(clock.animate.set_value(T_end), run_time=T_end - T0, rate_func=linear)
        for m in (pl, pr, bl, br, vl, vr, cnt_l, cnt_r):
            m.clear_updaters()
        self.wait(0.7)

        # the earned number: the ratio of the two drawn totals
        r = tot_s3 / tot_ours
        rs = "2" if round(r, 1) == 2.0 else f"{r:.1f}"
        spd = tx(f"≈{rs}× less compute than 2× stages", 26, SPD_C, bold=True).next_to(vr, DOWN, buff=0.26)
        self.add(spd)
        self.wait(2.6)
