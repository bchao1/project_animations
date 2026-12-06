"""Spectral Tracing concept clips C4 and C6, v1 (2026-12-06). Storyboard: social/concepts_storyboard.md.

C4_Goldilocks  (toy) Three token grids over the same real image (Kyoto torii, cinematic prompt 12) at the same step
               (step 36 of 50). "too small": a 46 x 46 grid (latent 92) point-sampled from our x0-hat without
               anti-aliasing, so the stairs alias into false bands. "just right": our real grid at that step
               (latent 134, 67 x 67 tokens), tokens = block means of our real x0-hat. "too big": the full 128 x 128
               grid; tokens = block means of the same x0-hat plus white noise above the frequency our grid holds
               (the frequencies past the frontier hold only noise; computed, hence "toy"). Then the two failures
               fade and "just right" tracks our real schedule for steps 37..42 (latent 144 ... 200).
C6_Progressive The climber (cinematic prompt 14). Left: our final image loads coarse to fine like a progressive JPEG
               (real DCT truncation in numpy: keep the lowest k x k DCT coefficients of the 512 x 512 image; k follows
               the real spectral frontier w of each step, k = 4 + 4w, so the two sides look alike). Right: our real x0-hat frames over the 50 steps. Then
               "full size every step": every frame on the full 128 x 128 token grid with a running total
               (16,384 per step), against Spectral Tracing on its real growing grid (sum of (n/2)^2 over the real
               schedule). Ends on both totals and their ratio (token count, not wall time). Both replay panels show
               our own x0-hat frames (the full-res run of the same seed drifts to a different picture); only the
               grid and the token count differ.

Data: data/capture_v3/{12,14}/x0_<step>_n<latent>.png (our x0-hat per step and the latent side n of that step),
data/capture_v3/14/final.png, data/sfs_v3.npz (front_14: spectral frontier per step).
Tokens: (n/2)^2 per step for a latent of side n (2 x 2 patches); full res n = 256 -> 16,384 tokens.

    ./render_clips.sh l x_concepts_c_v1.py C4_Goldilocks C6_Progressive    (480p15)
    ./render_clips.sh h x_concepts_c_v1.py C4_Goldilocks C6_Progressive    (1080p60, copied to clips/)
"""
import os
import re
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (style helpers, colors, data)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

FULL_TOK = TOK(NF)                   # 16,384
NOTE_C = "#FF5252"


def fmt(v):
    return f"{int(v):,}"


# ------------------------------------------------------------------ real per-step frames
def x0_files(idx):
    d = os.path.join(CAP, str(idx))
    out = {}
    for f in os.listdir(d):
        m = re.match(r"x0_(\d+)_n(\d+)\.png$", f)
        if m:
            out[int(m.group(1))] = (os.path.join(d, f), int(m.group(2)))
    return [out[k] for k in range(N)]


_IMC = {}


def load_f(path, px):
    """image as float RGB at px x px (LANCZOS); cached."""
    key = (path, px)
    if key not in _IMC:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        if im.size[0] != px:
            im = im.resize((px, px), Image.LANCZOS)
        _IMC[key] = np.asarray(im, float) / 255.0
    return _IMC[key]


def blockmean(a, m):
    """m x m token colors: the mean of each token's pixels (exact when the side divides)."""
    px = a.shape[0]
    if px % m == 0:
        b = px // m
        return a.reshape(m, b, m, b, 3).mean((1, 3))
    e = np.linspace(0, px, m + 1).round().astype(int)
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0), (0, 0))), 0), 1)
    s = c[e[1:]][:, e[1:]] - c[e[:-1]][:, e[1:]] - c[e[1:]][:, e[:-1]] + c[e[:-1]][:, e[:-1]]
    area = np.diff(e)[:, None, None] * np.diff(e)[None, :, None]
    return s / area


def pointsample(a, m):
    """m x m token colors from one pixel each (nearest resize, no anti-aliasing): fine patterns alias."""
    px = a.shape[0]
    c = ((np.arange(m) + 0.5) * px / m).astype(int)
    return a[c][:, c]


_COV = {}


def _cov(m, px, gap=0.2):
    """coverage of rounded tokens (side (1-gap) cell, corner 10% of the side) on an m x m grid, px x px, AA by SDF."""
    key = (m, px)
    if key not in _COV:
        cell = px / m
        x = np.arange(px) + 0.5
        ix = np.minimum((x // cell).astype(int), m - 1)
        u = np.abs(x - (ix + 0.5) * cell)
        s = (1 - gap) * cell / 2
        r = min(0.1 * (1 - gap) * cell, 0.5 * s)
        qx, qy = u[None, :] - (s - r), u[:, None] - (s - r)
        d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
        _COV[key] = (ix, np.clip(0.5 - d, 0, 1)[..., None])
    return _COV[key]


def raster(col, px):
    """token mosaic: each token a rounded square in its color, black gaps."""
    ix, cov = _cov(col.shape[0], px)
    return col[ix][:, ix] * cov


def px_of(h):
    return max(8, int(round(h * config.pixel_height / config.frame_height)))


def live_image(h, center, fn, geo=None):
    """ImageMobject whose pixels come from fn(px) every frame (px = its on-screen pixel size, so tokens stay crisp).
    geo() -> (height, center) moves and resizes it (an ImageMobject whose pixel size changes cannot be .animate'd)."""
    m = ImageMobject(rgba(fn(px_of(h))))
    m.height = h
    m.move_to(center)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["linear"])

    def upd(mob, dt):
        hh, c = geo() if geo is not None else (mob.height, mob.get_center())
        mob.pixel_array = rgba(fn(px_of(hh)))
        mob.height = hh
        mob.move_to(c)
    m.add_updater(upd)
    return m


def sweep(img, tok, f, feather=0.06):
    """rows above the sweep line f (0..1, top to bottom) show tokens, rows below show the image."""
    if f <= 0:
        return img
    if f >= 1 + feather:
        return tok
    y = (np.arange(img.shape[0]) + 0.5) / img.shape[0]
    w = np.clip((f - y) / feather, 0, 1)[:, None, None]
    return w * tok + (1 - w) * img


# ================================================================== C4 Goldilocks
class C4_Goldilocks(Scene):
    IDX, K0, K1 = 12, 35, 41          # torii; x0 index 35 = step 36 of 50; track to index 41 = step 42
    SMALL = 92                         # too small: latent 92 -> 46 x 46 tokens (the torii's first grown size)

    def construct(self):
        F = x0_files(self.IDX)
        path0, n0 = F[self.K0]
        S, Y = 512 * 8 / 1080, 0.05       # 512 px at 1080p: the 128 x 128 grid gets exactly 4 px per token
        XS = (-4.6, 0.0, 4.6)
        m_small, m_ours, m_big = self.SMALL // 2, n0 // 2, NF // 2
        base = load_f(path0, 8 * n0)                                       # native x0-hat of this step

        c_small = pointsample(base, m_small)
        c_ours = blockmean(base, m_ours)
        rng = np.random.default_rng(12)
        nz = rng.normal(size=(m_big, m_big, 3)) * 0.45 + rng.normal(size=(m_big, m_big, 1)) * 0.9
        Fz = np.fft.fft2(nz, axes=(0, 1))
        fr = np.fft.fftfreq(m_big) * m_big
        Fz[np.sqrt(fr[:, None] ** 2 + fr[None, :] ** 2) <= m_ours / 2] = 0   # noise only past what our grid holds
        hp = np.real(np.fft.ifft2(Fz, axes=(0, 1)))
        c_big = np.clip(blockmean(base, m_big) + 0.33 * hp / hp.std(), 0, 1)
        cols = (c_small, c_ours, c_big)

        sw = ValueTracker(0.0)          # image -> tokens sweep
        ks = ValueTracker(float(self.K0))
        _OURS = {}
        c_r = {}

        def craster(j, px):
            if (j, px) not in c_r:
                c_r[(j, px)] = raster(cols[j], px)
            return c_r[(j, px)]

        def panel_fn(j):
            def fn(px):
                img = load_f(path0, px)
                return sweep(img, craster(j, px), sw.get_value())
            return fn

        def ours_fn(px):
            s = ks.get_value()
            a, b = int(np.floor(s)), min(int(np.floor(s)) + 1, self.K1)
            t = float(np.clip((s - a - 0.5) / 0.5, 0, 1)) if b != a else 0.0    # hold, then crossfade in the 2nd half
            t = t * t * (3 - 2 * t)

            def one(k):
                key = (k, px)
                if key not in _OURS:
                    p, n = F[k]
                    _OURS[key] = raster(blockmean(load_f(p, 8 * n), n // 2), px)
                return _OURS[key]
            if a == self.K0 and sw.get_value() < 1.1:
                return sweep(load_f(path0, px), one(a), sw.get_value())
            return one(a) if t == 0 else (1 - t) * one(a) + t * one(b)

        S2, Y2 = 640 * 8 / 1080, 0.0
        grow = ValueTracker(0.0)        # 0: three panels, 1: "just right" alone, bigger
        pans = [live_image(S, [XS[0], Y, 0], panel_fn(0)),
                live_image(S, [XS[1], Y, 0], ours_fn,
                           geo=lambda: (S + (S2 - S) * grow.get_value(), np.array([0, Y + (Y2 - Y) * grow.get_value(), 0]))),
                live_image(S, [XS[2], Y, 0], panel_fn(2))]
        labs = [tx(s, 28, WHITE).next_to(p, UP, buff=0.22) for s, p in zip(("too small", "just right", "too big"), pans)]
        ltop = max(l.get_top()[1] for l in labs)
        for l in labs:                  # same cap line (descenders differ)
            l.shift(UP * (ltop - l.get_top()[1]))
        labs[1].set_color(OURS)

        def count(m, p):
            return tx(f"{fmt(m * m)} of {fmt(FULL_TOK)} tokens", 24, OURS).next_to(p, DOWN, buff=0.22)
        cnts = [count(m, p) for m, p in zip((m_small, m_ours, m_big), pans)]
        notes = [tx("aliased ripples", 22, NOTE_C).next_to(cnts[0], DOWN, buff=0.14),
                 tx(f"{fmt(m_big ** 2 - m_ours ** 2)} hold only noise", 22, NOTE_C).next_to(cnts[2], DOWN, buff=0.14)]
        step = tx(f"step {self.K0 + 1} of {N}", 22, DIM).move_to([0, 3.3, 0])
        toy = tx("toy", 18, DIM).move_to([6.55, -3.62, 0])
        self.add(*pans, *labs, *cnts, step, toy)

        # 1. the same image becomes three token grids
        self.wait(0.5)
        self.play(sw.animate.set_value(1.1), run_time=1.4, rate_func=linear)
        self.add(*notes)
        self.wait(2.6)

        # 2. the failures fade; "just right" grows in place and tracks the real schedule
        lab_t = labs[1].copy().move_to([0, Y2 + S2 / 2 + 0.22 + labs[1].height / 2, 0])
        cnt_t = cnts[1].copy().move_to([0, Y2 - S2 / 2 - 0.22 - cnts[1].height / 2, 0])
        for p in (pans[0], pans[2]):
            p.clear_updaters()
        self.play(*[FadeOut(m) for m in (pans[0], pans[2], labs[0], labs[2], cnts[0], cnts[2], *notes)],
                  grow.animate.set_value(1.0),
                  Transform(labs[1], lab_t), Transform(cnts[1], cnt_t), run_time=1.0)
        self.wait(0.6)

        cnt, stp = cnts[1], step
        for k in range(self.K0 + 1, self.K1 + 1):
            self.play(ks.animate.set_value(k - 0.5), run_time=0.25, rate_func=linear)
            self.play(ks.animate.set_value(float(k)), run_time=0.45, rate_func=linear)
            n = F[k][1]
            new_c = tx(f"{fmt((n // 2) ** 2)} of {fmt(FULL_TOK)} tokens", 24, OURS).move_to(cnt)
            new_s = tx(f"step {k + 1} of {N}", 22, DIM).move_to(stp)
            self.remove(cnt, stp)
            self.add(new_c, new_s)
            cnt, stp = new_c, new_s
            self.wait(0.35)
        self.wait(2.0)


# ================================================================== C6 Progressive
class C6_Progressive(Scene):
    IDX = 14
    DPX = 512                           # DCT on the 512 x 512 final image

    def construct(self):
        from scipy.fft import dctn, idctn
        F = x0_files(self.IDX)
        sides = np.array([n for _, n in F])
        front = np.asarray(Z["front_14"], float)
        kdct = np.clip(4 + 4 * front, 4, self.DPX)                      # coefficients kept per axis at each step
        fin = load_f(os.path.join(CAP, str(self.IDX), "final.png"), self.DPX)
        C = dctn(fin, type=2, norm="ortho", axes=(0, 1))
        jcache = {}

        def jpeg(k):
            k = int(np.clip(round(k), 1, self.DPX))
            if k not in jcache:
                Ck = np.zeros_like(C)
                Ck[:k, :k] = C[:k, :k]
                jcache[k] = np.clip(idctn(Ck, type=2, norm="ortho", axes=(0, 1)), 0, 1)
            return jcache[k]

        S, Y = 640 * 8 / 1080, 0.4        # 640 px at 1080p: 5 px per token on the 128 x 128 grid
        XL, XR = -3.4, 3.4
        s = ValueTracker(N - 1.0)       # step (float); N - 1 = final
        ph = ValueTracker(0.0)          # 0 phase 1, 1 phase 2 (left shows x0-hat instead of the JPEG)
        sw = ValueTracker(0.0)          # tokens sweep in phase 2
        rep = [False]                   # True while the replay counts tokens

        def kk():
            v = s.get_value()
            a = int(np.clip(np.floor(v), 0, N - 1))
            b = min(a + 1, N - 1)
            return kdct[a] + (kdct[b] - kdct[a]) * (v - a)

        def frame(px):
            return load_f(F[int(np.clip(round(s.get_value()), 0, N - 1))][0], px)

        def step_i():
            return int(np.clip(np.floor(s.get_value() + 1e-6), 0, N - 1))

        jpx, tcache = {}, {}

        def jpeg_px(px):
            from PIL import Image
            key = (int(np.clip(round(kk()), 1, self.DPX)), px)
            if key not in jpx:
                jpx[key] = np.asarray(Image.fromarray((jpeg(key[0]) * 255).astype(np.uint8)).resize(
                    (px, px), Image.LANCZOS), float) / 255.0
            return jpx[key]

        def toks(k, m, px):             # token mosaic of step k's frame on an m x m grid (cached)
            key = (k, m, px)
            if key not in tcache:
                tcache[key] = raster(blockmean(load_f(F[k][0], 8 * F[k][1]), m), px)
            return tcache[key]

        def left_fn(px):
            p = ph.get_value()
            if p <= 0:
                return jpeg_px(px)
            fr_ = frame(px)
            img = (1 - p) * jpeg_px(px) + p * fr_ if p < 1 else fr_
            k = int(np.clip(round(s.get_value()), 0, N - 1))
            return sweep(img, toks(k, NF // 2, px), sw.get_value())

        def right_fn(px):
            fr_ = frame(px)
            if sw.get_value() <= 0:
                return fr_
            k = int(np.clip(round(s.get_value()), 0, N - 1)) if not rep[0] else step_i()
            return sweep(fr_, toks(k, sides[k] // 2, px), sw.get_value())

        L = live_image(S, [XL, Y, 0], left_fn)
        R = live_image(S, [XR, Y, 0], right_fn)
        top = Y + S / 2 + 0.22
        bot = Y - S / 2 - 0.22
        def label(t, x, c=WHITE):       # labels share one cap line
            m = tx(t, 28, c)
            return m.move_to([x, top + 0.38 - m.height / 2, 0])
        lab_l = label("progressive JPEG", XL)
        lab_r = label("diffusion", XR)

        def info_l():
            k = int(round(kk()))
            return tx(f"{k} × {k} of {self.DPX} × {self.DPX} coefficients", 22, DIM).move_to([XL, bot - 0.2, 0])

        def info_r():
            return tx(f"step {step_i() + 1} of {N}", 22, DIM).move_to([XR, bot - 0.2, 0])

        il = always_redraw(info_l)
        ir = always_redraw(info_r)
        self.add(L, R, lab_l, lab_r, il, ir)

        # 1. both load coarse to fine (open on the finished image, rewind, play)
        self.wait(0.5)
        self.play(s.animate.set_value(0.0), run_time=0.8, rate_func=smooth)
        self.wait(0.3)

        def warp(t):                      # slow down where the picture changes (later steps)
            return t ** 1.6
        self.play(s.animate.set_value(N - 1.0), run_time=3.6, rate_func=warp)
        self.wait(0.8)

        # 2. full size every step vs the growing grid, with running token totals
        self.remove(il, ir)
        lab_l2 = label("full size every step", XL)
        lab_r2 = label("Spectral Tracing", XR, OURS)
        total = int(N * FULL_TOK)                                      # 819,200
        cum_full = FULL_TOK * (np.arange(N) + 1)
        cum_ours = np.cumsum((sides // 2) ** 2)                        # real schedule

        def done():                     # steps computed so far (0 before the replay starts)
            return int(np.clip(np.floor(s.get_value() + 1e-6) + 1, 0, N)) if rep[0] else 0

        def count(x, cum, per):
            def f():
                d = done()
                v = int(cum[d - 1]) if d else 0
                big = tx(f"{fmt(v)} of {fmt(total)} tokens", 26, OURS).move_to([x, bot - 0.2, 0])
                sm = tx(f"{fmt(per(d))} per step", 20, DIM).next_to(big, DOWN, buff=0.12)
                return VGroup(big, sm)
            return always_redraw(f)

        cl = count(XL, cum_full, lambda d: FULL_TOK)
        cr = count(XR, cum_ours, lambda d: (sides[max(d, 1) - 1] // 2) ** 2)
        self.remove(lab_l, lab_r)
        self.add(lab_l2, lab_r2)
        self.play(s.animate.set_value(0.0), ph.animate.set_value(1.0), run_time=0.8, rate_func=smooth)
        self.add(cl, cr)
        self.play(sw.animate.set_value(1.1), run_time=0.8, rate_func=linear)
        self.wait(0.4)
        rep[0] = True
        self.play(s.animate.set_value(N - 1.0), run_time=4.4, rate_func=linear)
        self.wait(0.8)

        # 3. the ratio of the two drawn totals
        ratio = cum_full[-1] / cum_ours[-1]
        fl, fr_ = cl[0].copy(), cr[0].copy()          # keep the two totals, drop the per-step lines
        self.remove(cl, cr)
        self.add(fl, fr_)
        r = tx(f"{ratio:.1f}× fewer tokens", 40, SPD_C, bold=True).move_to([0, -3.2, 0])
        self.add(r)
        self.wait(2.4)
