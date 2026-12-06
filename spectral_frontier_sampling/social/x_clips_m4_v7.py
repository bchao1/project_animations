"""Spectral Tracing X clip M4_Trace, v7 (2026-12-06): Gordon's post 5/9 in the token-grid style of concept clips C2/C3/C6.

Post text: the estimator infers power at the current latent's Nyquist frequency from the already-clean low frequencies;
when it rises above the noise, the latent grows by a few tokens.

v7 changes from x_clips_v6.M4_Trace (everything else is the same code and the same data):
- Left panel: the noisy x_t drawn to scale is replaced by the token grid of the latent over the real x0-hat (the
  clean estimate at that step). Each tile is the block mean of the x0-hat over the tile's area, so the grid is a
  coarse copy of the image. The grid always fills the same square. When the test says "grow", the grid morphs
  UNIFORMLY to the new size (Brian, 2026-12-06): the old grid gets the new tiles as zero-width rows and columns spread
  evenly through it, then every edge slides to the even spacing of the new size; the tile colors are recomputed every
  frame from the same x0-hat, so the content stays in place. No row or column is ever added at an edge.
- Counter under the grid: "N of 16,384 tokens" (the total from the first frame) and the grid side "m × m".
  Grid side m = n / 2 = the latent edge frequency of the test panel and the height of the traced line.
- Verdict "above the floor: grow to m × m" (v6: "grow to n²") so the three panels share one unit.
- First frame (the poster) is the finished run: full-size grid of the final image, filled spectrogram, traced edge.
  It rewinds in 0.7 s (tests hidden while it rewinds), then plays the run as in v6.

Data and sources (every number on screen):
- data/e12_rule.json (precompute_e12.py): per step the latent side n, the measured rings, the estimate, the noise
  floor at the next step, keep / grow and the new side. Same file as v6, E12_Test and the project page.
- data/capture_v3/14/x0_<step>_n<side>.png: our x0-hat per step of the same run (climber, cinematic prompt 14). The
  side in each file name equals e12_rule.json's n at that step and data/sfs_v3.npz ours_14 (both asserted).
- data/capture_v3/14/final.png: the final image (held at the end and shown on the first frame).
- Tokens = (n / 2)² for a latent of side n (2 × 2 patches); full res n = 256 -> 16,384 tokens.

Engine (also imported by x_explainers_e11_v7.py): grids are rasterised in numpy at their on-screen pixel size (house
rounded squares, gap 0.2 of the tile, corner 10 % of the tile, 3x supersampled when a tile is under 6 px) and shown
as one ImageMobject; tile colors come from an integral image, so a morph frame costs one raster.

    ./render_clips.sh l x_clips_m4_v7.py M4_Trace    (480p15)
    ./render_clips.sh h x_clips_m4_v7.py M4_Trace    (1080p60, copied to clips/M4_Trace.mp4)
"""
import os
import re
import sys
from collections import OrderedDict

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, data, M4 data)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)


# ================================================================== token-grid engine
def px_of(h):
    """on-screen pixel size of a length h (scene units) at the render resolution."""
    return max(8, int(round(h * config.pixel_height / config.frame_height)))


_INT = OrderedDict()


def integral(path, px=1024):
    """summed-area table of the image at px x px (float RGB 0..1), LRU-cached."""
    key = (path, px)
    if key in _INT:
        _INT.move_to_end(key)
        return _INT[key]
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (px, px):
        im = im.resize((px, px), Image.LANCZOS)
    a = np.asarray(im, np.float64) / 255.0
    c = np.zeros((px + 1, px + 1, 3))
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    _INT[key] = c
    if len(_INT) > 16:
        _INT.popitem(last=False)
    return c


def tile_colors(path, e, px=1024):
    """mean color of each tile; tile edges e (0..1, the same on both axes); zero-width tiles get a 1-px sample."""
    c = integral(path, px)
    p = np.round(np.asarray(e) * px).astype(int)
    p0 = np.minimum(p[:-1], px - 1)
    p1 = np.minimum(np.maximum(p[1:], p0 + 1), px)
    s = c[p1][:, p1] - c[p0][:, p1] - c[p1][:, p0] + c[p0][:, p0]
    return s / ((p1 - p0)[:, None, None] * (p1 - p0)[None, :, None])


def even(m):
    return np.linspace(0.0, 1.0, m + 1)


def morph_edges(m1, m2, u):
    """edges of a uniform re-tiling from m1 to m2 tiles per side at u in 0..1. Uses max(m1, m2) tiles throughout: the
    coarse grid holds the extra tiles as zero-width tiles spread evenly (mirrored about the centre, so none piles up at
    one edge); u slides every edge linearly to the fine grid's even spacing."""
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


def raster_e(cols, e, P, gap=0.2):
    """token mosaic at P x P px: tile (i, j) spans [e_i, e_i+1] x [e_j, e_j+1], a rounded square in cols[i, j],
    black gaps. 3x supersampled when the mean tile is under 6 px (no moire on dense grids)."""
    e = np.asarray(e, float)
    m = len(e) - 1
    ss = 1 if P / m >= 6 else 3
    Q = P * ss
    x = (np.arange(Q) + 0.5) / Q
    ix = np.clip(np.searchsorted(e, x, side="right") - 1, 0, m - 1)
    w = np.diff(e) * Q
    cen = (e[:-1] + e[1:]) / 2 * Q
    u = np.abs(np.arange(Q) + 0.5 - cen[ix])
    wi = w[ix]
    s = (1 - gap) * wi / 2
    r = 0.1 * (1 - gap) * np.minimum.outer(wi, wi)
    r = np.minimum(r, 0.5 * np.minimum.outer(s, s))
    qx = u[None, :] - (s[None, :] - r)
    qy = u[:, None] - (s[:, None] - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    cov = np.clip(0.5 - d / ss, 0, 1) if ss == 1 else np.clip(0.5 - d, 0, 1)
    out = cols[ix][:, ix] * cov[..., None]
    if ss > 1:
        out = out.reshape(P, ss, P, ss, 3).mean((1, 3))
    return out


_GRID = OrderedDict()


def grid_static(path, m, P):
    """the even m x m grid of an image at P px (cached)."""
    key = (path, m, P)
    if key not in _GRID:
        e = even(m)
        _GRID[key] = raster_e(tile_colors(path, e), e, P)
        if len(_GRID) > 400:
            _GRID.popitem(last=False)
    return _GRID[key]


def grid_morph(path, m1, m2, u, P):
    """one frame of the uniform morph m1 -> m2 over the same image (content stays in place)."""
    if u <= 0:
        return grid_static(path, m1, P)
    if u >= 1:
        return grid_static(path, m2, P)
    e = morph_edges(m1, m2, u)
    return raster_e(tile_colors(path, e), e, P)


def live_grid(h, center, fn):
    """ImageMobject of side h at center whose pixels come from fn(px) every frame (px = its on-screen size)."""
    P = px_of(h)
    im = ImageMobject(rgba(fn(P)))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = h
    im.move_to(center)

    def upd(mob, dt):
        mob.pixel_array = rgba(fn(P))
        mob.height = h
        mob.move_to(center)
    im.add_updater(upd)
    return im


# ================================================================== M4 trace, v7
def x0_paths(idx):
    d = os.path.join(CAP, str(idx))
    out = {}
    for f in os.listdir(d):
        mm = re.match(r"x0_(\d+)_n(\d+)\.png$", f)
        if mm:
            out[int(mm.group(1))] = (os.path.join(d, f), int(mm.group(2)))
    return out


class M4_Trace(Scene):
    """v7 of x_clips_v6.M4_Trace: the left panel is the token grid over the real x0-hat, morphing uniformly at each grow
    verdict, with a live "N of 16,384 tokens" counter. The middle (the rule's test) and the right (spectrogram with the
    traced edge) are v6's code and data."""

    def construct(self):
        sides = np.array([M4_ST[i]["n"] if i in M4_ST else NF for i in range(N)])
        assert (sides == np.asarray(Z["ours_14"])).all()            # the rule data follows the stored schedule
        X0 = x0_paths(RUN)
        assert all(X0[k][1] == sides[k] for k in range(N))          # the x0-hat frames are the same run
        FIN = os.path.join(CAP, str(RUN), "final.png")
        W, PY, GAP, MG = 4.0, 0.45, 0.85, 0.26
        PH = W
        x0 = -config.frame_width / 2 + MG
        IMC = np.array([x0 + W / 2, PY, 0])
        PC = np.array([x0 + 1.5 * W + GAP, PY, 0])
        sp = Spec(RUN, [x0 + 2.5 * W + 2 * GAP, PY, 0], W, PH, c=0.0, upto=0)   # linear frequency rows, as the page
        o = PC - np.array([W / 2, PH / 2, 0])
        TY = PY + PH / 2 + 0.42
        R = NF // 2

        def kind(i):
            s = M4_ST.get(i)
            return "full" if s is None or s["n"] >= NF else "early" if "line" not in s else "grow" if s["fire"] else "keep"
        first = min(i for i in range(N) if kind(i) == "grow")
        DUR = [{"early": 0.08, "keep": 0.2, "full": 0.12, "grow": 2.4 if i == first else 0.8}[kind(i)] for i in range(N)]
        T0 = np.concatenate([[0.0], np.cumsum(DUR)])
        T_END = float(T0[-1])
        t = ValueTracker(T_END - 1e-6)
        hold = ValueTracker(1.0)        # v7: opens on the finished run (the poster), then rewinds
        rew = [False]
        ease = lambda u: 2 * u * u if u < 0.5 else 1 - 2 * (1 - u) ** 2   # noqa: E731
        clamp = lambda v, a, b: max(a, min(b, v))                             # noqa: E731

        def state():
            if hold.get_value() > 0.5:
                return N - 1, 1.0, True
            tv = t.get_value()
            k = int(clamp(np.searchsorted(T0, tv, side="right") - 1, 0, N - 1))
            return k, clamp((tv - T0[k]) / DUR[k], 0.0, 1.0), False

        def edge_at(k, g):
            a = sides[k] / 2
            if kind(k) != "grow" or g < 0.7:
                return a
            return a + (M4_ST[k]["next"] / 2 - a) * ease((g - 0.7) / 0.3)

        xF = lambda w: o[0] + w / R * W                                                    # noqa: E731
        yP = lambda v: o[1] + (clamp(v, M4_YL, M4_YH) - M4_YL) / (M4_YH - M4_YL) * PH       # noqa: E731

        # ---- left (v7): the token grid over the x0-hat, uniform morph at each grow
        def grid_fn(P):
            k, g, h = state()
            if h:
                return grid_static(FIN, R, P)
            m1 = int(sides[k]) // 2
            if kind(k) == "grow" and g >= 0.7:
                m2 = int(M4_ST[k]["next"]) // 2
                return grid_morph(X0[k][0], m1, m2, (edge_at(k, g) - m1) / (m2 - m1), P)
            return grid_static(X0[k][0], m1, P)
        im = live_grid(W, IMC, grid_fn)
        lt_im = tx("token grid", 24).move_to([IMC[0], TY, 0])

        def side_now():
            k, g, h = state()
            if h:
                return R
            return int(M4_ST[k]["next"]) // 2 if kind(k) == "grow" and g >= 0.7 else int(sides[k]) // 2

        def count():
            m = side_now()
            return VGroup(tx(f"{m * m:,} of {TOK(NF):,} tokens", 24, AMB), tx(f"{m} × {m}", 20, GREY_B)) \
                .arrange(DOWN, buff=0.08).move_to([IMC[0], PY - W / 2 - 0.18, 0], aligned_edge=UP)
        cnt = always_redraw(count)

        # ---- middle: this step's test (linear frequency 0..128 across, ln power up); v6 code
        axes = VGroup(Line(o, o + RIGHT * W, stroke_width=2, color=GREY_B), Line(o, o + UP * PH, stroke_width=2, color=GREY_B),
                      tx("frequency →", 20, GREY_B).next_to(o + RIGHT * W / 2, DOWN, buff=0.36),
                      tx("power →", 20, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.14))
        for w_ in (0, 64, 128):
            axes.add(Line([xF(w_), o[1], 0], [xF(w_), o[1] - 0.07, 0], stroke_width=1.5, color=GREY_B),
                     tx(str(w_), 18, GREY_B).next_to([xF(w_), o[1] - 0.07, 0], DOWN, buff=0.05))
        lt_test = tx("keep or grow?", 24).move_to([PC[0], TY, 0])
        VY = o[1] - 1.0

        def line_at(s, w):
            return s["line"][s["tt"].index(w)] if s is not None and "tt" in s and w in s["tt"] else None

        def test():
            k, g, h = state()
            s, kd = M4_ST.get(k), kind(k)
            e = NF / 2 if h else edge_at(k, g)
            xe = xF(min(e, R))
            G = VGroup()
            verdict, vc = "", WHITE
            if rew[0]:
                pass                            # v7: rewinding at the start, only the latent edge moves
            elif h or kd == "full":
                verdict, vc = "full size", GREY_B
            elif kd == "early":
                verdict, vc = "too noisy to read yet", GREY_B
            else:
                pr = M4_ST.get(k - 1) if k > 0 and "line" in M4_ST.get(k - 1, {}) else None
                u0 = ease(clamp(g / (0.16 if kd == "grow" else 0.45), 0, 1)) if pr else 1.0
                mix = lambda a, b: a + (b - a) * u0                                        # noqa: E731
                fl = mix(pr["floor"], s["floor"]) if pr else s["floor"]
                yf = yP(fl)
                G.add(Rectangle(width=W, height=max(yf - o[1], 1e-3), stroke_width=0, fill_color=NOISE_C, fill_opacity=0.12)
                      .move_to([PC[0], (yf + o[1]) / 2, 0]),
                      Line([o[0], yf, 0], [o[0] + W, yf, 0], color=NOISE_C, stroke_width=3),
                      tx("noise floor", 18, NOISE_C).set_stroke(BLACK, 4, background=True)
                      .next_to([o[0], yf, 0] if xe > o[0] + 1.6 else [o[0] + W, yf, 0], DOWN, buff=0.07,
                               aligned_edge=LEFT if xe > o[0] + 1.6 else RIGHT)
                      .shift(RIGHT * 0.08 if xe > o[0] + 1.6 else LEFT * 0.08))
                pts = []
                for w_, v in zip(s["tt"], s["line"]):
                    pv = line_at(pr, w_)
                    pts.append([xF(w_), yP(v if pv is None else mix(pv, v)), 0])
                G.add(DashedVMobject(VMobject(stroke_color=WHITE, stroke_width=2.5).set_points_as_corners(pts),
                                     num_dashes=max(8, len(pts) // 2), dashed_ratio=0.6))
                for j, w_ in enumerate(s["used"]):
                    pj = pr["used"].index(w_) if pr and w_ in pr["used"] else -1
                    y = mix(pr["mapped"][pj], s["mapped"][j]) if pj >= 0 else s["mapped"][j]
                    G.add(Dot([xF(w_), yP(y), 0], radius=0.04, color=WHITE).set_opacity(u0 if (pr and pj < 0) else 1.0))
                wc, up = s["n"] / 2, s["P"] >= s["floor"]
                if u0 >= 1 and (kd == "keep" or g > 0.18):
                    pc = [xF(wc), yP(s["P"]), 0]
                    G.add(Dot(pc, radius=0.09, color=OURS) if up else
                          VGroup(Dot(pc, radius=0.085, color=BLACK), Circle(radius=0.085, color=WHITE, stroke_width=3).move_to(pc)))
                if kd == "grow" and g > 0.35:
                    w1 = s["next"] / 2
                    u = ease(clamp((g - 0.35) / 0.35, 0, 1))
                    wv = wc + (w1 - wc) * u
                    v = float(np.interp(wv, s["tt"], s["line"]))
                    G.add(Dot([xF(wv), yP(v), 0], radius=0.085, color=M4_NEW))
                    if u >= 1:
                        lab = outlined(f"new edge {int(w1)}", 20, 4).set_color(M4_NEW)
                        lab.next_to([xF(w1), yP(v), 0], UP, buff=0.32)
                        lab.shift(LEFT * max(0.0, lab.get_right()[0] - (o[0] + W - 0.05)))
                        G.add(lab)
                if kd == "keep":
                    verdict = "below the floor: keep"
                elif g > 0.18:
                    m2 = s["next"] // 2
                    verdict, vc = f"above the floor: grow to {m2} × {m2}", OURS
            if not h and e < R:
                G.add(Line([xe, o[1], 0], [xe, o[1] + PH, 0], color=OURS, stroke_width=3))
                lab = tx(f"latent edge {int(round(e))}", 18, OURS).set_stroke(BLACK, 4, background=True)
                left = xe > o[0] + W * 0.55
                lab.next_to([xe, o[1] + PH - 0.2, 0], LEFT if left else RIGHT, buff=0.08)
                G.add(lab)
            if verdict:
                G.add(tx(verdict, 28, vc, bold=True).move_to([PC[0], VY, 0]))
            return G
        tm = always_redraw(test)

        def past():
            k, g, h = state()
            xe = xF(min(NF / 2 if h else edge_at(k, g), R))
            if xe >= o[0] + W - 1e-3:
                return VGroup()
            return Rectangle(width=o[0] + W - xe, height=PH, stroke_width=0, fill_color="#1E1E1E", fill_opacity=1) \
                .move_to([(xe + o[0] + W) / 2, PY, 0])
        pst = always_redraw(past)
        key = VGroup(VGroup(Dot(radius=0.045, color=WHITE), tx("measured power", 18, GREY_B)).arrange(RIGHT, buff=0.1),
                     VGroup(DashedLine(LEFT * 0.22, RIGHT * 0.22, color=WHITE, stroke_width=2.5, dash_length=0.07),
                            tx("estimate", 18, GREY_B)).arrange(RIGHT, buff=0.1),
                     VGroup(Line(LEFT * 0.22, RIGHT * 0.22, color=NOISE_C, stroke_width=3), tx("noise floor at the next step", 18, GREY_B))
                     .arrange(RIGHT, buff=0.1)).arrange(RIGHT, buff=0.35).move_to([PC[0], VY - 0.62, 0])

        # ---- right: the spectrogram, filled step by step, with the traced latent edge; v6 code
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        lt_sp = tx("traced latent size", 24).move_to([sp.center[0], TY, 0])
        last = {"k": 0}

        def usp(m, dt):
            k, _, h = state()
            k = N - 1 if h else k
            if k != last["k"]:
                sp.set_pixels(upto=k)
                last["k"] = k
        sp.im.add_updater(usp)
        yS = lambda w: sp.bottom + w / R * sp.h       # noqa: E731
        xK = lambda kk: sp.left + kk / N * sp.w       # noqa: E731

        def traced():
            k, g, h = state()
            e = NF / 2 if h else edge_at(k, g)
            ys = [yS(e if kk == k else sides[kk] / 2) for kk in range(k + 1)]
            mask = [[xK(0), sp.top, 0]]
            pts = []
            for kk, y in enumerate(ys):
                mask += [[xK(kk), y, 0], [xK(kk + 1), y, 0]]
                pts += [[xK(kk), y, 0], [xK(kk + 1), y, 0]]
            mask.append([xK(k + 1), sp.top, 0])
            G = VGroup(Polygon(*mask, stroke_width=0, fill_color="#1E1E1E", fill_opacity=0.88))
            G.add(VMobject(stroke_color=BLACK, stroke_width=7).set_points_as_corners(pts),
                  VMobject(stroke_color=OURS, stroke_width=4).set_points_as_corners(pts))
            if not h:
                G.add(Rectangle(width=sp.w / N, height=sp.h, stroke_color=WHITE, stroke_width=1.5)
                      .move_to([xK(k + 0.5), sp.center[1], 0]))
            return G
        trc = always_redraw(traced)
        sax = VGroup(tx("frequency →", 20, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.5))
        for w_ in (0, 64, 128):
            sax.add(Line([sp.left, yS(w_), 0], [sp.left - 0.07, yS(w_), 0], stroke_width=1.5, color=GREY_B),
                    tx(str(w_), 18, GREY_B).next_to([sp.left - 0.07, yS(w_), 0], LEFT, buff=0.05))
        stp = always_redraw(lambda: tx(f"step {state()[0] + 1} / {N}", 22, GREY_B).next_to(frame_c, DOWN, buff=0.18))

        sp.set_pixels(upto=N - 1)
        last["k"] = N - 1
        self.add(im, lt_im, cnt, pst, axes, tm, lt_test, key, sp.im, trc, frame_c, sax, lt_sp, stp)
        self.wait(0.8)                                   # poster: the finished run
        hold.set_value(0.0)
        rew[0] = True
        self.play(t.animate.set_value(0.0), run_time=0.7, rate_func=smooth)
        rew[0] = False
        self.wait(0.2)
        self.play(t.animate.set_value(T_END - 1e-6), run_time=T_END, rate_func=linear)
        hold.set_value(1.0)
        self.wait(1.8)
