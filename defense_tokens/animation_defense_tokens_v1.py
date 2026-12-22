"""Defense token clips v1 (2026-12-22): manim versions of the JS token animations in the PhD defense deck (~/slides).

Brian: the JS token animations (SPEED part, schedule part, moving tokens) are janky. Each scene below redraws one JS
slide in the house token look, one section per click, with the same content and the same click structure. The slide
title and the TLDR stay HTML; every clip keeps the top 110 px and the bottom 130 px of the 1920 x 1080 frame free.
Positions copy the JS slide layout (pixel coordinates of the old slide, converted by P()).

Every frame is a pure function of time (tokfield.py, copied from ../defense_intro), so motion is smooth and each
section starts exactly on the last frame of the one before it.

Scenes (render: CAPTIONS=0 ./render.sh s, or ./render.sh l for a 480p check):
  S01_SpdMotiv   spd-motiv     full-resolution flow matching, cascaded models, progressive in one model (3 beats)
  S02_SpdWhen    spd-when      frontier on the power law, token grid grows 1/4 -> 1/2 -> full, 50-step bar (4 beats)
  S03_LotPipe    lot-pipeline  one LoT denoising step: x_t, mask, projection, DiT, per-size heads, loop (6 beats)
  S04_Cost       cost          16 x 16 -> 32 x 32 tokens, cost per step 25% -> 100% (2 beats; question stays HTML)

Numbers: as the JS (js/x_spd.js): FLUX.1-dev 50-step schedule with shift mu = 1.15, latent power law A = 203.615,
beta = 1.9155, delta = 0.01 -> switch times t = 0.934 and 0.853, steps 1-10 at 1/4, 11-18 at 1/2, 19-50 at full.
LoT: the girl-and-corgi layout of the LoT site, 1,546 of 4,096 tokens.
"""
import json
import os

from house import *
from tokfield import Atoms, Field, ease, lerp_state, morph_weights, seg, smooth

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PXU = 135.0                     # slide pixels per manim unit (1920 px = 14.22 units)
FS = 0.58                       # manim font size per CSS px (manim size 26 has a cap height of 33 px at 1080p)


def P(x, y):
    """Slide pixel (x right, y down, 1920 x 1080) -> manim point."""
    return np.array([(x - 960) / PXU, (540 - y) / PXU, 0.0])


def U(px):
    return px / PXU


def T(s, css=26, color=WHITE, bold=False, italic=False):
    """Text sized like the old slide's CSS font size."""
    return tx(s, size=css * FS, color=color, bold=bold, italic=italic)


def poly(pts, color, width_px, opacity=1.0):
    m = VMobject(stroke_color=color, stroke_width=width_px * 100 / PXU / 1.0 * 0.75, stroke_opacity=opacity)
    m.set_points_as_corners([P(*p) for p in pts])
    return m


def sw(px):
    """manim stroke width for a line of `px` slide pixels (1 unit of stroke = 0.01 manim units = 1.35 px)."""
    return px / 1.35


def hline(x0, x1, y, color, px=2, dash=None):
    a, b = P(x0, y), P(x1, y)
    if dash:
        return DashedLine(a, b, color=color, stroke_width=sw(px), dash_length=U(dash[0]),
                          dashed_ratio=dash[0] / (dash[0] + dash[1]))
    return Line(a, b, color=color, stroke_width=sw(px))


def vline(x, y0, y1, color, px=2, dash=None):
    a, b = P(x, y0), P(x, y1)
    if dash:
        return DashedLine(a, b, color=color, stroke_width=sw(px), dash_length=U(dash[0]),
                          dashed_ratio=dash[0] / (dash[0] + dash[1]))
    return Line(a, b, color=color, stroke_width=sw(px))


def rect_px(x0, y0, x1, y1, fill, op, stroke=None, spx=0, radius=0.0):
    w, h = U(x1 - x0), U(y1 - y0)
    kw = dict(fill_color=fill, fill_opacity=op, stroke_width=sw(spx) if spx else 0)
    if stroke:
        kw["stroke_color"] = stroke
    r = RoundedRectangle(width=max(w, 1e-4), height=max(h, 1e-4), corner_radius=min(U(radius), w / 2, h / 2), **kw) \
        if radius else Rectangle(width=max(w, 1e-4), height=max(h, 1e-4), **kw)
    return r.move_to(P((x0 + x1) / 2, (y0 + y1) / 2))


def place(m, x, y, anchor="c"):
    """Put text at a slide pixel; anchor c = centre, l = left edge, r = right edge (vertical centre at y)."""
    p = P(x, y)
    if anchor == "l":
        m.move_to(p, aligned_edge=LEFT)
    elif anchor == "r":
        m.move_to(p, aligned_edge=RIGHT)
    else:
        m.move_to(p)
    return m


def resize_rect(r, x0, y0, x1, y1):
    """Rebuild a plain Rectangle's points to cover a slide-pixel box (cheap per-frame resize)."""
    a, b = P(x0, y0), P(x1, y1)
    w = max(abs(b[0] - a[0]), 1e-4)
    h = max(abs(b[1] - a[1]), 1e-4)
    r.stretch_to_fit_width(w).stretch_to_fit_height(h).move_to((a + b) / 2)


class GrowArrow2(VGroup):
    """Polyline arrow (slide px points) that draws in from its start: grow(a), a in [0, 1]. Solid or dashed; the tip
    rides on the drawn end."""

    def __init__(self, pts, color, px=3, dash=None, tip=16):
        super().__init__()
        pts = [np.array(P(*q)) for q in pts]
        d = pts[-1] - pts[-2]
        d = d / np.linalg.norm(d)
        pts[-1] = pts[-1] - d * U(tip) * 0.8          # the line stops under the tip
        seglen = [np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])]
        self.pts, self.cum, self.total = pts, np.concatenate([[0], np.cumsum(seglen)]), float(np.sum(seglen))
        self.dash = dash
        if dash:
            n = max(2, int(round(self.total / U(dash[0] + dash[1]))))
            self.marks = [(k * self.total / n, k * self.total / n + self.total / n * dash[0] / (dash[0] + dash[1])) for k in range(n)]
            self.lines = [Line(self.at(a0), self.at(a1), color=color, stroke_width=sw(px)) for a0, a1 in self.marks]
        else:
            self.marks = None
            self.lines = [VMobject(stroke_color=color, stroke_width=sw(px)).set_points_as_corners(pts)]
            self.full = self.lines[0].copy()
        self.tip = Triangle(fill_color=color, fill_opacity=1, stroke_width=0).stretch_to_fit_width(U(tip) * 0.75)
        self.tip.stretch_to_fit_height(U(tip))
        self.tip.rotate(np.arctan2(d[1], d[0]) - PI / 2)
        self.tipd = d
        self.add(*self.lines, self.tip)
        self.grow(0)

    def at(self, s):
        s = float(np.clip(s, 0, self.total))
        k = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.pts) - 2))
        f = (s - self.cum[k]) / max(self.cum[k + 1] - self.cum[k], 1e-9)
        return self.pts[k] + (self.pts[k + 1] - self.pts[k]) * f

    def grow(self, a):
        s = a * self.total
        if self.marks:
            for (a0, a1), ln in zip(self.marks, self.lines):
                if s <= a0:
                    ln.set_stroke(opacity=0)
                else:
                    ln.put_start_and_end_on(self.at(a0), self.at(min(a1, s)) + 1e-5)
                    ln.set_stroke(opacity=1)
        else:
            if a <= 0:
                self.lines[0].set_stroke(opacity=0)
            else:
                self.lines[0].pointwise_become_partial(self.full, 0, a)
                self.lines[0].set_stroke(opacity=1)
        end = self.at(s)
        self.tip.move_to(end + self.tipd * U(16) * 0.3)
        self.tip.set_fill(opacity=1 if a > 0.02 else 0)


class Beats(Scene):
    """A clip in sections: BEATS = [(name, seconds)]; frame(t) draws the dynamic part at global time t."""
    BEATS = []

    def build(self):
        pass

    def frame(self, t):
        pass

    def construct(self):
        self.root = Group()
        self.build()
        self.add(self.root)
        tr = ValueTracker(0.0)
        self.root.add_updater(lambda m: self.frame(tr.get_value()))
        self.frame(0.0)
        t = 0.0
        for name, d in self.BEATS:
            self.next_section(name)
            t += d
            self.play(tr.animate.set_value(t), run_time=d, rate_func=linear)

    def cached(self, key, make):
        if not hasattr(self, "_cache"):
            self._cache = {}
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def swap(self, slot, m):
        """Show text m in a named slot (instant change, the house rule for counts and labels). Texts stay in the
        scene and switch by opacity: removing a submobject during a play leaves it drawn in the Cairo renderer."""
        if not hasattr(self, "_slots"):
            self._slots = {}
        old = self._slots.get(slot)
        if old is m:
            return
        if old is not None:
            old.set_opacity(0)
        if m is not None:
            if m not in self.root.submobjects:
                self.root.add(m)
            m.set_opacity(1)
        self._slots[slot] = m

    def preload(self, *ms):
        for m in ms:
            m.set_opacity(0)
            self.root.add(m)


# ------------------------------------------------------------------ SPEED numbers (as js/x_spd.js)
def flux_sigmas(N):
    e = np.exp(1.15)
    s = [e / (e + (1 / (1 - i * (1 - 1 / N) / (N - 1)) - 1)) for i in range(N)]
    return np.array(s + [0.0])


S50, S25 = flux_sigmas(50), flux_sigmas(25)
PA, PB, DELTA = 203.615097, 1.915461, 0.01


def t_act(w):
    Pw = PA * w ** -PB
    return 1 / (1 + np.sqrt(DELTA / (Pw * (1 + Pw - DELTA))))


T1, T2 = t_act(16), t_act(32)


def stage_of(j):
    """Grid stage of step j = 1..50: 0 = 1/4, 1 = 1/2, 2 = full."""
    s = S50[j - 1]
    return 0 if s > T1 else 1 if s > T2 else 2


def frontier(t):
    """Highest latent frequency whose activation time is above t."""
    if t >= 1:
        return 0.0
    if t <= 0:
        return 1e9
    c = DELTA / (1 / t - 1) ** 2
    Pf = (-(1 - DELTA) + np.sqrt((1 - DELTA) ** 2 + 4 * c)) / 2
    return (PA / Pf) ** (1 / PB)


def sigma_at(S, k):
    """Sigma after k (fractional) steps of schedule S."""
    k = float(np.clip(k, 0, len(S) - 1))
    i = int(np.floor(k))
    if i >= len(S) - 1:
        return float(S[-1])
    f = k - i
    return float(S[i] * (1 - f) + S[i + 1] * f)


STAGE_COL = [LR3, LR, HR]
STAGE_TXT = ["#2FA85A", LR, HR]


def gauss(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape)


# ================================================================== S01 spd-motiv
class S01_SpdMotiv(Beats):
    """Three pipelines, one per click: full-resolution flow matching (every step on the full grid), cascaded and
    pyramid models (a small model, then a big one), and the goal: start small and grow inside one model.
    Each panel runs its 50 steps when it appears (x_t = (1 - t) x0 + t eps on the house image)."""
    RUN = 3.75                     # 50 steps at 75 ms, as the JS
    BEATS = [("full_res", 0.5 + 3.75 + 0.3), ("cascaded", 0.6 + 3.75 + 0.3), ("progressive", 0.6 + 3.75 + 0.3)]
    LEFT = [80, 690, 1300]

    def build(self):
        self.x0 = {s: np.asarray(Image.open(os.path.join(DATA, f"house_{s}.png")).convert("RGB"), float) / 127.5 - 1
                   for s in (75, 150, 300)}
        self.eps = {}
        self.panels = []
        for k, left in enumerate(self.LEFT):
            g = Group()
            g.add(rect_px(left, 120, left + 540, 910, "#06090C", 1, stroke="#1E2A33", spx=2, radius=14))
            head = ["Full-resolution flow matching", "Cascaded and pyramid models", "What we want"][k]
            subl = ["one model, every step on the full grid", "small image first, then a bigger stage",
                    "start small and grow, in one existing model"][k]
            g.add(place(fit_width(T(head, 34, bold=True), U(480)), left + 270, 170))
            g.add(place(T(subl, 24, DIM), left + 270, 212))
            self.panels.append(g)
        # stage top at 252 px (as the JS layout)
        st = 252
        self.st = st
        # images: (role, size, x, y) in panel coords, as the JS canvases
        self.imgs = {}

        def image(role, size, left, x, y, color, seed):
            arr = np.zeros((size, size, 4), np.uint8)
            arr[..., 3] = 255
            m = ImageMobject(arr)
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.height = U(size)
            m.move_to(P(left + x + size / 2, st + y + size / 2))
            frame = Square(side_length=U(size) + U(3), stroke_color=color, stroke_width=sw(3), fill_opacity=0)
            frame._stroke_only = True
            frame.move_to(m.get_center())
            self.imgs[role] = (m, frame, size)
            self.eps[role] = gauss((size, size, 3), seed)
            return m, frame

        L1, L2, L3 = self.LEFT
        p = self.panels
        p[0].add(*image("p1", 300, L1, 120, 0, HR, 11))
        p[1].add(*image("p2a", 75, L2, 22, 112, LR3, 21))
        p[1].add(place(fit_width(T("condition", 22, DIM), U(96)), L2 + 152, st + 136), place(T("→", 26, DIM), L2 + 152, st + 162))
        p[1].add(*image("p2b", 300, L2, 218, 0, HR, 22))
        # panel 3: one image that grows 75 -> 150 -> 300 around a fixed centre (the JS swaps three canvases there)
        self.p3c = P(L3 + 270, st + 150)
        arr = np.zeros((300, 300, 4), np.uint8)
        arr[..., 3] = 255
        self.p3 = ImageMobject(arr)
        self.p3.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.p3f = Square(side_length=1, stroke_width=sw(3), fill_opacity=0)
        self.p3f._stroke_only = True
        self.eps["p3"] = {s: gauss((s, s, 3), 30 + s) for s in (75, 150, 300)}
        p[2].add(self.p3, self.p3f)

        # bars: label right-aligned in a 104-px column, bar from left+158 to left+500, 20 px high
        def bar(left, y, label):
            x0, x1 = left + 40 + 104 + 14, left + 500
            g = VGroup(place(T(label, 24, DIM), left + 40 + 104, y, "r"), rect_px(x0, y - 10, x1, y + 10, "#1C1C1C", 1, radius=4))
            return g, (x0, x1, y)

        g, self.b1 = bar(L1, 640, "t")
        p[0].add(g)
        g, self.b2a = bar(L2, 640, "model 1")
        p[1].add(g)
        g, self.b2b = bar(L2, 674, "model 2")
        p[1].add(g)
        g, self.b3 = bar(L3, 640, "t")
        p[2].add(g)
        x0, x1, y = self.b3
        self.seg3 = [(x0, x0 + 0.2 * (x1 - x0)), (x0 + 0.2 * (x1 - x0), x0 + 0.36 * (x1 - x0)), (x0 + 0.36 * (x1 - x0), x1)]
        for (a, b), lab in zip(self.seg3, ["1/4", "1/2", "full"]):
            p[2].add(place(T(lab, 22, DIM), (a + b) / 2, 674))
        for (a, b) in self.seg3[:2]:
            p[2].add(rect_px(b - 1.5, y - 10, b + 1.5, y + 10, "#06090C", 1))

        def notes(left, rows):
            g = VGroup()
            for i, (ok, s) in enumerate(rows):
                mark = "✓" if ok else "×"
                c = LR if ok else RED
                g.add(place(T(f"{mark}  {s}", 27, c), left + 36, 778 + 42 * i, "l"))
            return g

        p[0].add(notes(L1, [(False, "every step pays for every token")]))
        p[1].add(notes(L2, [(True, "early steps on a small grid"), (False, "new models, trained from scratch")]))
        p[2].add(notes(L3, [(True, "early steps on a small grid"), (True, "one pretrained model, no training")]))

        # fills (dynamic)
        self.fills = {}
        for key, (x0, x1, y), c in [("p1", self.b1, HR), ("p2a", self.b2a, LR3), ("p2b", self.b2b, HR)]:
            self.fills[key] = rect_px(x0, y - 10, x0 + 1, y + 10, c, 1)
        self.fill3 = [rect_px(a, y - 10, a + 1, y + 10, c, 1) for (a, b), c in zip(self.seg3, [LR3, LR, HR])]
        p[0].add(self.fills["p1"])
        p[1].add(self.fills["p2a"], self.fills["p2b"])
        p[2].add(*self.fill3)
        for g in self.panels:
            self.root.add(g)
        self.root.remove(self.p3, self.p3f)
        self.root.add(self.p3, self.p3f)

    def noisy(self, x0, eps, t):
        a = (1 - t) * x0 + t * eps
        out = np.empty(x0.shape[:2] + (4,), np.uint8)
        out[..., :3] = np.clip((a + 1) * 127.5, 0, 255)
        out[..., 3] = 255
        return out

    def set_img(self, role, src, t, op=1.0):
        m, frame, size = self.imgs[role]
        m.pixel_array = self.noisy(self.x0[src], self.eps[role], t)
        m.set_opacity(op)
        frame.set_stroke(opacity=op)

    def set_fill(self, r, x0, x1, y, frac):
        resize_rect(r, x0, y - 10, x0 + max(frac, 1e-3) * (x1 - x0), y + 10)
        r.set_fill(opacity=1 if frac > 0.002 else 0)

    def frame(self, t):
        b0, b1, b2 = (d for _, d in self.BEATS)
        # panel visibility
        a1 = 1.0
        a2 = smooth(seg(t, b0, b0 + 0.4))
        a3 = smooth(seg(t, b0 + b1, b0 + b1 + 0.4))
        for g, a in zip(self.panels, (a1, a2, a3)):
            if getattr(g, "_a", None) != a:
                for m in g.submobjects:
                    if getattr(m, "_stroke_only", False):
                        m.set_stroke(opacity=a)
                    else:
                        m.set_opacity(a)
                g._a = a
        # tick (steps done, 0..50) of each panel
        k1 = 50 * seg(t, 0.5, 0.5 + self.RUN)
        k2 = 50 * seg(t, b0 + 0.6, b0 + 0.6 + self.RUN)
        k3 = 50 * seg(t, b0 + b1 + 0.6, b0 + b1 + 0.6 + self.RUN)
        # panel 1
        self.set_img("p1", 300, sigma_at(S50, k1))
        self.set_fill(self.fills["p1"], *self.b1, k1 / 50)
        # panel 2: model 1 runs 25 steps on the small image, then model 2 runs 25 steps on the big one
        ka, kb = min(k2, 25), max(0.0, k2 - 25)
        self.set_img("p2a", 75, sigma_at(S25, ka), a2)
        self.set_img("p2b", 300, sigma_at(S25, kb) if kb > 0 else 1.0, a2 * (0.25 + 0.75 * smooth((k2 - 24.5) / 2)))
        self.set_fill(self.fills["p2a"], *self.b2a, ka / 25)
        self.set_fill(self.fills["p2b"], *self.b2b, kb / 25)
        for r in (self.fills["p2a"], self.fills["p2b"]):
            r.set_fill(opacity=r.get_fill_opacity() * a2)
        # panel 3: 1/4 for steps 1-10, 1/2 for 11-18, full for 19-50; the image grows (0.3 s) at each switch
        sig = sigma_at(S50, k3)
        g1 = smooth((k3 - 10) / 4)
        g2 = smooth((k3 - 18) / 4)
        size = 75 + 75 * g1 + 150 * g2
        src = 300 if k3 >= 18 else 150 if k3 >= 10 else 75
        x = self.noisy(self.x0[src], self.eps["p3"][src], sig)
        if src != 300:
            r = 300 // src
            x = x.repeat(r, 0).repeat(r, 1)
        self.p3.pixel_array = x
        self.p3.height = U(size)
        self.p3.move_to(self.p3c)
        c = interpolate_color(ManimColor(LR3), ManimColor(LR), g1) if g2 <= 0 else interpolate_color(ManimColor(LR), ManimColor(HR), g2)
        self.p3f.set_stroke(color=c, opacity=a3).set_width(U(size) + U(3)).move_to(self.p3c)
        self.p3.set_opacity(a3)
        for i, (lo, hi) in enumerate([(0, 10), (10, 18), (18, 50)]):
            a, b = self.seg3[i]
            frac = float(np.clip((k3 - lo) / (hi - lo), 0, 1))
            self.set_fill(self.fill3[i], a, b - (1.5 if i < 2 else 0), self.b3[2], frac)
            self.fill3[i].set_fill(opacity=self.fill3[i].get_fill_opacity() * a3)


# ================================================================== S02 spd-when
class S02_SpdWhen(Beats):
    """We pick the stages, the noise schedule picks when. Left: image power (power law), the noise level, the frontier
    and the band each grid can hold. Right: the token grid (SPEED corgi, noise = t). Bottom: the 50 steps, coloured by
    grid. Click 1: steps 1-10, grow at t = 0.93. Click 2: steps 11-18, grow at t = 0.85. Click 3: steps 19-50."""
    # beat plan: (j from, j to, run seconds, grow?, marks after)
    PLAN = [(1, 11, 3.0, True), (11, 19, 2.6, True), (19, 50, 4.5, False)]
    MORPH = 0.8
    BEATS = [("step1", 1.0), ("quarter", 3.0 + 0.8 + 0.6), ("half", 2.6 + 0.8 + 0.6), ("full", 4.5 + 0.6)]
    # plot box (slide px)
    L, R, TOP, BOT = 150, 1110, 165, 605
    GRID_C = (1550, 295)
    GRID = 330

    def lx(self, w):
        return self.L + (self.R - self.L) * np.log(w) / np.log(64)

    def ly(self, p):
        return self.TOP + (self.BOT - self.TOP) * (np.log10(400) - np.log10(p)) / (np.log10(400) - np.log10(0.03))

    @staticmethod
    def Pw(w):
        return PA * np.power(w, -PB)

    def build(self):
        L, R, TOP, BOT, lx, ly = self.L, self.R, self.TOP, self.BOT, self.lx, self.ly
        st = VGroup()
        for (a, b, c, op) in [(1, 16, LR3, 0.22), (16, 32, LR, 0.16), (32, 64, HR, 0.16)]:
            st.add(rect_px(lx(a), TOP, lx(b), BOT, c, op))
        st.add(place(T("1/4 grid holds", 26, "#2FA85A"), (lx(1) + lx(16)) / 2, TOP - 24))
        st.add(place(T("+ 1/2 grid", 26, LR), (lx(16) + lx(32)) / 2, TOP - 24))
        st.add(place(T("+ full grid", 26, HR), (lx(32) + lx(64)) / 2, TOP - 24))
        self.add(st)
        self.drown = rect_px(L, TOP, R, BOT, RED, 0.13)
        self.root.add(self.drown)
        ax = VGroup(hline(L, R, BOT, "#666666", 2), vline(L, TOP, BOT, "#666666", 2))
        for w, lab in [(16, "1/4 grid"), (32, "1/2 grid")]:
            ax.add(vline(lx(w), TOP, BOT, "#CFCFCF", 2, dash=(7, 7)))
            ax.add(place(T("edge of", 23, DIM), lx(w), BOT + 22))
            ax.add(place(T(lab, 23, DIM), lx(w), BOT + 48))
        ax.add(place(T("low", 23, DIM), L + 4, BOT + 24, "l"))
        ax.add(place(T("high", 23, DIM), R, BOT + 24, "r"))
        ax.add(place(T("frequency (log)", 25, DIM), (L + R) / 2 - 140, BOT + 82))
        ylab = T("power (log)", 25, DIM).rotate(PI / 2)
        ax.add(place(ylab, L - 62, (TOP + BOT) / 2))
        ws = np.geomspace(1, 64, 121)
        ax.add(poly([(lx(w), ly(self.Pw(w))) for w in ws], "#5A5A5A", 4))
        ax.add(place(T("image power: a power law", 25), lx(1.5) + 8, ly(self.Pw(1.5)) - 26, "l"))
        self.add(ax)
        self.sig = VMobject(stroke_color=WHITE, stroke_width=sw(5))
        self.floor = hline(L, R, TOP, "#FF8A80", 3, dash=(12, 8))
        self.floorlab = T("noise level", 25, "#FF8A80")
        self.front = vline(L, TOP, BOT, AMBER, 4)
        self.dot = Dot(P(L, TOP), radius=U(9), color=AMBER)
        self.frontlab = T("frontier", 25, AMBER)
        self.root.add(self.sig, self.floor, self.floorlab, self.front, self.dot, self.frontlab)

        # token grid
        self.at = Atoms(os.path.join(DATA, "corgi.png"), 64, seed=5)
        self.Ug = {s: self.at.uniform(s) for s in (16, 8, 4)}
        self.field = Field(64, U(self.GRID), P(*self.GRID_C), pool=256)
        self.root.add(self.field)
        self.read = {}
        for jj in range(1, 51):
            tt = S50[jj - 1]
            self.read[jj] = place(T(f'step {col("<b>" + str(jj) + "</b>", AMBER)} of 50 · t = {col("<b>" + f"{tt:.2f}" + "</b>", AMBER)}', 28, DIM),
                                  self.GRID_C[0], 546)
        self.preload(*self.read.values())
        self.grid_lab = [place(T(f'{col(a, STAGE_TXT[k])} {col("· " + b, DIM)}', 30, bold=False), self.GRID_C[0], 500)
                         for k, (a, b) in enumerate([("<b>1/4 res</b>", "1/16 of the tokens"),
                                                     ("<b>1/2 res</b>", "1/4 of the tokens"),
                                                     ("<b>full res</b>", "all tokens")])]
        self.preload(*self.grid_lab)

        # 50-step bar: cells from 140 to 1780 px, y 765..805
        self.bx0, self.bx1 = 140, 1780
        cw = (self.bx1 - self.bx0) / 50
        self.cells_bg = VGroup(*[rect_px(self.bx0 + i * cw + 1.5, 765, self.bx0 + (i + 1) * cw - 1.5, 805, "#1A1A1A", 1, radius=3)
                                 for i in range(50)])
        self.add(self.cells_bg)
        self.cells = [rect_px(self.bx0 + i * cw + 1.5, 765, self.bx0 + (i + 1) * cw - 1.5, 805,
                              STAGE_COL[stage_of(i + 1)], 1, radius=3) for i in range(50)]
        for c in self.cells:
            c.set_fill(opacity=0)
            self.root.add(c)
        bx = lambda j: self.bx0 + cw * j
        self.add(place(T("t = 1", 26, DIM), bx(0), 730), place(T("t = 0", 26, DIM), bx(50), 730),
                 place(T("50 denoising steps", 26, DIM), bx(25), 730))
        self.marks = []
        for k, (j, tt) in enumerate([(10, T1), (18, T2)], start=1):
            g = VGroup(place(T(f"t = {tt:.2f}", 26, AMBER), bx(j), 730), vline(bx(j), 751, 813, AMBER, 3))
            self.marks.append((k, g))
        for k, (x, lab) in enumerate([(5, "1/4 res · 10 steps"), (14, "1/2 res · 8 steps"), (34, "full res · 32 steps")], start=1):
            self.marks.append((k, place(T(lab, 26, STAGE_TXT[k - 1]), bx(x), 836)))
        for _, g in self.marks:
            g.set_opacity(0)
            self.root.add(g)

    # timeline -> (j, grid morph (stage from, stage to, p) or None, marks level)
    def state(self, t):
        b = [d for _, d in self.BEATS]
        if t <= b[0]:
            return 1.0, (0, 0, 1.0), 0.0
        t -= b[0]
        lvl = 0
        for k, (j0, j1, run, grow) in enumerate(self.PLAN):
            dur = b[k + 1]
            if t <= dur or k == len(self.PLAN) - 1:
                j = j0 + (j1 - j0) * smooth(seg(t, 0, run))
                if grow:
                    p = seg(t, run, run + self.MORPH)
                    g = (k, k + 1, p)
                    mk = lvl + smooth(seg(t, run + self.MORPH, run + self.MORPH + 0.3))
                else:
                    g = (2, 2, 1.0)
                    mk = lvl + smooth(seg(t, run, run + 0.3))
                return j, g, mk
            t -= dur
            lvl += 1
        return 50.0, (2, 2, 1.0), 3.0

    def frame(self, t):
        L, R, TOP, BOT, lx, ly = self.L, self.R, self.TOP, self.BOT, self.lx, self.ly
        j, (sa, sb, p), mk = self.state(t)
        sig_t = sigma_at(S50, j - 1)
        wf = frontier(sig_t)
        wc = min(64.0, wf)
        if wf >= 1:
            ws = np.geomspace(1, max(wc, 1.0001), 121)
            self.sig.set_points_as_corners([P(lx(w), ly(self.Pw(w))) for w in ws])
            self.sig.set_stroke(opacity=1)
        else:
            self.sig.set_points_as_corners([P(L, TOP), P(L, TOP)])
            self.sig.set_stroke(opacity=0)
        yf = TOP if wf < 1 else BOT if wf > 64 else float(np.clip(ly(self.Pw(wf)), TOP, BOT))
        self.floor.move_to(P((L + R) / 2, yf))
        place(self.floorlab, R - 8, max(TOP + 22, yf - 18), "r")
        resize_rect(self.drown, L, yf, R, BOT)
        self.drown.set_fill(opacity=0.13 if BOT - yf > 0.5 else 0)
        xf = L if wf < 1 else lx(wc)
        vis = 0 if (wf < 1 or wf > 64) else 1
        self.front.move_to(P(xf, (TOP + BOT) / 2)).set_stroke(opacity=vis)
        self.dot.move_to(P(xf, yf)).set_fill(opacity=vis)
        if xf > R - 130:
            place(self.frontlab, xf - 12, TOP + 24, "r")
        else:
            place(self.frontlab, xf + 12, TOP + 24, "l")
        self.frontlab.set_opacity(vis)
        # bar cells: cell i fills as j passes i + 1 (cell 0 is lit at step 1, as the JS)
        for i, c in enumerate(self.cells):
            c.set_fill(opacity=float(np.clip(j - i, 0, 1)))
        # token grid
        at = self.at
        sizes = [16, 8, 4]
        if sa == sb or p >= 1:
            s_now = sb if p >= 1 else sa
            st = at.geom(self.Ug[sizes[s_now]], sig_t)
        else:
            A = at.geom(self.Ug[sizes[sa]], sig_t)
            B = at.geom(self.Ug[sizes[sb]], sig_t)
            st = lerp_state(A, B, morph_weights(at, self.Ug[sizes[sa]], self.Ug[sizes[sb]], p, (32, 32), lag=0.35))
        self.field.draw(st, gap_cells=0.8, level_ref=4.0)
        stage_lab = sb if p >= 0.5 else sa
        self.swap("gridlab", self.grid_lab[stage_lab])
        self.swap("read", self.read[int(np.floor(j + 1e-6))])
        for k, g in self.marks:
            g.set_opacity(float(np.clip(mk - (k - 1), 0, 1)))


# ================================================================== S03 lot-pipeline
class S03_LotPipe(Beats):
    """One LoT denoising step. x_t is the full-resolution latent (4,096 tokens). Click 1: the layout mask. Click 2:
    the mask projects x_t into 1,546 LoT tokens (the grid slides over and merges per region). Click 3: the DiT runs
    on the short sequence. Click 4: per-size heads give a full-resolution flow (4,096 values). Click 5: the loop."""
    BEATS = [("xt", 0.6), ("mask", 1.0), ("project", 3.0), ("dit", 1.0), ("heads", 1.7), ("loop", 1.8)]
    NOISE = 0.45

    def build(self):
        at = self.at = Atoms(os.path.join(DATA, "girl_corgi.jpg"), 64, seed=7)
        lot = [tuple(x) for x in json.load(open(os.path.join(DATA, "corgi_layout.json")))["layout"]]
        self.U1 = at.uniform(1)
        self.LOT = at.from_list(lot)
        S = U(360)
        self.cx = {"xt": (260, 510), "lot": (860, 510), "out": (1660, 510)}
        # x_t (static until the loop beat), the moving copy, the mask, the flow out
        self.f_xt = Field(64, S, P(*self.cx["xt"]), pool=4096)
        self.f_lot = Field(64, S, P(*self.cx["xt"]), pool=4096)
        self.f_mask = Field(64, U(180), P(560, 208), pool=1546)
        self.f_out = Field(64, S, P(*self.cx["out"]), pool=4096)
        self.root.add(self.f_xt, self.f_mask, self.f_lot, self.f_out)
        self.mask_state = at.geom(self.LOT)
        self.clean_out = at.geom(self.U1)
        self.f_mask.draw(self.mask_state, gap_cells=0.2, plain=True)
        self.out_x = self.clean_out["x"].copy()

        def lab(x, title, sub, title_color=WHITE, bold=False):
            return VGroup(place(T(title, 30, title_color, bold=bold), x, 722),
                          place(T(sub, 26, DIM), x, 760))

        self.L_xt = lab(260, f"full-resolution latent <i>x</i>{sub('<i>t</i>')}", "4,096 tokens, noisy")
        self.add(self.L_xt)
        self.L_mask = VGroup(place(T("layout mask", 30), 668, 158, "l"), place(T("from the control signal:", 26, DIM), 668, 194, "l"),
                             place(T("token size per region", 26, DIM), 668, 228, "l"))
        self.A_mask = GrowArrow2([(560, 306), (560, 492)], DIM, dash=(8, 6))
        self.A_proj = GrowArrow2([(452, 510), (670, 510)], WHITE)
        self.L_proj = VGroup(place(T("project", 24, DIM), 559, 540), place(T("by the mask", 24, DIM), 559, 568))
        self.L_lot1 = place(T("LoT tokens", 30), 860, 722)
        self.L_lot2 = place(T("1,546 tokens: one per region", 26, DIM), 860, 760)
        self.A_dit = GrowArrow2([(1052, 510), (1128, 510)], WHITE)
        self.dit = VGroup(rect_px(1130, 390, 1320, 630, BOX, 1, stroke=BOX_STROKE, spx=2, radius=14), place(T("DiT", 44), 1225, 510))
        self.L_dit = VGroup(place(T("runs on the", 24, DIM), 1225, 660), place(T("short sequence", 24, DIM), 1225, 690))
        self.L_heads = VGroup(place(T("per-size", 24, DIM), 1396, 455), place(T("heads", 24, DIM), 1396, 483))
        self.A_out = GrowArrow2([(1326, 510), (1470, 510)], WHITE)
        self.L_out = VGroup(place(T("full-resolution flow", 30, HR, bold=True), 1660, 722),
                            place(T("one value for each of 4,096 patches", 26, DIM), 1660, 760))
        self.loop = GrowArrow2([(1660, 792), (1660, 846), (260, 846), (260, 800)], AMBER, dash=(10, 7))
        self.L_loop = place(T(f"next step: update <i>x</i>{sub('<i>t</i>')} on the full grid, then project again", 28, AMBER), 960, 884)
        for m in (self.L_mask, self.A_mask, self.A_proj, self.L_proj, self.L_lot1, self.L_lot2, self.A_dit, self.dit,
                  self.L_dit, self.L_heads, self.A_out, self.L_out, self.loop, self.L_loop):
            self.root.add(m)
        self.b = np.cumsum([0] + [d for _, d in self.BEATS])

    def frame(self, t):
        at, b = self.at, self.b
        # beat 5: x_t takes the step (a little less noise)
        nz = self.NOISE - 0.1 * smooth(seg(t, b[5] + 0.9, b[5] + 1.5))
        if getattr(self, "_nz", None) != nz:
            self.f_xt.draw(at.geom(self.U1, nz), gap_cells=0.2)
            self._nz = nz
        # beat 1: mask
        am = smooth(seg(t, b[1], b[1] + 0.5))
        self.f_mask.set_opacity(am)
        self.L_mask.set_opacity(1 if t >= b[1] else 0)
        self.A_mask.grow(smooth(seg(t, b[1] + 0.2, b[1] + 0.7)))
        # beat 2: projection arrow, the copy slides over, then merges per region
        ap = smooth(seg(t, b[2], b[2] + 0.4))
        self.A_proj.grow(ap)
        self.L_proj.set_opacity(1 if t >= b[2] else 0)
        slide = smooth(seg(t, b[2] + 0.2, b[2] + 0.9))
        merge = seg(t, b[2] + 1.0, b[2] + 2.6)
        if t < b[2] + 0.2:
            self.f_lot.submobjects = []
        else:
            c = (1 - slide) * np.array(self.cx["xt"], float) + slide * np.array(self.cx["lot"], float)
            self.f_lot.center_pt = P(*c)
            A = at.geom(self.U1, self.NOISE)
            if merge <= 0:
                st = A
            else:
                B = at.geom(self.LOT, self.NOISE)
                st = lerp_state(A, B, morph_weights(at, self.U1, self.LOT, merge, (24, 30), lag=0.5))
            e = ease(merge)
            self.f_lot.draw(st, gap_cells=0.2 + 0.05 * e)
        self.L_lot1.set_opacity(1 if t >= b[2] + 0.2 else 0)
        self.L_lot2.set_opacity(1 if t >= b[2] + 2.6 else 0)
        # beat 3: DiT
        self.A_dit.grow(smooth(seg(t, b[3], b[3] + 0.3)))
        self.dit.set_opacity(smooth(seg(t, b[3] + 0.1, b[3] + 0.6)))
        self.L_dit.set_opacity(1 if t >= b[3] else 0)
        # beat 4: heads, flow out sweeps in left to right
        self.L_heads.set_opacity(1 if t >= b[4] else 0)
        self.A_out.grow(smooth(seg(t, b[4], b[4] + 0.4)))
        sweep = seg(t, b[4] + 0.3, b[4] + 1.3)
        if sweep <= 0:
            self.f_out.submobjects = []
        elif getattr(self, "_sweep", None) != min(sweep, 1.0):
            self._sweep = min(sweep, 1.0)
            st = dict(self.clean_out)
            st["a"] = smooth((sweep * 1.25 * 64 - self.out_x) / 8)
            self.f_out.draw(st, gap_cells=0.2)
        self.L_out.set_opacity(1 if t >= b[4] else 0)
        # beat 5: loop arrow draws in
        self.loop.grow(smooth(seg(t, b[5], b[5] + 1.0)))
        self.L_loop.set_opacity(1 if t >= b[5] else 0)


# ================================================================== S04 cost
class S04_Cost(Beats):
    """Cost grows with tokens: 16 x 16 = 256 blue tokens; click: 2x resolution -> 32 x 32 = 1,024 tokens, and the
    cost of one denoising step grows from 25% to 100% (every token goes through every layer, attention and MLP)."""
    BEATS = [("tokens_256", 0.6), ("tokens_1024", 1.4 + 0.4)]

    def build(self):
        self.at = Atoms(os.path.join(DATA, "corgi.png"), 32, seed=1)
        self.U2, self.U1 = self.at.uniform(2), self.at.uniform(1)
        self.field = Field(32, U(621), P(177 + 310.5, 216 + 310.5), pool=1024)
        self.root.add(self.field)
        self.n256 = place(T("256 tokens", 36, HR), 487.5, 872)
        self.n1024 = place(T("1,024 tokens", 36, HR), 487.5, 872)
        self.preload(self.n256, self.n1024)
        g = VGroup(place(T("one DiT block, run for every token", 26, DIM), 1010, 276, "l"))
        for x0, x1, lab in [(1010, 1381, "attention"), (1399, 1770, "MLP")]:
            g.add(rect_px(x0, 304, x1, 392, BOX, 1, stroke=BOX_STROKE, spx=2, radius=10), place(T(lab, 34), (x0 + x1) / 2, 348))
        g.add(place(T("cost per denoising step", 26, DIM), 1010, 452, "l"))
        g.add(rect_px(1010, 476, 1770, 522, BLACK, 0, stroke=GHOST, spx=2, radius=6))
        self.add(g)
        self.bar = rect_px(1012, 478, 1012 + 189, 520, AMBER, 1, radius=4)
        self.root.add(self.bar)

    def frame(self, t):
        b0 = self.BEATS[0][1]
        p = seg(t, b0, b0 + 1.4)
        at = self.at
        A, B = at.geom(self.U2), at.geom(self.U1)
        for st in (A, B):
            st["rgb"] = np.tile(np.array(color_to_rgb(HR)), (len(st["x"]), 1))
        st = lerp_state(A, B, morph_weights(at, self.U2, self.U1, p, (16, 16), lag=0.5)) if p > 0 else A
        e = ease(p)
        # one gap = 0.2 of the finest token on screen (2 cells -> 1 cell)
        self.field.draw(st, gap_cells=0.4 - 0.2 * e, level_ref=2.0 - e, plain=True)
        w = 0.25 + 0.75 * smooth(p)
        resize_rect(self.bar, 1012, 478, 1012 + w * 756, 520)
        self.swap("n", self.n1024 if p >= 1 else self.n256)


# ================================================================== S05 lot-budget
class S05_LotBudget(Beats):
    """Flexible token budget: one LoT model at five token budgets (4,096 = full resolution down to 1,024), same prompt
    and seed. Left: the token layout (extent colours, from the semantic mask), right: the image. Beat 1: the car at
    4,096 tokens. Click 1: the budget steps down to 1,024; groups of tokens merge where the mask allows. Click 2: a
    second scene at 4,096. Click 3: it steps down to 1,024. Data: the deck's budget slider (data/budget.js)."""
    ITEMS = ("13712077_car", "5ipoNYbDnpE_building")
    BUDGETS = (4096, 3328, 2560, 1792, 1024)
    MORPH, HOLD = 0.5, 0.55
    SW = 0.6                                           # scene switch
    BEATS = [("car_full", 0.6), ("car_sweep", 4 * (0.5 + 0.55)), ("building_full", 0.6 + 0.4), ("building_sweep", 4 * (0.5 + 0.55))]
    LAY_C, IMG_C, SIDE = (690, 445), (1290, 445), 560

    def build(self):
        self.at = Atoms(os.path.join(DATA, "girl_corgi.jpg"), 64)       # geometry only (plain colours)
        self.lays, self.imgs, self.prompts, self.fields = [], [], [], []
        for k, item in enumerate(self.ITEMS):
            d = json.load(open(os.path.join(DATA, "budget", f"{item}.json")))
            by = {b["B"]: b for b in d["budgets"]}
            lay = {}
            for B in self.BUDGETS:
                leaves = [(r, c, h) for r, c, h, w in by[B]["layout"]]
                assert all(h == w for r, c, h, w in by[B]["layout"])
                lay[B] = self.at.from_list(leaves)
            self.lays.append(lay)
            ims = {}
            for B in self.BUDGETS:
                m = ImageMobject(os.path.join(DATA, "budget", f"{item}_B{B}.jpg"))
                m.height = U(self.SIDE)
                m.move_to(P(*self.IMG_C))
                m.set_opacity(0)
                self.root.add(m)
                ims[B] = m
            self.imgs.append(ims)
            first = d["prompt"].split(",")[0]
            pr = place(T(f"“{first}”", 22, DIM, italic=True), 990, 135)
            self.prompts.append(pr)
            f = Field(64, U(self.SIDE), P(*self.LAY_C), pool=4096)
            self.fields.append(f)
            self.root.add(f)
        self.preload(*self.prompts)
        # counts: "N tokens of 4,096 · X× fewer"
        self.counts = {B: place(T(f'{col("<b>" + f"{B:,}" + "</b>", AMBER)} tokens of 4,096 · {4096 / B:.2f}× fewer', 30), 990, 765)
                       for B in self.BUDGETS}
        self.preload(*self.counts.values())
        # budget bar: 1,024 (left) ... 4,096 (right), amber fill up to the current budget
        self.bx0, self.bx1, self.by = 470, 1510, 822
        self.add(rect_px(self.bx0, self.by - 6, self.bx1, self.by + 6, "#2A2A2A", 1, radius=6))
        for B in self.BUDGETS:
            x = self.bx(B)
            self.add(vline(x, self.by - 14, self.by + 14, "#555555", 2))
            self.add(place(T(f"{B:,}" + (" (full)" if B == 4096 else ""), 22, DIM), x, self.by + 36))
        self.fill = rect_px(self.bx0, self.by - 6, self.bx1, self.by + 6, AMBER, 1, radius=6)
        self.knob = Dot(P(self.bx1, self.by), radius=U(11), color=AMBER)
        self.root.add(self.fill, self.knob)
        key = VGroup()
        for i, (s, c) in enumerate([(1, HR), (2, LR), (4, LR3)]):
            key.add(rect_px(1640, 300 + 40 * i, 1664, 324 + 40 * i, c, 0.9, radius=3), place(T(f"{s}×{s}", 22, DIM), 1676, 312 + 40 * i, "l"))
        self.add(key)

    def bx(self, B):
        return self.bx0 + (self.bx1 - self.bx0) * (B - 1024) / (4096 - 1024)

    def sweep(self, t):
        """Budget position (float index into BUDGETS) and morph progress at time t into a sweep beat."""
        step = self.MORPH + self.HOLD
        k = min(int(t // step), 3)
        p = seg(t - k * step, 0, self.MORPH)
        return k, p

    def frame(self, t):
        b = np.cumsum([0] + [d for _, d in self.BEATS])
        # which scene, which budget step, morph progress
        if t < b[2]:
            scene = 0
            k, p = (0, 0.0) if t < b[1] else self.sweep(t - b[1])
            if t < b[1]:
                k, p = 0, 0.0
            sw_out = 0.0
        else:
            scene = 1
            k, p = (0, 0.0) if t < b[3] else self.sweep(t - b[3])
        sw = smooth(seg(t, b[2], b[2] + self.SW))           # car fades out, building fades in
        for s_i in (0, 1):
            f, lay, ims = self.fields[s_i], self.lays[s_i], self.imgs[s_i]
            vis = (1 - sw) if s_i == 0 else sw
            if s_i == 0:
                kk, pp = (k, p) if scene == 0 else (3, 1.0)
            else:
                kk, pp = (k, p) if scene == 1 else (0, 0.0)
            B0, B1 = self.BUDGETS[kk], self.BUDGETS[min(kk + 1, 4)]
            if vis <= 0:
                if getattr(f, "_vis", 1) != 0:
                    f.draw(self.at.geom(lay[B0]), gap_cells=0.2, plain=True, alpha=0.0)
                    f._vis = 0
                for m in ims.values():
                    m.set_opacity(0)
                continue
            f._vis = vis
            A = self.at.geom(lay[B0])
            if pp > 0 and B1 != B0:
                st = lerp_state(A, self.at.geom(lay[B1]), morph_weights(self.at, lay[B0], lay[B1], pp, (32, 32), lag=0.4))
            else:
                st = A
            f.draw(st, gap_cells=0.2, plain=True, alpha=0.9 * vis)
            e = smooth(pp)
            for B, m in ims.items():
                o = (1 - e) if B == B0 else e if (B == B1 and B1 != B0) else 0.0
                m.set_opacity(o * vis)
        # labels and bar follow the scene on screen
        kk, pp = (k, p)
        B0, B1 = self.BUDGETS[kk], self.BUDGETS[min(kk + 1, 4)]
        Bnow = B1 if pp >= 1 else B0
        if scene == 1 and t < b[2] + self.SW:
            Bnow, Bx = 4096, 1024 + (4096 - 1024) * sw
        else:
            Bx = B0 + (B1 - B0) * smooth(pp)
            if scene == 1:
                pass
        if scene == 0 and t >= b[2]:
            Bx = 1024
        self.swap("prompt", self.prompts[scene])
        self.swap("count", self.counts[Bnow])
        x = self.bx(Bx)
        resize_rect(self.fill, self.bx0, self.by - 6, max(x, self.bx0 + 1), self.by + 6)
        self.knob.move_to(P(x, self.by))
