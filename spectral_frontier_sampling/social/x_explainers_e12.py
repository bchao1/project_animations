"""Spectral Tracing explainer E12_Test (2026-11-19): the test our sampler runs at every step, a clearer M4.

Part 1, side by side, the same image (the climber, cinematic 14, paper Fig. 1) at two steps on the same latent, the two
steps of paper Fig. 3: left a step where the latent is kept, right a step where it grows. Each panel: the clean estimate
x0hat at its latent size (drawn to scale), and the power plot: the resolved low frequencies (white dots), the online
estimate through them (solid amber) and extended past them (dashed amber) to the latent's edge, the noise floor at the
next noise level (blue), and the estimate at the edge (the marked dot). Keep: the dot is below the floor (hollow).
Grow: the dot is above the floor (filled); the dashed line runs on to the first ring below the floor, the new edge, and
x0hat grows to the new latent.
Part 2, one continuous run: every step plays the same test, fast; the latent grows in small steps and the traced
schedule fills in on the compute-scaled spectrogram.
2026-12-05 (review at 27 s): part 2 drops the black spectral-frontier line (only our traced line stays); the three
panels now have equal widths (the spectrogram was squished) and tighter margins and gaps.

Data: data/e12_rule.json from precompute_e12.py: the paper's Fig. 3 code (fig5_v10.py) on the paper's rule inputs, with
asserts that every estimate, keep / grow decision and new grid equal the release run's trace. x0hat frames:
data/capture_v3/14 (the same run; its schedule equals the stored one). The solid part through the dots is drawing only
(a cubic in ln frequency pinned to the online estimate at the last resolved ring, as paper Fig. 3); the dashed part is
the rule's online estimate. Both include ln u, as the shipped test does.

    ./render_clips.sh l x_explainers_e12.py E12_Test     (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, Spec, data)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

RULE = json.load(open(os.path.join(SOC, "data", "e12_rule.json")))
ST = {s["i"]: s for s in RULE["steps"]}
NEWC = "#FF8A65"                      # the new edge (orange, as the paper's "right below the floor" dot)
XL, XR, YL, YH = 1.7, 140.0, -3.5, 7.4


class Plot:
    """a power plot: log frequency across (rings 2..128), ln power up."""

    def __init__(self, center, w, h, fs=20, xr=XR):
        self.c, self.w, self.h, self.xr = np.array(center, float), w, h, xr
        self.o = self.c - np.array([w / 2, h / 2, 0])
        o = self.o
        self.axes = VGroup(Line(o, o + RIGHT * w, stroke_width=2, color=GREY_B), Line(o, o + UP * h, stroke_width=2, color=GREY_B),
                           tx("frequency →", fs, GREY_B).next_to(o + RIGHT * w / 2, DOWN, buff=0.12),
                           tx("power →", fs, GREY_B).rotate(PI / 2).next_to(o + UP * h / 2, LEFT, buff=0.12))

    def P(self, f, y):
        x = (np.log(f) - np.log(XL)) / (np.log(self.xr) - np.log(XL)) * self.w
        return self.o + np.array([x, (np.clip(y, YL, YH) - YL) / (YH - YL) * self.h, 0])

    def floor(self, s, label=True, fs=18):
        y = s["floor"]
        g = VGroup()
        if y > YH:
            return g
        g.add(Line(self.P(XL, y), self.P(self.xr, y), color=NOISE_C, stroke_width=3))
        if label:                     # under the line, at the left: the dots sit above the floor there
            g.add(tx("noise floor at the next step", fs, NOISE_C).next_to(self.P(XL, y), DOWN, buff=0.08, aligned_edge=LEFT).shift(RIGHT * 0.1))
        return g

    def dots(self, s, r=0.045):
        return VGroup(*[Dot(self.P(w, v), radius=r, color=WHITE) for w, v in zip(s["used"], s["mapped"])])

    def fit(self, s, sw=3.5):
        """solid through the dots (drawing only: a cubic in ln f pinned to the online estimate at the last resolved ring)."""
        u, m = np.array(s["used"], float), np.array(s["mapped"], float)
        if len(u) < 4:
            return VGroup()
        c = np.polyfit(np.log(u), m, 3)
        f1 = float(s["tt"][0])
        shift = s["line"][0] - np.polyval(c, np.log(f1))
        ff = np.geomspace(u.min(), f1, 30)
        return VMobject(stroke_color=OURS, stroke_width=sw).set_points_smoothly([self.P(f, np.polyval(c, np.log(f)) + shift) for f in ff])

    def line(self, s, upto, sw=3.5):
        """the rule's online estimate from the last resolved ring out to ring `upto` (dashed)."""
        tt, ln = np.array(s["tt"], float), np.array(s["line"], float)
        k = tt <= upto + 1e-6
        if k.sum() < 2:
            return VGroup()
        pts = [self.P(f, v) for f, v in zip(tt[k], ln[k])]
        return DashedVMobject(VMobject(stroke_color=OURS, stroke_width=sw).set_points_smoothly(pts), num_dashes=max(6, int(k.sum() / 1.5)), dashed_ratio=0.6)

    def edge(self, n, col=GREY_B, label=True, fs=18):
        g = VGroup(DashedLine(self.P(n / 2, YL), self.P(n / 2, YH), color=col, stroke_width=1.8, dash_length=0.07))
        if label:
            g.add(tx("edge of the latent", fs, col).next_to(self.P(n / 2, YH), UP, buff=0.06))
        return g

    def at(self, s, f):
        return float(np.interp(f, s["tt"], s["line"]))


def x0_img(i, h):
    m = ImageMobject(to_rgba(load_px(xhat(RUN, i), 512)))
    m.height = h
    return m


SCALE = 2.0 / 102                     # image side per latent side, so the two panels' latents are drawn to scale


class E12_Test(Scene):
    def construct(self):
        # ======================= part 1: keep vs grow, side by side (paper Fig. 3 steps, the same latent)
        KEEP, GROW = 38, 40
        sk, sg = ST[KEEP], ST[GROW]
        XS = (-3.85, 3.3)      # right panel a bit left, so "new edge" stays inside the frame
        IY = 2.05
        pl = [Plot([x, -0.95, 0], 5.6, 2.85, xr=72.0) for x in XS]      # part 1: rings up to 72, so the move is visible
        ims = [x0_img(KEEP, sk["n"] * SCALE).move_to([XS[0], IY, 0]), x0_img(GROW, sg["n"] * SCALE).move_to([XS[1], IY, 0])]
        heads = [tx(f"step {KEEP + 1}", 24, GREY_B).next_to(ims[0], LEFT, buff=0.35),
                 tx(f"step {GROW + 1}", 24, GREY_B).next_to(ims[1], LEFT, buff=0.35)]
        lab_x = tx("clean estimate", 20, GREY_B).next_to(ims[0], RIGHT, buff=0.35)
        lab_x2 = tx("clean estimate", 20, GREY_B).next_to(ims[1], RIGHT, buff=0.35)
        self.add(*ims, *heads, lab_x, lab_x2, pl[0].axes, pl[1].axes)
        self.wait(0.5)
        # resolved frequencies
        dk, dg = pl[0].dots(sk), pl[1].dots(sg)
        res = tx("resolved frequencies", 18, WHITE).next_to(pl[0].P(5, max(sk["mapped"])), RIGHT, buff=0.15)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dk], lag_ratio=0.03),
                  LaggedStart(*[FadeIn(d, scale=0.5) for d in dg], lag_ratio=0.03), FadeIn(res), run_time=1.0)
        # the estimate through them and out to the edge
        ek, eg = pl[0].edge(sk["n"]), pl[1].edge(sg["n"])
        self.play(Create(pl[0].fit(sk)), Create(pl[1].fit(sg)), FadeIn(ek), FadeIn(eg), run_time=0.8)
        self.play(Create(pl[0].line(sk, sk["n"] / 2)), Create(pl[1].line(sg, sg["n"] / 2)), run_time=0.9)
        # the noise floor at the next step
        self.play(FadeIn(pl[0].floor(sk)), FadeIn(pl[1].floor(sg)), run_time=0.6)
        # the test at the edge
        pk = Circle(radius=0.085, color=WHITE, stroke_width=3).move_to(pl[0].P(sk["n"] / 2, sk["P"]))
        pg = Dot(pl[1].P(sg["n"] / 2, sg["P"]), radius=0.095, color=OURS)
        vk = VGroup(tx("below the floor", 22, GREY_B), tx("keep", 34, WHITE, bold=True)).arrange(DOWN, buff=0.08).move_to([XS[0], -3.15, 0])
        vg = VGroup(tx("above the floor", 22, GREY_B), tx("grow", 34, OURS, bold=True)).arrange(DOWN, buff=0.08).move_to([XS[1], -3.15, 0])
        self.play(FadeIn(pk, scale=1.6), FadeIn(pg, scale=1.6), run_time=0.5)
        self.play(FadeIn(vk), FadeIn(vg), run_time=0.4)
        self.wait(0.8)
        # grow: the line runs on to the first ring below the floor = the new edge; x0hat grows
        n2 = sg["next"]
        more = pl[1].line(sg, n2 / 2)
        nd = Dot(pl[1].P(n2 / 2, pl[1].at(sg, n2 / 2)), radius=0.09, color=NEWC)
        ne = pl[1].edge(n2, NEWC, label=False)
        y_ar = pl[1].P(XL, YL + 0.55)[1]
        ar = Arrow([pl[1].P(sg["n"] / 2, YL)[0], y_ar, 0], [pl[1].P(n2 / 2, YL)[0], y_ar, 0], buff=0, color=NEWC,
                   stroke_width=4, max_tip_length_to_length_ratio=0.5, tip_length=0.14)
        nl = tx("new edge", 18, NEWC).next_to(pl[1].P(n2 / 2, (sg["floor"] + YH) / 2), RIGHT, buff=0.1)
        big = x0_img(GROW + 1, n2 * SCALE).move_to(ims[1])
        self.play(Create(more), run_time=0.7)
        self.play(FadeIn(nd, scale=1.5), FadeIn(nl), FadeIn(ne), GrowArrow(ar), run_time=0.6)
        self.play(FadeOut(ims[1]), FadeIn(big), run_time=0.6)
        self.wait(2.2)

        # ======================= part 2: the same test at every step, one continuous run
        cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0, fill_color=BLACK, fill_opacity=1)
        self.play(FadeIn(cover), run_time=0.4)
        self.clear()
        # 2026-12-05 review: three panels of equal width W (image : power plot : spectrogram = 1:1:1), 0.26 outer margins,
        # 0.6 gaps (room for the rotated y labels); the spectrogram was 2.9 wide, now W
        W, PY, PH, GAP, MG = 4.17, 0.55, 4.6, 0.6, 0.26
        x0 = -config.frame_width / 2 + MG
        IMC, BOX = np.array([x0 + W / 2, PY, 0]), W
        P2 = Plot([x0 + 1.5 * W + GAP, PY, 0], W, PH)
        sp = Spec(RUN, [x0 + 2.5 * W + 2 * GAP, PY, 0], W, PH, c=1.0)
        oc = ours_ceil(RUN)
        sides = Z["ours_14"]
        i_ = ValueTracker(0)
        cur = lambda: int(round(i_.get_value()))   # noqa: E731
        cache = {}

        def x0px(i):
            if i not in cache:
                cache[i] = to_rgba(load_px(xhat(RUN, i), 512))
            return cache[i]
        im = ImageMobject(x0px(0))
        im.height = BOX * sides[0] / 256
        im.move_to(IMC)

        def uim(m, dt):
            i = cur()
            m.pixel_array = x0px(i)
            m.height = BOX * sides[i] / 256
            m.move_to(IMC)
        im.add_updater(uim)
        la = tx("clean estimate", 24).move_to([IMC[0], PY + PH / 2 + 0.4, 0])
        stp = always_redraw(lambda: tx(f"step {cur() + 1} of {N}", 22, AMB).move_to(IMC + DOWN * (BOX / 2 + 0.3)))
        lt = tx("the test at every step", 24).move_to([P2.c[0], la.get_center()[1], 0])
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        lc = tx("traced latent size", 24).move_to([sp.center[0], la.get_center()[1], 0])
        stl = always_redraw(lambda: sp.stairs(oc, OURS, 4, upto=cur() + 1, halo=BLACK))
        colm = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=WHITE, stroke_width=1.5)
                             .move_to([sp.P(cur() + 0.5, 0)[0], sp.center[1], 0]))
        yl = tx("compute per step →", 18, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.1)
        VY = P2.o[1] - 0.85

        def test():
            i = cur()
            s = ST.get(i)
            g = VGroup()
            if s is None:                                  # the last steps run at full size: nothing to test
                g.add(tx("full size", 30, GREY_B, bold=True).move_to([P2.c[0], VY, 0]))
                return g
            g.add(P2.floor(s, label=False))
            if "line" not in s:
                g.add(tx("too noisy to read yet", 24, GREY_B).move_to(P2.o + np.array([P2.w / 2, 0.45, 0])),
                      tx("keep", 30, WHITE, bold=True).move_to([P2.c[0], VY, 0]))
                return g
            g.add(P2.dots(s, 0.04), P2.fit(s, 3), P2.line(s, s["n"] / 2, 3), P2.edge(s["n"], label=False))
            if s["fire"]:
                n2 = s["next"]
                g.add(P2.line(s, n2 / 2, 3), Dot(P2.P(s["n"] / 2, s["P"]), radius=0.085, color=OURS),
                      Dot(P2.P(n2 / 2, P2.at(s, n2 / 2)), radius=0.08, color=NEWC),
                      Arrow([P2.P(s["n"] / 2, YL)[0], P2.o[1] + 0.35, 0], [P2.P(n2 / 2, YL)[0], P2.o[1] + 0.35, 0], buff=0,
                            color=NEWC, stroke_width=4, max_tip_length_to_length_ratio=0.5, tip_length=0.13),
                      tx("grow", 30, OURS, bold=True).move_to([P2.c[0], VY, 0]))
            else:
                g.add(Circle(radius=0.08, color=WHITE, stroke_width=3).move_to(P2.P(s["n"] / 2, s["P"])),
                      tx("keep", 30, WHITE, bold=True).move_to([P2.c[0], VY, 0]))
            return g
        tm = always_redraw(test)
        key2 = VGroup(VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=NOISE_C, stroke_width=3), tx("noise floor at the next step", 18, NOISE_C)).arrange(RIGHT, buff=0.12),
                      VGroup(Dot(radius=0.06, color=OURS), tx("estimate at the edge", 18, GREY_B)).arrange(RIGHT, buff=0.12),
                      VGroup(Dot(radius=0.06, color=NEWC), tx("new edge", 18, NEWC)).arrange(RIGHT, buff=0.12)) \
            .arrange(RIGHT, buff=0.4).move_to([P2.c[0], -3.6, 0])
        self.add(im, la, stp, lt, P2.axes, tm, key2, sp.im, frame_c, lc, stl, colm, yl, cover)
        self.play(FadeOut(cover), run_time=0.4)
        self.remove(cover)
        self.wait(0.4)
        for i in range(N):
            i_.set_value(i)
            s = ST.get(i)
            if s is None:
                self.wait(0.3)
            elif "line" not in s:
                self.wait(0.08)
            elif s["fire"]:
                self.wait(0.75)
            else:
                self.wait(0.24)
        self.remove(colm)
        self.wait(1.6)
