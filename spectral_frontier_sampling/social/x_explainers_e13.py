"""Spectral Tracing explainer E13_ComputeAxis (2026-11-20): why the spectrogram's y axis can be re-spaced so that
area = compute.

Main idea (Brian): by Nyquist, frequency and resolution are tied (a latent of side n holds frequencies up to n/2), so the
height of a column is really a resolution, and resolution squared is the number of tokens. Height = resolution² =
tokens, so area = compute. The paper's FLOP model (attention adds a little at high resolution) is a short refinement at
the end.

1. Nyquist: a latent of side n and its spectrum disc of radius n/2 grow together.
2. Tokens: the smallest latent that holds frequency w has side 2w and w² tokens (2x2 patches); a small plot of tokens vs
   frequency (a parabola).
3. Re-space: the climber's spectrogram rows move from linear frequency to y = (w / 128)², token ticks on the right.
4. Payoff: the area under full res and under ours; the token ratio 5.4x, next to the measured 5.3x (M1, total_s).
5. Footnote: the FLOP model axis (paper, M3 and E7) shifts the rows a little more; the compute ratio is 5.8x.

Numbers: token ratio = 50 * 128² / sum (side/2)² over ours_14 (image tokens only) = 5.36; FLOP ratio = 50 / sum cost(side)
= 5.80 (sfs_v3 axis_y, F = aT + bT², T = (n/2)² + 512); measured end-to-end speedup 70.5 / 13.2 s = 5.33.

    ./render_clips.sh l x_explainers_e13.py E13_ComputeAxis   (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

FM = NF // 2                                   # 128: the highest frequency at full res (side 256)
_FG = np.linspace(0, FM, 1025)


def y_of_f(f, a):
    """row height fraction of frequency f. a = 0: linear frequency; 1: tokens, (f/128)²; 2: the paper's FLOP model."""
    f = np.asarray(f, float)
    lin, tok, flp = f / FM, (f / FM) ** 2, np.interp(f, AX_F, AX_Y)
    if a <= 1:
        return (1 - a) * lin + a * tok
    b = a - 1
    return (1 - b) * tok + b * flp


def f_of_yy(y, a):
    return np.interp(y, y_of_f(_FG, a), _FG)


class E13_ComputeAxis(Scene):
    def construct(self):
        ls = np.clip(LS[RUN], -4, 2)

        # ------------------------------------------------ 1. Nyquist: side n <-> frequencies up to n/2
        n = ValueTracker(32)
        GC, DC = np.array([-3.6, 0.35, 0]), np.array([2.4, 0.35, 0])
        SMAX = 4.2

        def grid():
            nn = int(round(n.get_value()))
            s = SMAX * nn / 256
            g = VGroup(Square(s, stroke_color=OURS, stroke_width=2.5, fill_color=OURS, fill_opacity=0.10).move_to(GC))
            k = nn // 2                                      # token cells (2x2 patches): draw them while they are legible
            if k <= 48:
                op = 0.55 if k <= 24 else 0.55 * (48 - k) / 24
                for j in range(1, k):
                    x = GC[0] - s / 2 + s * j / k
                    y = GC[1] - s / 2 + s * j / k
                    g.add(Line([x, GC[1] - s / 2, 0], [x, GC[1] + s / 2, 0], stroke_width=0.8, color=OURS, stroke_opacity=op),
                          Line([GC[0] - s / 2, y, 0], [GC[0] + s / 2, y, 0], stroke_width=0.8, color=OURS, stroke_opacity=op))
            g.add(tx(f"latent: side {nn}", 26, AMB).next_to(GC + DOWN * SMAX / 2, DOWN, buff=0.25))
            return g

        full2d = map2d_pixels(N - 1)                       # the climber's final 2D spectrum (512 px, radius 256 px = ring 128)
        H2 = full2d.shape[0]
        yy, xx = np.mgrid[0:H2, 0:H2]
        rr = np.hypot(yy - H2 / 2 + 0.5, xx - H2 / 2 + 0.5) / (H2 / 2)
        spec_im = ImageMobject(full2d)
        spec_im.height = SMAX
        spec_im.move_to(DC)

        def upd_spec(m, dt):
            a_ = full2d.copy()
            a_[rr > n.get_value() / 256, 3] = 0                # only the frequencies this latent can hold
            m.pixel_array = a_
        spec_im.add_updater(upd_spec)

        def disc():
            nn = int(round(n.get_value()))
            r = SMAX / 2 * nn / 256
            return VGroup(Circle(radius=SMAX / 2, stroke_color="#3A3A3A", stroke_width=1.5).move_to(DC),
                          Circle(radius=r, stroke_color=WHITE, stroke_width=3).move_to(DC),
                          Line(DC, DC + RIGHT * r, color=WHITE, stroke_width=2),
                          tx(f"frequencies up to {nn // 2}", 26).next_to(DC + DOWN * SMAX / 2, DOWN, buff=0.25))
        gm, dm = always_redraw(grid), always_redraw(disc)
        h1 = tx("resolution", 30, AMB, bold=True).move_to([GC[0], 3.35, 0])
        h2 = tx("its spectrum", 30, WHITE, bold=True).move_to([DC[0], 3.35, 0])
        link = tx("⟷", 44, WHITE).move_to([(GC[0] + DC[0]) / 2, 0.35, 0])
        self.add(spec_im, gm, dm, h1, h2, link)
        self.wait(0.6)
        self.play(n.animate.set_value(256), run_time=3.2, rate_func=smooth)
        ny = tx("side n holds frequencies up to n/2", 30, WHITE, bold=True).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(ny), run_time=0.4)
        self.wait(1.2)
        gm.clear_updaters()
        dm.clear_updaters()
        spec_im.clear_updaters()
        self.play(*[FadeOut(m) for m in (spec_im, gm, dm, h1, h2, link, ny)], run_time=0.5)

        # ------------------------------------------------ 2. tokens: frequency w -> side 2w -> w² tokens
        o, PW, PH = np.array([-5.6, -2.6, 0]), 5.2, 4.6
        P = lambda f, t: o + np.array([f / FM * PW, t / FM ** 2 * PH, 0])        # noqa: E731
        axes = VGroup(Line(o, o + RIGHT * PW, color=GREY_B, stroke_width=2), Line(o, o + UP * PH, color=GREY_B, stroke_width=2),
                      tx("frequency →", 22, GREY_B).next_to(o + RIGHT * PW / 2, DOWN, buff=0.15),
                      tx("tokens →", 22, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.15))
        w = ValueTracker(8)
        par = always_redraw(lambda: VMobject(stroke_color=OURS, stroke_width=4).set_points_smoothly(
            [P(f, f * f) for f in np.linspace(0, max(1.0, w.get_value()), 40)]))
        dot = always_redraw(lambda: Dot(P(w.get_value(), w.get_value() ** 2), radius=0.08, color=OURS))

        def chain():
            f = int(round(w.get_value()))
            return VGroup(tx(f"frequency {f}", 30, WHITE),
                          tx("↓", 30, GREY_B), tx(f"resolution: side {2 * f}", 30, AMB),
                          tx("↓  squared", 30, GREY_B), tx(f"{f * f:,} tokens", 30, AMB, bold=True)) \
                .arrange(DOWN, buff=0.16).move_to([3.4, 0.4, 0])
        ch = always_redraw(chain)
        self.play(FadeIn(axes), run_time=0.4)
        self.add(par, dot, ch)
        self.play(w.animate.set_value(FM), run_time=3.0, rate_func=smooth)
        par.clear_updaters()
        dot.clear_updaters()
        ch.clear_updaters()
        key = tx("height = resolution² = tokens", 32, WHITE, bold=True).to_edge(UP, buff=0.35)
        self.play(FadeIn(key), run_time=0.4)
        self.wait(1.4)
        self.play(*[FadeOut(m) for m in (axes, par, dot, ch)], run_time=0.5)

        # ------------------------------------------------ 3. re-space the spectrogram: rows by tokens
        C, SW, SH = np.array([-0.35, -0.15, 0]), 7.6, 5.0
        L, B_ = C[0] - SW / 2, C[1] - SH / 2
        a = ValueTracker(0.0)
        H, colw = 360, 8

        def px():
            rows = f_of_yy(np.linspace(1, 0, H), a.get_value())
            f = np.clip(np.round(rows), 1, FM).astype(int)
            return rgba(np.repeat(snr_rgb(ls[:, f].T), colw, axis=1))
        im = ImageMobject(px())
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        im.stretch_to_fit_width(SW)
        im.stretch_to_fit_height(SH)
        im.move_to(C)
        frame = Rectangle(width=SW, height=SH, stroke_color="#3A3A3A", stroke_width=1.5).move_to(C)
        Y = lambda f: B_ + float(y_of_f(f, a.get_value())) * SH      # noqa: E731
        X = lambda k: L + k / N * SW                                  # noqa: E731

        def ticks():
            g = VGroup()
            for f in (32, 64, 96, 128):
                y = Y(f)
                g.add(Line([L, y, 0], [L - 0.1, y, 0], color=GREY_B, stroke_width=1.5),
                      tx(str(f), 18, GREY_B).next_to([L - 0.1, y, 0], LEFT, buff=0.06),
                      Line([L + SW, y, 0], [L + SW + 0.1, y, 0], color=AMB, stroke_width=1.5),
                      tx(f"{f * f:,}", 18, AMB).next_to([L + SW + 0.1, y, 0], RIGHT, buff=0.06))
            return g
        tk = always_redraw(ticks)
        lab = VGroup(tx("frequency", 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.55),
                     tx("tokens", 22, AMB).rotate(PI / 2).next_to(frame, RIGHT, buff=0.95),
                     tx("step →", 22, GREY_B).next_to(frame, DOWN, buff=0.12))

        def stairs(ceil, col, sw, fill=None):
            pts = []
            for k in range(N):
                p0, p1 = [X(k), Y(ceil[k]), 0], [X(k + 1), Y(ceil[k]), 0]
                if pts:
                    pts.append(p0)
                pts += [p0, p1]
            line = VMobject(stroke_color=col, stroke_width=sw).set_points_as_corners(pts)
            if fill is None:
                return line
            area = Polygon(*([[X(0), B_, 0]] + pts + [[X(N), B_, 0]]), stroke_width=0, fill_color=fill, fill_opacity=0.28)
            return VGroup(area, line)
        fr = always_redraw(lambda: stairs(FRONT[RUN], BLACK, 3))
        im.add_updater(lambda m, dt: setattr(m, "pixel_array", px()))
        self.play(FadeIn(im), FadeIn(frame), FadeIn(tk), FadeIn(lab), FadeIn(fr), run_time=0.7)
        self.wait(0.6)
        self.play(a.animate.set_value(1.0), run_time=2.4, rate_func=smooth)
        why = VGroup(tx("each extra ring at a high frequency", 22, WHITE), tx("costs many more tokens", 22, WHITE)) \
            .arrange(DOWN, buff=0.08).next_to(key, DOWN, buff=0.18)
        self.play(FadeIn(why), run_time=0.4)
        self.wait(1.4)

        # ------------------------------------------------ 4. payoff: area = compute
        sides = np.asarray(Z["ours_14"], float)
        tok_ratio = N * FM ** 2 / ((sides / 2) ** 2).sum()
        meas = TIME["fullres"]["total_s"] / TIME["cont_mode"]["total_s"]
        full_a = always_redraw(lambda: stairs(FULL_CEIL, WHITE, 4, fill=GREY_B))
        ours_a = always_redraw(lambda: stairs(ours_ceil(RUN), OURS, 4, fill=OURS))
        self.play(FadeOut(why), FadeIn(full_a), run_time=0.6)
        self.play(FadeIn(ours_a), run_time=0.6)
        self.add(fr)
        res = VGroup(tx("area = compute", 30, WHITE, bold=True),
                     tx(f"full res area ÷ ours = {tok_ratio:.1f}×", 26, AMB),
                     tx(f"measured: {meas:.1f}× faster", 26, SPD_C, bold=True)).arrange(DOWN, buff=0.14)
        res.add_background_rectangle(color=BLACK, opacity=0.75, buff=0.15)
        res.move_to([L + SW * 0.36, B_ + SH * 0.62, 0])
        self.play(FadeIn(res), run_time=0.5)
        self.wait(2.2)

        # ------------------------------------------------ 5. footnote: attention adds a little
        flop_ratio = N / sum(cost(s) for s in sides)
        foot = tx("attention adds a little more cost at high resolution (the paper's compute axis)", 20, GREY_B).to_edge(DOWN, buff=0.12)
        self.play(FadeOut(res), FadeIn(foot), run_time=0.4)
        self.play(a.animate.set_value(2.0), run_time=1.6, rate_func=smooth)
        res2 = VGroup(tx(f"compute: {flop_ratio:.1f}× less", 24, AMB)).add_background_rectangle(color=BLACK, opacity=0.75, buff=0.12)
        res2.move_to([L + SW * 0.36, B_ + SH * 0.62, 0])
        self.play(FadeIn(res2), run_time=0.4)
        self.wait(1.2)
        for m in (im, tk, fr, full_a, ours_a):
            m.clear_updaters()
        end = VGroup(tx("height = resolution² = tokens", 36, WHITE, bold=True), tx("so area = compute", 36, AMB, bold=True)) \
            .arrange(DOWN, buff=0.2)
        end.add_background_rectangle(color=BLACK, opacity=0.85, buff=0.3)
        self.play(FadeOut(key), FadeOut(res2), FadeOut(foot), FadeIn(end.move_to(ORIGIN)), run_time=0.6)
        self.wait(2.0)
