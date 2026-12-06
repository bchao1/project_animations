"""Spectral Tracing explainer E13_ComputeAxis, v2 (2026-12-06): why the spectrogram's y axis can be re-spaced so that
area = compute, and why more tokens give more gain.

v2 change (Brian, 2026-12-06): the post now sits in the 4K follow-up thread. "We should talk about compute here, but
focus on why more tokens gives more gain (connect to the next post, which shows 1K -> 2K -> 4K speedups 1.4x, 4.7x,
6.5x on one prompt)." New closing beat 5. The climber has no 4K run, so beat 5 hands off to the prompt of E11 and of
the next post (cinematic_v2 #8, the tomato bassist), which has schedules, times and full-res x0 ring spectra at 2K and
4K. Holds in beats 1 to 4 are 0.2 to 0.3 s shorter. v1 (x_explainers_e13.py) is kept.

Main idea (Brian): by Nyquist, frequency and resolution are tied (a latent of side n holds frequencies up to n/2), so the
height of a column is really a resolution, and resolution squared is the number of tokens. Height = resolution² =
tokens, so area = compute.

1. Nyquist: a latent of side n and its spectrum disc of radius n/2 grow together.
2. Tokens: the smallest latent that holds frequency w has side 2w and w² tokens (2x2 patches); a small plot of tokens vs
   frequency (a parabola).
3. Re-space: the climber's spectrogram rows move from linear frequency to y = (w / 128)², token ticks on the right.
4. Payoff: the area under full res and under ours; the token ratio 5.4x, next to the measured 5.3x (M1, total_s).
5. More tokens, more gain: the spectrogram cross-fades to the tomato bassist at 2K (its image at the right), with its
   full-res and ours areas and a table "full res ÷ ours: area, measured" (2K row). Then the ceiling rises from 2K to 4K:
   the token axis is re-scaled so the top is 256² tokens, the 2K part sinks to the bottom quarter (dashed "2K" line),
   the added band (4K spectrogram rows 129..256) fills the top three quarters, and ours changes to its 4K schedule.
   Labels "added at 4K / noise for 42 of 50 steps" and the 4K row of the table.

Numbers (all from data, the same image-token area model as beat 4):
- beat 4: token ratio = 50 * 128² / sum (side/2)² over ours_14 = 5.36; measured 70.5 / 13.2 s = 5.33.
- beat 5: social/data/res/meta.json, walk prompt 8 (sides = the timed run's schedule; full_s / total_s measured).
  area ratio = 50 * (full/2)² / sum (side/2)²: 2K 4.30, 4K 5.21. Measured: 2K 70.42 / 15.10 s = 4.66, 4K 702.3 / 107.8 s
  = 6.51 (the next post's 4.7x and 6.5x). The measured gain at 4K is larger than the token area: attention cost grows
  with tokens², which the token axis leaves out (paper FLOP model F = aT + bT²: 4.64 at 2K, 6.43 at 4K).
- spectrogram of prompt 8: paper logic, log10 SNR = log10((1 - sigma)² P / sigma²), P = the full-res run's x0 ring
  power at the last step (x0_spectra.npz, P_49_n256 at 2K, P_49_n512 at 4K; Nyquist ring replaced by its neighbour),
  sigma = the shared schedule (the same at 2K and 4K). "noise for 42 of 50 steps" = steps where every ring above 128 is
  below delta.

    ./render_clips.sh l x_explainers_e13_v2.py E13_ComputeAxis   (480p15)   or h (1080p60, copied to clips/)
"""
import json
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


# ------------------------------------------------ beat 5 data: the tomato bassist (cinematic_v2 #8) at 2K and 4K
RESD = os.path.join(SOC, "data", "res")
P8 = 8
RESM = json.load(open(os.path.join(RESD, "meta.json")))["res"]
P8_SPEC = {"2k": f"{WD}/supp_website_src/s6_cinev2/4klsdb/2k/previews/fullres/{P8}/x0_spectra.npz",
           "4k": f"{WD}/supp_website_src/s7_cinev2/aesthetic_train_v2/4k/previews/fullres/{P8}/x0_spectra.npz"}


def ls_p8(r):
    """log10 SNR [step, ring] of prompt 8 at res r (paper logic, as lsnr_of)."""
    z = np.load(P8_SPEC[r])
    F = RESM[r]["full"] // 2
    P = z[f"P_{N - 1}_n{2 * F}"].astype(float).copy()
    P[F] = P[F - 1]
    sig = z["sigmas"][:N].astype(float)
    assert np.allclose(sig, SIGMA, atol=1e-6)
    with np.errstate(divide="ignore"):
        return np.log10(np.maximum((1 - sig[:, None]) ** 2 * P[None] / sig[:, None] ** 2, 1e-12))


def p8(r):
    w = RESM[r]["walk"][str(P8)]
    sides = np.asarray(w["sides"], float)
    F = RESM[r]["full"] / 2
    return sides / 2, N * F ** 2 / ((sides / 2) ** 2).sum(), w["full_s"] / w["total_s"]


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
        self.wait(0.9)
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
        self.wait(1.1)
        self.play(*[FadeOut(m) for m in (axes, par, dot, ch)], run_time=0.5)

        # ------------------------------------------------ 3. re-space the spectrogram: rows by tokens
        C, SW, SH = np.array([-0.35, -0.15, 0]), 7.6, 5.0
        L, B_ = C[0] - SW / 2, C[1] - SH / 2
        a = ValueTracker(0.0)
        s = ValueTracker(0.0)                         # 0: climber at 2K, 1: tomato bassist at 2K, 2: tomato bassist at 4K
        H, colw = 360, 8
        ls2, ls4 = ls_p8("2k"), ls_p8("4k")
        F4 = RESM["4k"]["full"] // 2                  # 256
        c2, r2, m2 = p8("2k")
        c4, r4, m4 = p8("4k")
        quiet = int(sum(ls4[k, FM + 1:F4 + 1].max() < LD for k in range(N)))     # steps with all rings above 128 below delta
        FT = lambda: FM * float(np.clip(s.get_value(), 1, 2))                    # noqa: E731  the frame's top frequency

        def px():
            sv = s.get_value()
            ft = FT()
            rows = f_of_yy(np.linspace(1, 0, H), a.get_value()) * ft / FM
            f = np.clip(np.round(rows), 1, F4).astype(int)
            lo = np.minimum(f, FM)
            c_2k = snr_rgb(ls2[:, lo].T)
            if sv < 1:
                col = (1 - sv) * snr_rgb(ls[:, lo].T) + sv * c_2k
            else:
                c_4k = snr_rgb(ls4[:, f].T)
                c_2k[f > FM] = c_4k[f > FM]
                col = (2 - sv) * c_2k + (sv - 1) * c_4k
            return rgba(np.repeat(col, colw, axis=1))
        im = ImageMobject(px())
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        im.stretch_to_fit_width(SW)
        im.stretch_to_fit_height(SH)
        im.move_to(C)
        frame = Rectangle(width=SW, height=SH, stroke_color="#3A3A3A", stroke_width=1.5).move_to(C)
        Y = lambda f: B_ + float(y_of_f(f * FM / FT(), a.get_value())) * SH     # noqa: E731
        X = lambda k: L + k / N * SW                                              # noqa: E731

        def ticks():
            g = VGroup()
            ft = FT()
            fs = [f for f in (256, 192, 128, 96, 64, 32) if f <= ft + 1e-6]
            prev = None
            for f in fs:
                y = Y(f)
                op = 1.0 if prev is None else float(np.clip((prev - y - 0.25) / 0.1, 0, 1))
                op *= float(np.clip((ft - f) / 10 + 1, 0, 1)) if f > FM else 1.0
                if op > 0.02:
                    g.add(Line([L, y, 0], [L - 0.1, y, 0], color=GREY_B, stroke_width=1.5, stroke_opacity=op),
                          tx(str(f), 18, GREY_B).set_opacity(op).next_to([L - 0.1, y, 0], LEFT, buff=0.06),
                          Line([L + SW, y, 0], [L + SW + 0.1, y, 0], color=AMB, stroke_width=1.5, stroke_opacity=op),
                          tx(f"{f * f:,}", 18, AMB).set_opacity(op).next_to([L + SW + 0.1, y, 0], RIGHT, buff=0.06))
                    prev = y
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
        im.add_updater(lambda m, dt: setattr(m, "pixel_array", px()))
        self.play(FadeIn(im), FadeIn(frame), FadeIn(tk), FadeIn(lab), run_time=0.7)
        self.wait(0.4)
        self.play(a.animate.set_value(1.0), run_time=2.4, rate_func=smooth)
        why = VGroup(tx("each extra ring at a high frequency", 22, WHITE), tx("costs many more tokens", 22, WHITE)) \
            .arrange(DOWN, buff=0.08).next_to(key, DOWN, buff=0.18)
        self.play(FadeIn(why), run_time=0.4)
        self.wait(1.1)

        # ------------------------------------------------ 4. payoff: area = compute
        sides = np.asarray(Z["ours_14"], float)
        tok_ratio = N * FM ** 2 / ((sides / 2) ** 2).sum()
        meas = TIME["fullres"]["total_s"] / TIME["cont_mode"]["total_s"]
        full_a = always_redraw(lambda: stairs(np.full(N, FT()), WHITE, 4, fill=GREY_B))
        ours_a = always_redraw(lambda: stairs(ours_ceil(RUN), OURS, 4, fill=OURS))
        self.play(FadeOut(why), FadeIn(full_a), run_time=0.6)
        self.play(FadeIn(ours_a), run_time=0.6)
        res = VGroup(tx("area = compute", 30, WHITE, bold=True),
                     tx(f"full res area ÷ ours = {tok_ratio:.1f}×", 26, AMB),
                     tx(f"measured: {meas:.1f}× faster", 26, SPD_C, bold=True)).arrange(DOWN, buff=0.14)
        res.add_background_rectangle(color=BLACK, opacity=0.75, buff=0.15)
        res.move_to([L + SW * 0.36, B_ + SH * 0.62, 0])
        self.play(FadeIn(res), run_time=0.5)
        ours_a.clear_updaters()
        self.wait(1.2)

        # ------------------------------------------------ 5. more tokens, more gain: the tomato bassist, 2K -> 4K
        TH = 1.9
        TC = np.array([5.95, 0.95, 0])
        th2 = ImageMobject(to_rgba(load_px(os.path.join(RESD, f"2k_{P8}", "final.jpg"), 512)))
        th4 = ImageMobject(to_rgba(load_px(os.path.join(RESD, f"4k_{P8}", "final.jpg"), 512)))
        for t_ in (th2, th4):
            t_.height = TH
            t_.move_to(TC)
        tbox = Square(TH, stroke_color="#5A5A5A", stroke_width=1.5).move_to(TC)
        rl2 = tx("2K", 34, WHITE, bold=True).next_to(tbox, DOWN, buff=0.18)
        rl4 = tx("4K", 34, WHITE, bold=True).move_to(rl2)

        def ours8():
            u = float(np.clip(s.get_value() - 1, 0, 1))
            return stairs((1 - u) * c2 + u * c4, OURS, 4, fill=OURS)
        o8 = always_redraw(ours8)

        def ceil2k():
            u = float(np.clip((s.get_value() - 1.1) * 6, 0, 1))      # fades in once the 2K line has left the top
            y = Y(FM)
            return VGroup(DashedLine([L, y, 0], [L + SW, y, 0], color=WHITE, stroke_width=2.5, dash_length=0.12)
                          .set_opacity(u),
                          tx("2K", 22, WHITE, bold=True).set_opacity(u).move_to([L + 0.32, y + 0.2, 0]))
        c2m = always_redraw(ceil2k)

        # the table: full res ÷ ours, area and measured, one row per resolution
        TX = L + SW * 0.37
        TY = B_ + SH * 0.56
        cx = [TX - 1.15, TX + 0.05, TX + 1.3]
        title = tx("full res ÷ ours", 26, WHITE, bold=True).move_to([TX, TY + 0.5, 0])
        head = VGroup(tx("area", 24, AMB).move_to([cx[1], TY, 0]), tx("measured", 24, SPD_C).move_to([cx[2], TY, 0]))

        def row(r_, ar, me, y):
            return VGroup(tx(r_, 26, WHITE, bold=True).move_to([cx[0], y, 0]),
                          tx(f"{ar:.1f}×", 28, AMB, bold=True).move_to([cx[1], y, 0]),
                          tx(f"{me:.1f}×", 28, SPD_C, bold=True).move_to([cx[2], y, 0]))
        row2 = row("2K", r2, m2, TY - 0.45)
        row4 = row("4K", r4, m4, TY - 0.92)
        back = BackgroundRectangle(VGroup(title, head, row2, row4), color=BLACK, fill_opacity=0.75, buff=0.18)
        band = VGroup(tx("added at 4K", 24, WHITE, bold=True), tx(f"noise for {quiet} of {N} steps", 22, WHITE)) \
            .arrange(DOWN, buff=0.08)
        band.add_background_rectangle(color=BLACK, opacity=0.55, buff=0.1)
        band.move_to([L + SW * 0.37, B_ + SH * 0.89, 0])
        top4 = tx("4K", 22, WHITE, bold=True).move_to([L + 0.32, B_ + SH - 0.2, 0])

        self.play(FadeOut(res), FadeOut(ours_a), s.animate.set_value(1.0), FadeIn(th2), FadeIn(tbox), FadeIn(rl2),
                  run_time=0.8)
        self.add(c2m)
        self.play(FadeIn(o8), FadeIn(back), FadeIn(title), FadeIn(head), FadeIn(row2), run_time=0.6)
        self.wait(0.8)
        self.play(s.animate.set_value(2.0), FadeOut(th2), FadeIn(th4), FadeOut(rl2), FadeIn(rl4),
                  run_time=2.4, rate_func=smooth)
        self.play(FadeIn(band), FadeIn(top4), FadeIn(row4), run_time=0.5)
        for m in (im, tk, full_a, o8, c2m):
            m.clear_updaters()
        self.wait(2.2)                                   # read the band and the 4K row, then hold the last frame ~1 s
