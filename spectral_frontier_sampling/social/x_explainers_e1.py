"""Spectral Tracing explainer E1_Views (2026-11-20). Brian's idea for E1: build the 3D log-SNR surface (step x frequency
x SNR) of one image, then look at that one object along each axis, so each view is one kind of 2D plot:

    built:   the spectrogram (top-down) rises into the surface; the camera turns to an oblique view.
    xz view: looking along the frequency axis, the surface becomes a family of curves, one per frequency:
             how one frequency's SNR grows over the steps. One frequency is picked out with its delta crossing.
    yz view: looking along the step axis, a family of curves, one per step: the SNR spectrum of each x_t. One step is
             picked out next to the real x_t and its 2D spectrum, and swept, with its delta crossing (the frontier).
    xy view: top-down again: the spectrogram, with the spectral frontier and our latent's staircase.

Frequency axis: linear (as M2 and E2), so the yz view's frequency matches the radius of the 2D spectrum image and the
xz curves of the high frequencies stay apart; the compute axis squeezes the low rings that carry the early steps.
Supersedes E1_Surface (x_explainers_v1) and E1_Slices (x_explainers_v5). Climber (cinematic 14), data/sfs_v3.npz.

    ./render_clips.sh l x_explainers_e1.py E1_Views    (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, Spec, data, ...)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)


class E1_Views(ThreeDScene):
    def construct(self):
        ls = np.clip(LS[RUN], -4, 2)
        fr_ = FRONT[RUN]
        XW, YW, ZS = 8.4, 5.6, 0.75
        X = lambda k: -XW / 2 + XW * k / N                   # noqa: E731  step (0..50)
        Y = lambda f: -YW / 2 + YW * f / (NF // 2)          # noqa: E731  frequency, linear
        Zs = lambda v: (np.clip(v, -4, 2) - LD) * ZS        # noqa: E731  delta at z = 0
        ZLO, ZHI = Zs(-4), Zs(2)
        ZC = (ZLO + ZHI) / 2

        def h(k, f):
            """log SNR, bilinear between step centres and rings."""
            kk = float(np.clip(k - 0.5, 0, N - 1))
            k0 = int(np.floor(kk))
            k1 = min(k0 + 1, N - 1)
            b = kk - k0
            fi = float(np.clip(f, 1, NF // 2))
            f0 = int(np.floor(fi))
            f1 = min(f0 + 1, NF // 2)
            a = fi - f0
            row = lambda kx: (1 - a) * ls[kx, f0] + a * ls[kx, f1]  # noqa: E731
            return (1 - b) * row(k0) + b * row(k1)

        surf = Surface(lambda u, v: np.array([X(u), Y(v), Zs(h(u, v))]), u_range=[0, N], v_range=[1, NF // 2],
                       resolution=(N, 64), stroke_width=0, fill_opacity=1, checkerboard_colors=False)
        for face in surf:
            c = face.get_center()
            col_ = hexof(h((c[0] + XW / 2) / XW * N, (c[1] + YW / 2) / YW * (NF // 2)))
            face.set_fill(col_, opacity=1).set_stroke(col_, width=0.8, opacity=1)      # stroke hides the seams
        self.camera.should_apply_shading = False      # keep the paper colours
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES, zoom=0.95, focal_distance=80)

        def fixed(*ms):
            self.add_fixed_in_frame_mobjects(*ms)
            return ms[0] if len(ms) == 1 else Group(*ms)

        def title(s):
            return tx(s, 32, WHITE, bold=True).to_edge(UP, buff=0.3)

        def axlabels(xs, ys):
            """fixed-in-frame axis words under / left of the plot box of the current view (screen units)."""
            (x0, x1, yb, _), (y0, y1, xl, _) = xs, ys
            a = tx(xs[3] + " →", 24, GREY_B).move_to([(x0 + x1) / 2, yb - 0.35, 0])
            b = tx(ys[3] + " →", 24, GREY_B).rotate(PI / 2).move_to([xl - 0.35, (y0 + y1) / 2, 0])
            return a, b

        z0 = 0.95
        # ---- 1. built: the spectrogram rises into the surface
        flat = surf.copy().stretch(1e-3, 2, about_point=ORIGIN)
        t1 = fixed(title("the spectrogram"))
        a1, b1 = axlabels((X(0) * z0, X(N) * z0, Y(0) * z0, "step"), (Y(0) * z0, Y(NF // 2) * z0, X(0) * z0, "frequency"))
        fixed(a1, b1)
        k1 = VGroup(VGroup(Square(0.24, fill_color=hexof(1.0), fill_opacity=1, stroke_width=0), tx("signal", 22)).arrange(RIGHT, buff=0.12),
                    VGroup(Square(0.24, fill_color=hexof(-3.6), fill_opacity=1, stroke_width=0), tx("noise", 22)).arrange(RIGHT, buff=0.12)) \
            .arrange(DOWN, buff=0.14, aligned_edge=LEFT).to_corner(UL, buff=0.4)
        fixed(k1)
        self.add(flat)
        self.wait(1.2)
        t1b = tx("now lift each pixel by its SNR", 32, WHITE, bold=True).to_edge(UP, buff=0.3)
        fixed(t1b)
        self.remove(t1b)
        self.play(FadeOut(a1), FadeOut(b1), FadeOut(t1), run_time=0.4)
        self.add(t1b)
        # seen from the high-frequency side: the noise valley in front, the signal ridge behind (from the low side the
        # ridge hides the valley)
        self.move_camera(phi=62 * DEGREES, theta=62 * DEGREES, zoom=0.8, frame_center=[0, 0, ZC * 0.5],
                         added_anims=[Transform(flat, surf)], run_time=2.8)
        self.remove(flat)
        self.add(surf)
        self.begin_ambient_camera_rotation(rate=0.07)
        self.wait(1.6)
        self.stop_ambient_camera_rotation()

        # δ plane (edge-on in the side views it is the δ line)
        plane = Polygon([X(0), Y(0), 0], [X(N), Y(0), 0], [X(N), Y(NF // 2), 0], [X(0), Y(NF // 2), 0],
                        stroke_color=WHITE, stroke_width=2.5, fill_color=WHITE, fill_opacity=0.12)

        # ---- 2. xz view: one curve per frequency
        RINGS_ = list(range(2, NF // 2 + 1, 4))
        fcurves = VGroup(*[VMobject(stroke_color=WHITE, stroke_width=1.6, stroke_opacity=0.35).set_points_smoothly(
            [[X(k + 0.5), Y(f), Zs(ls[k, f])] for k in range(N)]) for f in RINGS_])
        t2 = tx("one frequency over time", 32, WHITE, bold=True).to_edge(UP, buff=0.3)
        fixed(t2)
        self.remove(t2)
        self.play(FadeOut(t1b), run_time=0.3)
        self.move_camera(phi=90 * DEGREES, theta=-90 * DEGREES, zoom=z0, frame_center=[0, 0, ZC],
                         added_anims=[FadeOut(surf), FadeIn(fcurves), FadeIn(plane)], run_time=2.2)
        self.add(t2)
        sy = lambda z: (z - ZC) * z0                         # noqa: E731  screen y of a world z in the side views
        a2, b2 = axlabels((X(0) * z0, X(N) * z0, sy(ZLO), "step"), (sy(ZLO), sy(ZHI), X(0) * z0, "SNR"))
        d2 = tx("δ", 26, WHITE).move_to([X(N) * z0 + 0.3, sy(0), 0])
        fixed(a2, b2, d2)
        self.remove(a2, b2, d2)
        self.play(FadeIn(a2), FadeIn(b2), FadeIn(d2), run_time=0.4)
        F0 = 40
        hk = next(k for k in range(N) if ls[k, F0] >= LD)
        hi = VMobject(stroke_color=OURS, stroke_width=6).set_points_smoothly([[X(k + 0.5), Y(F0) - 0.02, Zs(ls[k, F0])] for k in range(N)])
        dot = Dot3D([X(hk + 0.5), Y(F0) - 0.04, 0], radius=0.09, color=WHITE, resolution=(8, 8))
        n2 = tx("one frequency: noise until it crosses δ, then signal", 24, OURS).move_to([0, sy(ZLO) - 0.85, 0])
        fixed(n2)
        self.remove(n2)
        self.play(Create(hi), run_time=1.0)
        self.play(FadeIn(dot), FadeIn(n2), run_time=0.4)
        self.wait(1.8)

        # ---- 3. yz view: one curve per step = the spectrum of each x_t
        steps_ = list(range(0, N, 2))
        scurves = VGroup(*[VMobject(stroke_color=interpolate_color(ManimColor(hexof(-3.2)), ManimColor(hexof(1.4)), k / (N - 1)),
                                    stroke_width=1.6, stroke_opacity=0.55).set_points_smoothly(
            [[X(k + 0.5), Y(f), Zs(ls[k, f])] for f in range(1, NF // 2 + 1)]) for k in steps_])
        t3 = tx("the spectrum of each x" + "<sub>t</sub>", 32, WHITE, bold=True).to_edge(UP, buff=0.3)
        fixed(t3)
        self.remove(t3)
        self.play(FadeOut(t2), FadeOut(a2), FadeOut(b2), FadeOut(d2), FadeOut(n2), FadeOut(dot), run_time=0.3)
        FC = np.array([0, 0, ZC])     # fixed-in-frame mobjects are drawn at (point - frame_center), so keep x, y at 0
        self.move_camera(phi=90 * DEGREES, theta=0, zoom=z0, frame_center=FC,
                         added_anims=[FadeOut(fcurves), FadeOut(hi), FadeIn(scurves)], run_time=2.2)
        self.add(t3)
        sx = lambda y: (y - FC[1]) * z0                      # noqa: E731  screen x of a world y in the yz view
        a3, b3 = axlabels((sx(Y(0)), sx(Y(NF // 2)), sy(ZLO), "frequency"), (sy(ZLO), sy(ZHI), sx(Y(0)), "SNR"))
        d3 = tx("δ", 26, WHITE).move_to([sx(Y(NF // 2)) + 0.3, sy(0), 0])
        fixed(a3, b3, d3)
        self.remove(a3, b3, d3)
        grad = VGroup(*[Rectangle(width=0.09, height=0.14, stroke_width=0, fill_opacity=1,
                                  fill_color=interpolate_color(ManimColor(hexof(-3.2)), ManimColor(hexof(1.4)), q)) for q in np.linspace(0, 1, 16)]).arrange(RIGHT, buff=0)
        leg = VGroup(tx("early step", 20, GREY_B), grad, tx("late step", 20, GREY_B)).arrange(RIGHT, buff=0.12) \
            .move_to([(sx(Y(0)) + sx(Y(NF // 2))) / 2, sy(ZLO) - 0.85, 0])
        fixed(leg)
        self.remove(leg)
        self.play(FadeIn(a3), FadeIn(b3), FadeIn(d3), FadeIn(leg), run_time=0.4)

        # one step picked out, next to its x_t and its 2D spectrum
        k_ = ValueTracker(37)
        K = lambda: int(round(k_.get_value()))                # noqa: E731
        xc, sc = {}, {}

        def xt_px(i):
            if i not in xc:
                xc[i] = to_rgba(load_px(xt_path(i), 400))
            return xc[i]

        def s2(i):
            if i not in sc:
                sc[i] = map2d_pixels(i)
            return sc[i]
        S = 2.3
        img = ImageMobject(xt_px(37))
        img.height = S
        img.move_to([-5.15, 1.25, 0])
        spec = ImageMobject(s2(37))
        spec.height = S
        spec.move_to([-5.15, -1.55, 0])
        lab_i = tx("x" + "<sub>t</sub>", 24, AMB).next_to(img, UP, buff=0.12)
        lab_s = tx("its 2D spectrum", 20, GREY_B).next_to(spec, DOWN, buff=0.12)
        fixed(img, spec, lab_i, lab_s)
        self.remove(img, spec, lab_i, lab_s)
        img.add_updater(lambda m, dt: setattr(m, "pixel_array", xt_px(K())))
        spec.add_updater(lambda m, dt: setattr(m, "pixel_array", s2(K())))
        stp = always_redraw(lambda: tx(f"step {K() + 1}", 22, AMB).next_to(lab_s, DOWN, buff=0.12))
        fixed(stp)
        self.remove(stp)

        def hcurve():
            k = K()
            return VMobject(stroke_color=OURS, stroke_width=6).set_points_smoothly(
                [[X(k + 0.5) + 0.05, Y(f), Zs(ls[k, f])] for f in range(1, NF // 2 + 1)])

        def hdot():
            f0 = fr_[K()]
            return Dot3D([X(K() + 0.5) + 0.08, Y(max(f0, 1)), 0], radius=0.09, color=WHITE, resolution=(8, 8)) if f0 >= 1 else VGroup()
        hc, hd = always_redraw(hcurve), always_redraw(hdot)
        n3 = tx("crosses δ at the spectral frontier", 24, OURS).move_to([sx(Y(NF // 2 * 0.62)), sy(ZHI) - 0.15, 0])
        fixed(n3)
        self.remove(n3)
        self.play(FadeIn(img), FadeIn(spec), FadeIn(lab_i), FadeIn(lab_s), FadeIn(stp), Create(hc), run_time=0.9)
        self.add(hd)
        self.play(FadeIn(n3), run_time=0.3)
        self.wait(0.8)
        self.play(k_.animate.set_value(8), run_time=1.6, rate_func=smooth)
        self.play(k_.animate.set_value(47), run_time=2.8, rate_func=smooth)
        self.play(k_.animate.set_value(37), run_time=0.8, rate_func=smooth)
        self.wait(0.6)
        for m in (img, spec):
            m.clear_updaters()
        hc.clear_updaters()
        hd.clear_updaters()

        # ---- 4. xy view: top-down = the spectrogram, with the frontier and our staircase
        t4 = tx("the spectrogram", 32, WHITE, bold=True).to_edge(UP, buff=0.3)
        fixed(t4)
        self.remove(t4)
        self.play(*[FadeOut(m) for m in (t3, a3, b3, d3, leg, n3, img, spec, lab_i, lab_s, stp, hc, hd)], run_time=0.4)
        flat2 = surf.copy().stretch(1e-3, 2, about_point=ORIGIN).set_opacity(0)
        self.add(flat2)
        self.move_camera(phi=0, theta=-90 * DEGREES, zoom=z0, frame_center=ORIGIN,
                         added_anims=[FadeOut(scurves), FadeOut(plane), flat2.animate.set_opacity(1)], run_time=2.2)
        self.add(t4)
        a4, b4 = axlabels((X(0) * z0, X(N) * z0, Y(0) * z0, "step"), (Y(0) * z0, Y(NF // 2) * z0, X(0) * z0, "frequency"))
        fixed(a4, b4)
        self.remove(a4, b4)
        pts = []
        for k in range(N):
            pts += [[X(k), Y(fr_[k]), 0.05], [X(k + 1), Y(fr_[k]), 0.05]]
        cut_h = VMobject(stroke_color=WHITE, stroke_width=9).set_points_as_corners(pts)
        cut = VMobject(stroke_color=BLACK, stroke_width=4).set_points_as_corners(pts)
        oc = ours_ceil(RUN)
        po = []
        for k in range(N):
            po += [[X(k), Y(oc[k]), 0.08], [X(k + 1), Y(oc[k]), 0.08]]
        ours = VMobject(stroke_color=OURS, stroke_width=5).set_points_as_corners(po)
        k4 = VGroup(VGroup(VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=WHITE, stroke_width=8), Line(LEFT * 0.2, RIGHT * 0.2, color=BLACK, stroke_width=3)),
                           tx("spectral frontier", 21)).arrange(RIGHT, buff=0.12),
                    VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=OURS, stroke_width=5), tx("our latent size", 21, OURS)).arrange(RIGHT, buff=0.12)) \
            .arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(k1, DOWN, buff=0.3, aligned_edge=LEFT)
        fixed(k4)
        self.remove(k4)
        self.play(FadeIn(a4), FadeIn(b4), Create(cut_h), Create(cut), FadeIn(k4[0]), run_time=1.2)
        self.play(Create(ours), FadeIn(k4[1]), run_time=1.4)
        self.wait(2.4)
