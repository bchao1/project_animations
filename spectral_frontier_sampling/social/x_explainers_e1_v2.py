"""Spectral Tracing explainer E1_Views, v2 (2026-11-20).

v2 changes from v1 (Brian's choices, 2026-11-20): the surface is built from x_t slices (each step: x_t, its 2D spectrum,
its ring-mean curve standing up at that step; 50 slices stack into the surface). The 3D axes (step, frequency, SNR) stay
on in every view, with labels that face the camera. Every curve keeps its SNR colours (white where it crosses delta).
"One frequency over time" traces a ring on the real 2D spectrum while a dot moves along that frequency's curve, for a
low, a mid and a high frequency. Ends top-down: the spectrogram.

v1: Brian's idea for E1: build the 3D log-SNR surface (step x frequency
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

    ./render_clips.sh l x_explainers_e1_v2.py E1_Views    (480p15)   or h (1080p60, copied to clips/)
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
        Y = lambda f: -YW / 2 + YW * f / (NF // 2)          # noqa: E731  frequency, linear (= ring radius)
        Zs = lambda v: (np.clip(v, -4, 2) - LD) * ZS        # noqa: E731  delta at z = 0
        ZLO, ZHI = Zs(-4), Zs(2)
        ZC = (ZLO + ZHI) / 2
        FS = list(range(1, NF // 2 + 1, 2)) + [NF // 2]     # rings drawn along each step curve

        def h(k, f):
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

        def ccurve(pts, vals, sw, op=1.0, halo=False):
            """a curve whose colour follows its SNR (the paper's RdBu, white at delta), as short coloured pieces."""
            g = VGroup()
            if halo:
                g.add(VMobject(stroke_color=BLACK, stroke_width=sw + 4, stroke_opacity=op).set_points_as_corners(pts))
            for i in range(len(pts) - 1):
                g.add(Line(pts[i], pts[i + 1], stroke_width=sw, stroke_opacity=op, color=hexof(0.5 * (vals[i] + vals[i + 1]))))
            return g

        def step_curve(k, sw=1.6, op=0.9, upto=NF // 2, dx=0.0, halo=False):
            fs = [f for f in FS if f <= upto]
            if len(fs) < 2:
                return VGroup()
            return ccurve([[X(k + 0.5) + dx, Y(f), Zs(ls[k, f])] for f in fs], [ls[k, f] for f in fs], sw, op, halo)

        def freq_curve(f, sw=1.6, op=0.9, upto=N, dy=0.0, halo=False):
            ks = list(range(min(upto, N)))
            if len(ks) < 2:
                return VGroup()
            return ccurve([[X(k + 0.5), Y(f) + dy, Zs(ls[k, f])] for k in ks], [ls[k, f] for k in ks], sw, op, halo)

        surf = Surface(lambda u, v: np.array([X(u), Y(v), Zs(h(u, v))]), u_range=[0, N], v_range=[1, NF // 2],
                       resolution=(N, 64), stroke_width=0, fill_opacity=1, checkerboard_colors=False)
        for face in surf:
            c = face.get_center()
            col_ = hexof(h((c[0] + XW / 2) / XW * N, (c[1] + YW / 2) / YW * (NF // 2)))
            face.set_fill(col_, opacity=1).set_stroke(col_, width=0.8, opacity=1)
        self.camera.should_apply_shading = False      # keep the paper colours
        # seen from the high-frequency side: the noise valley in front of the signal ridge
        OB = dict(phi=62 * DEGREES, theta=62 * DEGREES, zoom=0.68, focal_distance=80, frame_center=[0, 0, ZC + 0.9])
        self.set_camera_orientation(**OB)

        def fixed(*ms):
            self.add_fixed_in_frame_mobjects(*ms)
            self.remove(*ms)
            return ms

        def title(s_):
            return tx(s_, 32, WHITE, bold=True).to_edge(UP, buff=0.3)

        # ---- the 3D axes, on in every view; labels face the camera
        O3 = np.array([X(0), Y(0), ZLO])
        ax_lines = VGroup(Line(O3, [X(N) + 0.3, Y(0), ZLO], color=GREY_B, stroke_width=2.5),
                          Line(O3, [X(0), Y(NF // 2) + 0.3, ZLO], color=GREY_B, stroke_width=2.5),
                          Line(O3, [X(0), Y(0), ZHI + 0.3], color=GREY_B, stroke_width=2.5))
        # each label sits just outside its axis in every view (below it in the side views, beside it from above)
        lab_k = tx("step →", 26, GREY_B).move_to([X(N) * 0.55, Y(0) - 0.55, ZLO - 0.4])
        lab_f = tx("frequency →", 26, GREY_B).move_to([X(0) - 1.25, Y(NF // 2) * 0.55, ZLO - 0.4])
        lab_z = tx("SNR ↑", 26, GREY_B).move_to([X(0) - 0.55, Y(0) - 0.35, ZHI + 0.3])
        for m in (lab_k, lab_f, lab_z):
            self.add_fixed_orientation_mobjects(m)
        key_ = VGroup(VGroup(Square(0.24, fill_color=hexof(1.0), fill_opacity=1, stroke_width=0), tx("signal", 22)).arrange(RIGHT, buff=0.12),
                      VGroup(Square(0.24, fill_color=hexof(LD), fill_opacity=1, stroke_width=0), tx("SNR = δ", 22)).arrange(RIGHT, buff=0.12),
                      VGroup(Square(0.24, fill_color=hexof(-3.6), fill_opacity=1, stroke_width=0), tx("noise", 22)).arrange(RIGHT, buff=0.12)) \
            .arrange(DOWN, buff=0.12, aligned_edge=LEFT).to_corner(UR, buff=0.4)
        fixed(key_)

        # ---- the real x_t and its 2D spectrum (fixed in frame, left)
        xc, sc = {}, {}

        def xt_px(i):
            if i not in xc:
                xc[i] = to_rgba(load_px(xt_path(i), 400))
            return xc[i]

        def s2(i):
            if i not in sc:
                sc[i] = map2d_pixels(i)
            return sc[i]
        S = 2.0
        PA, PB = np.array([-5.85, 1.35, 0]), np.array([-5.85, -1.45, 0])
        kt = ValueTracker(0)
        KT = lambda: int(np.clip(np.floor(kt.get_value()), 0, N - 1))      # noqa: E731
        img = ImageMobject(xt_px(0))
        img.height = S
        img.move_to(PA)
        spec = ImageMobject(s2(0))
        spec.height = S
        spec.move_to(PB)
        img.add_updater(lambda m, dt: setattr(m, "pixel_array", xt_px(KT())))
        spec.add_updater(lambda m, dt: setattr(m, "pixel_array", s2(KT())))
        lab_i = tx("x<sub>t</sub>", 24, AMB).next_to(img, UP, buff=0.1)
        lab_s = tx("its 2D spectrum", 20, GREY_B).next_to(spec, DOWN, buff=0.1)
        fixed(img, spec, lab_i, lab_s)
        # the step label rebuilds its text in place each frame and re-registers its whole family as fixed-in-frame: when
        # the number grew a digit, the new glyph mobjects were not in the fixed-in-frame set and one glyph was drawn
        # in 3D space ("s ep 15"); swapping 50 pre-made labels left old ones on screen during a play()
        stp = tx("step 1", 22, AMB).next_to(lab_s, DOWN, buff=0.1)
        cam = self.renderer.camera

        def upd_stp(m, dt):
            m.become(tx(f"step {KT() + 1}", 22, AMB).next_to(lab_s, DOWN, buff=0.1))
            cam.add_fixed_in_frame_mobjects(m)
        stp.add_updater(upd_stp)
        fixed(stp)
        R = S / 2                                          # the disc's edge = ring 128

        # ---- 1. build the surface one step at a time
        t1 = title("each step adds one slice")
        fixed(t1)
        self.play(FadeIn(ax_lines), FadeIn(lab_k), FadeIn(lab_f), FadeIn(lab_z), FadeIn(img), FadeIn(spec),
                  FadeIn(lab_i), FadeIn(lab_s), FadeIn(stp), FadeIn(t1), FadeIn(key_), run_time=0.8)
        built = VGroup()
        self.add(built)
        rr = ValueTracker(1)
        ring = always_redraw(lambda: Circle(radius=max(0.01, rr.get_value() / (NF // 2) * R), stroke_width=3,
                                            color=hexof(ls[KT(), int(np.clip(round(rr.get_value()), 1, NF // 2))]))
                             .move_to(PB))
        part = always_redraw(lambda: step_curve(KT(), 4, 1.0, upto=int(rr.get_value()), halo=True))
        n1 = tx("each ring's mean power → one point of this step's curve", 22, AMB).to_edge(DOWN, buff=0.35)
        fixed(ring, n1)
        self.add(ring, part)
        self.play(FadeIn(n1), run_time=0.3)
        for k in (0, 1, 2):                                # slow: the ring sweeps out, the curve draws along
            kt.set_value(k)
            rr.set_value(1)
            self.play(rr.animate.set_value(NF // 2), run_time=1.0, rate_func=linear)
            built.add(step_curve(k, 1.6, 0.9))
            self.wait(0.15)
        self.remove(ring, part)
        self.play(FadeOut(n1), run_time=0.2)
        ks_left = list(range(3, N))
        dur = np.geomspace(0.25, 0.034, len(ks_left))      # then faster and faster
        for k, d in zip(ks_left, dur):
            kt.set_value(k)
            built.add(step_curve(k, 1.6, 0.9))
            self.wait(float(d))
        self.wait(0.4)
        # all slices in: the faces fill in under them (opaque from the first frame on), then the slices go
        self.add(surf)
        self.bring_to_front(built)
        self.play(FadeOut(built), run_time=0.8)
        t1b = title("the slices make one surface")
        fixed(t1b)
        self.play(FadeOut(t1), FadeIn(t1b), run_time=0.3)
        self.begin_ambient_camera_rotation(rate=0.06)
        self.wait(0.9)
        self.stop_ambient_camera_rotation()

        # ---- 2. look along the frequency axis: one curve per frequency
        z0 = 0.85
        plane_line = Line([X(0), Y(0), 0], [X(N), Y(0), 0], color=WHITE, stroke_width=2)
        fcurves = VGroup(*[freq_curve(f, 1.3, 0.35) for f in range(2, NF // 2 + 1, 6)])
        t2 = title("one frequency over time")
        fixed(t2)
        self.play(FadeOut(t1b), run_time=0.3)
        self.move_camera(phi=90 * DEGREES, theta=-90 * DEGREES, zoom=z0, frame_center=[0, 0, ZC],
                         added_anims=[FadeOut(surf), FadeIn(fcurves), FadeIn(plane_line), FadeOut(lab_f)], run_time=2.0)
        sy = lambda z: (z - ZC) * z0                         # noqa: E731  screen y of a world z in the side views
        d2 = tx("δ", 26, WHITE).move_to([X(N) * z0 + 0.35, sy(0), 0])
        fixed(d2)
        self.play(FadeIn(t2), FadeIn(d2), run_time=0.3)
        fpick = [(4, "a low frequency"), (24, "a middle frequency"), (100, "a high frequency")]
        ft = ValueTracker(4)
        F = lambda: int(ft.get_value())                     # noqa: E731
        fring = always_redraw(lambda: VGroup(Circle(radius=F() / (NF // 2) * R, stroke_width=7, color=BLACK).move_to(PB),
                                             Circle(radius=F() / (NF // 2) * R, stroke_width=4, color=hexof(ls[KT(), F()])).move_to(PB)))
        trace = always_redraw(lambda: freq_curve(F(), 5, 1.0, upto=KT() + 1, dy=-0.05, halo=True))
        tdot = always_redraw(lambda: Dot3D([X(KT() + 0.5), Y(F()) - 0.08, Zs(ls[KT(), F()])], radius=0.1, color=WHITE, resolution=(8, 8)))
        fixed(fring)
        marks = VGroup()
        self.add(marks)
        for f, word in fpick:
            ft.set_value(f)
            kt.set_value(0)
            kc = next(k for k in range(N) if ls[k, f] >= LD)
            nm = tx(f"{word}: the ring on the spectrum", 22, AMB).to_edge(DOWN, buff=0.35)
            fixed(nm)
            self.add(fring, trace, tdot)
            self.play(FadeIn(nm), run_time=0.25)
            self.play(kt.animate.set_value(kc + 0.5), run_time=1.3 * (kc + 1) / N + 0.35, rate_func=linear)
            mk = Dot3D([X(kc + 0.5), Y(f) - 0.1, 0], radius=0.09, color=OURS, resolution=(8, 8))
            ml = tx(f"out of noise at step {kc + 1}", 20, OURS).move_to([X(kc + 0.5) * z0, sy(0) - 0.42, 0])
            fixed(ml)
            marks.add(mk)
            self.add(mk, ml)
            self.play(kt.animate.set_value(N - 0.5), run_time=0.8 * (N - kc) / N + 0.2, rate_func=linear)
            self.wait(0.15)
            keep = freq_curve(f, 2.6, 0.9, dy=-0.04)
            self.remove(trace, tdot)
            self.add(keep)
            marks.add(keep)
            self.play(FadeOut(nm), FadeOut(ml), run_time=0.25)
        self.remove(fring)
        n2 = tx("low frequencies come out of the noise first, high ones last:", 22, WHITE).to_edge(DOWN, buff=0.7)
        n2b = tx("this spread is the spectral frontier", 22, WHITE, bold=True).next_to(n2, DOWN, buff=0.1)
        fixed(n2, n2b)
        self.play(FadeIn(n2), FadeIn(n2b), run_time=0.4)
        self.wait(1.2)

        # ---- 3. look along the step axis: one curve per step = the spectrum of each x_t
        scurves = VGroup(*[step_curve(k, 1.3, 0.35) for k in range(0, N, 2)])
        t3 = title("the spectrum of each x<sub>t</sub>")
        fixed(t3)
        self.play(*[FadeOut(m) for m in (t2, d2, n2, n2b)], run_time=0.3)
        self.move_camera(phi=90 * DEGREES, theta=0, zoom=z0, frame_center=[0, 0, ZC],
                         added_anims=[FadeOut(fcurves), FadeOut(marks), FadeOut(plane_line), FadeIn(scurves),
                                      FadeIn(lab_f), FadeOut(lab_k)], run_time=2.0)
        sx = lambda y: y * z0                                # noqa: E731  screen x of a world y in this view
        pl2 = Line([X(N), Y(0), 0], [X(N), Y(NF // 2), 0], color=WHITE, stroke_width=2)
        d3 = tx("δ", 26, WHITE).move_to([sx(Y(NF // 2)) + 0.35, sy(0), 0])
        fixed(d3)
        self.add(pl2)
        self.play(FadeIn(t3), FadeIn(d3), run_time=0.3)
        kt.set_value(37.2)
        hc = always_redraw(lambda: step_curve(KT(), 5, 1.0, dx=0.1, halo=True))
        hd = always_redraw(lambda: Dot3D([X(KT() + 0.5) + 0.15, Y(max(fr_[KT()], 1)), 0], radius=0.1, color=OURS, resolution=(8, 8))
                           if fr_[KT()] >= 1 else VGroup())
        fring2 = always_redraw(lambda: VGroup(Circle(radius=max(0.01, fr_[KT()] / (NF // 2) * R), stroke_width=7, color=BLACK).move_to(PB),
                                              Circle(radius=max(0.01, fr_[KT()] / (NF // 2) * R), stroke_width=3.5, color=OURS).move_to(PB)))
        n3 = tx("it crosses δ at the spectral frontier (the ring)", 22, OURS).to_edge(DOWN, buff=0.35)
        fixed(fring2, n3)
        self.add(hc, hd, fring2)
        self.play(FadeIn(n3), run_time=0.3)
        self.wait(0.6)
        self.play(kt.animate.set_value(8.2), run_time=1.0, rate_func=smooth)
        self.play(kt.animate.set_value(47.2), run_time=1.7, rate_func=smooth)
        self.play(kt.animate.set_value(37.2), run_time=0.6, rate_func=smooth)
        self.wait(0.3)

        # ---- 4. from above: the spectrogram, with the frontier and our staircase
        t4 = title("seen from above: the spectrogram")
        fixed(t4)
        for m in (img, spec):
            m.clear_updaters()
        stp.clear_updaters()
        self.play(*[FadeOut(m) for m in (t3, d3, n3, img, spec, lab_i, lab_s, stp, hc, hd, fring2, pl2)], run_time=0.4)
        flat2 = surf.copy().stretch(1e-3, 2, about_point=ORIGIN)
        self.move_camera(phi=0, theta=-90 * DEGREES, zoom=0.95, frame_center=ORIGIN,
                         added_anims=[FadeOut(scurves), FadeIn(flat2), FadeIn(lab_k), FadeOut(lab_z), FadeOut(lab_f)], run_time=2.2)
        lab_f2 = tx("frequency →", 26, GREY_B).rotate(PI / 2).move_to([X(0) * 0.95 - 0.35, 0, 0])   # beside its axis
        fixed(lab_f2)
        self.play(FadeIn(lab_f2), run_time=0.2)
        self.play(FadeIn(t4), run_time=0.3)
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
            .arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(key_, DOWN, buff=0.3, aligned_edge=LEFT)
        k4.to_edge(RIGHT, buff=0.3)                          # its lines are wider than the key: keep it in the frame
        fixed(k4)
        self.play(Create(cut_h), Create(cut), FadeIn(k4[0]), run_time=1.1)
        self.play(Create(ours), FadeIn(k4[1]), run_time=1.3)
        self.wait(1.7)
