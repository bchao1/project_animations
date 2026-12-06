"""Spectral Tracing explainer clips, v6 (2026-11-19; v6b edits 2026-12-05).

v6b (Brian's review of the v6 finals, edited in place): E7 has no frontier line; ours is drawn in every panel and
each fixed rule is compared with it. E10 ends with the plot moved to the centre at its own size (no stretch), with
saturated blue / red lines. E4 shows Brian's Fig. S5 picks (68631 smooth, 66597 detailed) instead of 53626 / 47034.

v6: new E11_Resolution (more tokens, more gains): the same prompt at 1K, 2K and 4K, ours against full res on one wall
clock; the speedup grows with resolution; 4K is past the size FLUX.2 [klein] was trained at. Data: precompute_res.py.
Other scenes as v5.

v5:

v5 changes from v4 (Brian's feedback): E9 zooms to the supp figure's crops (each arm its own square around its own
text, fig_supp_4k_extrap.py) at native 4096 px. E10 plays the images one after another, faster and faster, each adding
its schedule, then the plot moves to the centre. New E1_Slices: the spectrogram (xy) with linked slices, one column =
the spectrum of x_t (yz) and one row = one frequency over time (xz), next to the real x_t and its 2D spectrum.

v4:

v4 changes from v3 (Brian's feedback on E4, E7, E9, E10): no hard-coded counts on screen; speedups over full res instead of
seconds or first-grow steps. E4 and E10 use the paper's Table 1 run (Aesthetic-Train-V2 2K, s2f2k; data
precompute_dist_atv2.py). E7: no grid sizes (only "2x jump" words), a legend for the grey hatch, no noise share for ours,
our name on two lines and shorter lines with more margin. E9: speedup under ours. E10: speedup per image; the end plot
fills the frame, centred, with its text on top; no SPEED line.

v3:

v3 changes from v2 (Brian's feedback on E2): after column 38, the spectrum and the line leave; the noisy image and the
spectrogram grow to fill the frame (each keeps its aspect ratio), and noise -> image runs in 6 s (v2: 12 s), with no
sweep.

v2:

v2 changes from v1 (Brian's feedback on E2): E2_Sweep has no unrolled rectangle. A radius turns 360° and takes in the
2D spectrum as it goes: the swept part leaves the disc (what is left is a shrinking fan), and the radius line holds the
running ring mean of what it swept. After the full turn the line is the ring-mean profile; it turns upright and moves
onto the spectrogram as that step's column. Then noise -> image, one turn per step, in sync. Other scenes as v1.

v1: Brian's picks from the 10 ideas: 1, 4, 7, 9, 10.

E2_Sweep       x_t -> 2D spectrum; a turning radius unrolls the disc into a rectangle (angle x frequency); each row
               averaged = one spectrogram column; then noise -> image with one turn per step, the spectrogram in sync.
E1_Surface     log SNR as a 3D surface over (step, frequency); the plane SNR = delta cuts it along the spectral frontier;
               our staircase walks the cut; the camera turns to top-down and it is the paper's spectrogram.
E4_Power       1000 random prompts of the main 2K benchmark as thumbnails, stacked by band power (the paper's ranking):
               a bell-shaped spread from smooth to detailed; zoom into both tails; one smooth and one detailed image.
E7_Heuristic   fixed rules (SPEED, Bottleneck Sampling, RALU: 2x jumps at set steps) waste compute on noise; ours grows
               when the frontier reaches the latent's edge and traces it.
E9_Text4K      4K text: full res and ours side by side, the zoom runs in sync and lands on each image's sign; full res
               misspells, ours is right.
E1_Slices      (v5) the spectrogram with linked slices: a column = the spectrum of x_t, a row = one frequency over time.
E10_Schedules  one image after another, each with its own traced schedule; then 1000 schedules at once vs one fixed one.

Black 3b1b style as x_clips_v6 (helpers from there and ../animation_sfs_v15.py). Data: precompute_dist.py (E4, E10),
precompute_text4k.py (E9); E1 and E7 use data/sfs_v3.npz (the climber, cinematic 14, paper Fig. 1).

    ./render_clips.sh l x_explainers_v1.py E1_Surface ...   (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, Spec, data, waste_pixels, ...)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)
GREEN = "#69F0AE"


# ================================================================== E1: the SNR surface and the delta plane
class E1_Surface(ThreeDScene):
    """log SNR of the climber over (step, frequency) as a surface in the paper's colours. The plane SNR = delta cuts it;
    the cut is the spectral frontier; our latent's staircase walks along it. Top-down, it is the spectrogram."""

    def construct(self):
        ls = np.clip(LS[RUN], -4, 2)
        X = lambda k: -3.3 + 8.7 * k / N                     # noqa: E731
        Y = lambda f: -2.9 + 5.8 * float(yfrac(f, 1.0))      # noqa: E731  compute-scaled rows, as the paper
        Zs = lambda v: (np.clip(v, -4, 2) - LD) * 0.55       # noqa: E731  delta plane at z = 0

        def h(k, f):
            k0 = int(np.clip(np.floor(k), 0, N - 1))
            fi = float(np.clip(f, 1, NF // 2))
            f0 = int(np.floor(fi))
            f1 = min(f0 + 1, NF // 2)
            a = fi - f0
            return (1 - a) * ls[k0, f0] + a * ls[k0, f1]

        RU, RV = N, 64
        fv = lambda v: max(1.0, float(f_of_y(v, 1.0)))       # noqa: E731  row fraction -> frequency
        surf = Surface(lambda u, v: np.array([X(u), -2.9 + 5.8 * v, Zs(h(u, fv(v)))]), u_range=[0, N - 1e-3], v_range=[0, 1],
                       resolution=(RU, RV), stroke_width=0, fill_opacity=1, checkerboard_colors=False)
        for face in surf:
            c = face.get_center()
            k = (c[0] + 3.3) / 8.7 * N
            col_ = hexof(h(k, fv((c[1] + 2.9) / 5.8)))
            face.set_fill(col_, opacity=1).set_stroke(col_, width=0.8, opacity=1)      # stroke hides the seams
        frame = VGroup(Line([X(0), Y(0), Zs(-4)], [X(N), Y(0), Zs(-4)], color=GREY_B, stroke_width=2),
                       Line([X(0), Y(0), Zs(-4)], [X(0), Y(NF // 2), Zs(-4)], color=GREY_B, stroke_width=2),
                       Line([X(0), Y(0), Zs(-4)], [X(0), Y(0), Zs(2)], color=GREY_B, stroke_width=2))
        lab_k = tx("step →", 30, GREY_B).move_to([0, Y(0) - 0.4, Zs(-4)])                       # flat on the floor
        lab_f = tx("frequency →", 30, GREY_B).rotate(PI / 2).move_to([X(0) - 0.4, 0, Zs(-4)])
        lab_z = tx("SNR →", 30, GREY_B).rotate(PI / 2, RIGHT).move_to([X(0) - 0.45, Y(0), Zs(1.2)])
        self.camera.should_apply_shading = False      # keep the paper colours (3D lighting greys them out)
        self.set_camera_orientation(phi=62 * DEGREES, theta=-62 * DEGREES, zoom=0.85, focal_distance=60)

        def key_row(items):
            g = VGroup(*[VGroup(sw, tx(t, 21, c)).arrange(RIGHT, buff=0.14) for sw, t, c in items]).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
            return g.to_corner(UL, buff=0.45)
        k1 = key_row([(Square(0.24, fill_color=hexof(1.0), fill_opacity=1, stroke_width=0), "signal (high)", WHITE),
                      (Square(0.24, fill_color=hexof(-3.6), fill_opacity=1, stroke_width=0), "noise (low)", WHITE)])
        self.add_fixed_in_frame_mobjects(k1)
        self.play(FadeIn(frame), FadeIn(lab_k), FadeIn(lab_f), FadeIn(surf), FadeIn(k1), run_time=1.2)
        self.begin_ambient_camera_rotation(rate=0.06)
        self.wait(2.2)

        # the plane SNR = delta
        plane = Polygon([X(0), Y(0), 0], [X(N), Y(0), 0], [X(N), Y(NF // 2), 0], [X(0), Y(NF // 2), 0],
                        stroke_color=WHITE, stroke_width=1.5, fill_color=WHITE, fill_opacity=0.24)
        k2 = tx("plane: SNR = δ", 21, WHITE).next_to(k1, DOWN, buff=0.3, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(k2)
        self.play(FadeIn(plane), FadeIn(k2), run_time=1.0)
        self.wait(1.2)

        # the cut: the spectral frontier
        fr = FRONT[RUN]
        pts = []
        for k in range(N):
            pts += [[X(k), Y(fr[k]), 0.03], [X(k + 1), Y(fr[k]), 0.03]]
        cut_h = VMobject(stroke_color=WHITE, stroke_width=9).set_points_as_corners(pts)
        cut = VMobject(stroke_color=BLACK, stroke_width=4).set_points_as_corners(pts)
        k3 = VGroup(VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=WHITE, stroke_width=8),
                           Line(LEFT * 0.2, RIGHT * 0.2, color=BLACK, stroke_width=3)),
                    tx("the cut = spectral frontier", 21)).arrange(RIGHT, buff=0.14).next_to(k2, DOWN, buff=0.22, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(k3)
        self.play(Create(cut_h), Create(cut), FadeIn(k3), run_time=1.8)
        self.wait(0.8)

        # ours walks the cut
        oc = ours_ceil(RUN)
        po = []
        for k in range(N):
            po += [[X(k), Y(oc[k]), 0.06], [X(k + 1), Y(oc[k]), 0.06]]
        ours = VMobject(stroke_color=OURS, stroke_width=5).set_points_as_corners(po)
        k4 = VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=OURS, stroke_width=5), tx("our latent size", 21, OURS)) \
            .arrange(RIGHT, buff=0.14).next_to(k3, DOWN, buff=0.22, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(k4)
        self.play(Create(ours), FadeIn(k4), run_time=2.2)
        self.wait(0.6)
        self.stop_ambient_camera_rotation()

        # top-down: the paper's spectrogram
        self.play(FadeOut(plane), FadeOut(k2), run_time=0.5)
        flat = surf.copy().stretch(1e-3, 2, about_point=ORIGIN)      # the surface sinks onto the plane: the spectrogram
        self.move_camera(phi=0, theta=-90 * DEGREES, zoom=0.95, added_anims=[Transform(surf, flat)], run_time=2.6)
        k5 = tx("seen from above: the paper's spectrogram", 26, WHITE).to_edge(DOWN, buff=0.3)
        self.add_fixed_in_frame_mobjects(k5)
        self.play(FadeIn(k5), run_time=0.5)
        self.wait(2.0)


# ================================================================== E7: fixed rules vs tracing


def _own(steps, ceils):
    """a schedule on its own steps (ceiling ring per own step)."""
    return np.concatenate([np.full(k, c, float) for k, c in zip(steps, ceils)])


_SPEED = ceil_of(np.where(np.arange(N) < 36, 128, 256))
# v6c (Brian, 2026-12-06): Bottleneck and RALU at their default settings over 50 steps, the same schedules as the
# project page's hatched plots (figure_scripts/web_viz_build.py, static/viz/viz_data.js): Bottleneck's 6:20:8 ratio as
# 11 + 30 + 9 = 50 steps at rings 128 / 64 / 128; RALU's level-4 ratio 5:6:7 as 14 + 17 + 19 = 50 steps at rings
# 64 / 64 sqrt(1.9) / 128. (v6c draft used the 20- and 18-step time-matched configs, stretched over 50.)
_BN = ((11, 30, 9), (128, 64, 128))
_RA = ((14, 17, 19), (64, 64 * np.sqrt(1.9), 128))
RULES = [   # (name, rule lines, ceiling ring per drawn step, ceiling ring per OWN step); all three run 50 steps now,
    # so drawn = own
    ("SPEED", ["one 2× jump,", "at the same step", "for every image"], _SPEED, _SPEED),
    ("Bottleneck Sampling", ["a 2× drop, then a 2× jump,", "stage lengths set by hand"], _own(*_BN), _own(*_BN)),
    ("RALU", ["two jumps,", "stage lengths set by hand"], _own(*_RA), _own(*_RA)),
]


def compute_of(own):
    """v6c: estimated compute of a run, as the project page's compute bars: the sum over the method's OWN steps of the
    per-step compute (paper FLOP model, yfrac(ring, 1) = per-step FLOPs of the latent that holds that ring / full-res
    step), divided by 50 full-res steps."""
    return float(yfrac(np.asarray(own, float), 1.0).sum() / N)


def vs_ours(own, oc):
    """v6c: (big text, caption) for this rule against ours. All rules run our 50 steps, so the hatched area is the
    compute it spends above ours: X = hatched area / area under our curve (compute-spaced axis). Checked against the
    compute estimate compute_of(rule) / compute_of(ours) - 1 (equal while ours never rises above the rule)."""
    yc, yo = yfrac(np.asarray(own, float), 1.0), yfrac(np.asarray(oc, float), 1.0)
    assert len(yc) == len(yo) == N
    x = float(np.maximum(yc - yo, 0).sum() / yo.sum())
    d = compute_of(own) / compute_of(oc) - 1
    assert abs(x - d) < 0.005, (x, d)
    if abs(x) < 0.05:
        return "≈ same", "compute as ours"
    return f"+{x * 100:.0f}%", "more compute than ours"


def waste_swatch(s=0.3):
    """the paper's wasted-compute swatch: see-through grey under black '/' hatching."""
    sq = Square(s, stroke_width=0, fill_color="#8a8a8a", fill_opacity=0.55)
    c = sq.get_center()
    g = VGroup(Square(s, stroke_width=0, fill_color="#0B2D5B", fill_opacity=1), sq)
    for d in np.linspace(-s * 0.8, s * 0.8, 6):
        p0 = np.array([max(-s / 2, -s / 2 + d), max(-s / 2, -s / 2 - d), 0])
        p1 = np.array([min(s / 2, s / 2 + d), min(s / 2, s / 2 - d), 0])
        g.add(Line(c + p0, c + p1, stroke_width=2, color="#1a1a1a"))
    return g


class E7_Heuristic(Scene):
    """Fixed rules grow in 2x jumps at set steps, the same for every image. Ours grows by a few tokens whenever the
    frontier reaches the latent's edge. The grey hatch is the compute each fixed rule spends above ours.

    v6c (Brian + co-author, 2026-12-06): the hatch now compares each fixed rule with ours, not with the spectral
    frontier: it is the area between its curve and ours where it is above ours (frequency axis spaced by compute, so
    area = compute). It fills in left to right with the curve, new for each rule. The number is the rule's estimated
    compute against ours: compute_of() sums the per-step FLOP model over the method's steps / 50 full-res steps, as the
    project page's compute bars; vs_ours() shows "+X% more compute than ours" with X = hatched area / area under
    our curve, and asserts it equals compute_of(rule) / compute_of(ours) - 1. All three rules are the
    50-step schedules of the project page's hatched plots (SPEED-2; Bottleneck and RALU at their default ratios over
    50 steps), so they are drawn on their real steps with no stretch, and the hatched area is the number's difference.
    Ours has no hatch at the end."""

    def construct(self):
        # v6b (Brian, 2026-12-05): no frontier line (it and ours did not line up closely); ours is drawn in every
        # panel and each fixed rule is compared with it.
        sp = Spec(RUN, [-2.2, 0.15, 0], 6.9, 4.9, c=1.0)
        frame = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        yt = VGroup(tx("compute per step →", 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.2))   # v4: no token counts
        xl = tx("step →", 22, GREY_B).next_to(frame, DOWN, buff=0.15)
        RX = 4.45
        head = tx("fixed rules", 36, WHITE, bold=True).move_to([RX, 2.75, 0])

        def line_key(col_, s_):
            return VGroup(VGroup(Line(LEFT * 0.2, RIGHT * 0.2, color=BLACK, stroke_width=8),
                                 Line(LEFT * 0.2, RIGHT * 0.2, color=col_, stroke_width=5)), tx(s_, 20, GREY_B)).arrange(RIGHT, buff=0.12)
        legend = VGroup(line_key(WHITE, "fixed rule"), line_key(OURS, "Spectral Tracing (ours)"),
                        VGroup(waste_swatch(), tx("wasted: compute above ours", 20, GREY_B)).arrange(RIGHT, buff=0.12)) \
            .arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([RX, -2.6, 0])
        self.add(sp.im, frame, yt, xl, legend)
        oc = ours_ceil(RUN)
        ours = sp.stairs(oc, OURS, 5, halo=BLACK)
        self.play(FadeIn(head), Create(ours), run_time=0.8)
        k = ValueTracker(0.0)

        def ht_of(ceil):
            """v6c: the hatch between ours (below) and this rule (above), for the steps up to k."""
            m = ImageMobject(waste_pixels(oc, ceil, 1.0, 0))
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.stretch_to_fit_width(sp.w)
            m.stretch_to_fit_height(sp.h)
            m.move_to(sp.center)
            m.add_updater(lambda m_, dt: setattr(m_, "pixel_array", waste_pixels(oc, ceil, 1.0, int(round(k.get_value())))))
            return m

        def jumps(ceil, col_):
            g = VGroup()
            for k_ in range(1, N):
                if ceil[k_] > ceil[k_ - 1] * 1.3 or ceil[k_] < ceil[k_ - 1] / 1.3:
                    r = ceil[k_] / ceil[k_ - 1]
                    t = ("2× jump" if abs(r - 2) < 0.05 else "jump") if r > 1 else ("2× drop" if abs(r - 0.5) < 0.02 else "drop")
                    g.add(badge(t, 18, col_).next_to(sp.P(k_, max(ceil[k_], ceil[k_ - 1])), UP, buff=0.08))
            return g
        cur = None
        for name, rule, ceil, own in RULES:
            st = sp.stairs(ceil, WHITE, 5, halo=BLACK)
            k.set_value(0)
            ht = ht_of(ceil)
            txt = [tx(name, 28, WHITE, bold=True), *[tx(r, 21, GREY_B) for r in rule]]
            words = VGroup(*txt).arrange(DOWN, buff=0.12)
            big, small = vs_ours(own, oc)
            cap = tx(small, 22, GREY_B)
            pct = tx(big, 50, AMB, bold=True)
            col = VGroup(words, pct, cap).arrange(DOWN, buff=0.16).move_to([RX, 0.55, 0])
            pct.shift(DOWN * 0.08)
            cap.shift(DOWN * 0.08)
            num = VGroup(pct, cap).copy().set_opacity(0)
            num.add_updater(lambda m_: m_.set_opacity(float(np.clip(k.get_value() / N * 1.6 - 0.6, 0, 1))))   # fades in near the end of the fill
            jm = jumps(ceil, WHITE)
            if cur is not None:
                self.play(FadeOut(cur), run_time=0.4)
            grow = always_redraw(lambda c_=ceil: sp.stairs(c_, WHITE, 5, upto=max(1, int(np.ceil(k.get_value()))), halo=BLACK))
            self.add(ht, grow, num)                # line, hatch and number move together, step by step
            self.bring_to_front(ours)
            self.play(FadeIn(words), k.animate.set_value(N), run_time=1.3, rate_func=linear)
            ht.clear_updaters()
            ht.pixel_array = waste_pixels(oc, ceil, 1.0, N)
            for m in (num, grow):
                m.clear_updaters()
            self.remove(num, grow)
            self.add(pct, cap, st)
            self.bring_to_front(st, ours)
            self.play(FadeIn(jm), run_time=0.4)
            cur = Group(ht, st, words, pct, cap, jm)
            self.wait(1.6)

        # ours alone: no hatch (ours against itself)
        head2 = tx("traced", 36, OURS, bold=True).move_to(head)
        lab = VGroup(tx("Spectral Tracing", 30, OURS, bold=True), tx("(ours)", 26, OURS, bold=True),
                     tx("grows a few tokens", 22, GREY_B), tx("whenever new detail", 22, GREY_B),
                     tx("rises above the noise", 22, GREY_B)).arrange(DOWN, buff=0.12).move_to([RX, 0.6, 0])
        lab[2].shift(DOWN * 0.15)
        lab[3].shift(DOWN * 0.15)
        lab[4].shift(DOWN * 0.15)
        self.play(FadeOut(cur), FadeOut(head), FadeOut(legend[0]), FadeOut(legend[2]), run_time=0.5)
        self.play(FadeIn(head2), FadeIn(lab), run_time=1.0)
        self.bring_to_front(ours)
        self.wait(3.2)


# ================================================================== E9: 4K text, synced zoom
T4 = os.path.join(SOC, "data", "text4k")


class E9_Text4K(Scene):
    """Full res (left) and ours (right) at 4096²; the zoom runs in sync (same timing, same zoom) and lands on each image's
    sign. Full res misspells the asked string; ours is right."""

    PX = 900

    def construct(self):
        from PIL import Image
        meta = json.load(open(os.path.join(T4, "meta.json")))
        S, XS, Y0 = 6.3, (-3.35, 3.35), -0.3
        old = None
        for n_, m in enumerate(meta):
            ims = {a: Image.open(os.path.join(T4, f"{m['idx']}_{a}_4k.jpg")) for a in ("fullres", "ours")}
            for im_ in ims.values():
                im_.load()
            z = ValueTracker(0.0)

            def view(a, m=m, ims=ims, z=z):
                x0, y0, s = m["win"][a]
                t = smooth(float(np.clip(z.get_value(), 0, 1)))
                L, T_, W = (1 - t) * 0 + t * x0, (1 - t) * 0 + t * y0, (1 - t) * 4096 + t * s
                box = [L, T_, L + W, T_ + W]                                       # native 4096 px
                return to_rgba(np.asarray(ims[a].resize((self.PX, self.PX), Image.BICUBIC, box=box, reducing_gap=2.0), np.uint8))
            pans = Group()
            for a, x in zip(("fullres", "ours"), XS):
                im = ImageMobject(view(a))
                im.height = S
                im.move_to([x, Y0, 0])
                im.add_updater(lambda mob, dt, a=a, x=x: (setattr(mob, "pixel_array", view(a)), mob.set_height(S), mob.move_to([x, Y0, 0])))
                pans.add(im)
            ask = VGroup(tx("the prompt asks for", 24, GREY_B), tx(f"“{m['target']}”", 34, WHITE, bold=True)) \
                .arrange(RIGHT, buff=0.25).move_to([0, 3.35, 0])
            labs = VGroup(tx("full resolution", 26).move_to([XS[0], Y0 - S / 2 - 0.32, 0]),
                          tx(f"Spectral Tracing (ours) · {m['total_s']['fullres'] / m['total_s']['ours']:.1f}× faster", 26, OURS)
                          .move_to([XS[1], Y0 - S / 2 - 0.32, 0]))
            new = Group(pans, ask, labs)
            if old is None:
                self.add(new)
                self.wait(0.8)
            else:
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
                self.add(cover)
                self.play(FadeIn(cover), run_time=0.3)
                self.remove(*old.get_family())
                self.add(new)
                self.bring_to_front(cover)
                self.play(FadeOut(cover), run_time=0.3)
                self.remove(cover)
                self.wait(0.5)
            self.play(z.animate.set_value(1.0), run_time=1.4, rate_func=linear)
            bad = badge("✗  misspelled", 26, RED)        # the OCR reads are rough, so no read-out on screen
            good = badge("✓  correct", 26, GREEN)
            on_corner(bad, pans[0], DL, buff=0.12)
            on_corner(good, pans[1], DL, buff=0.12)
            self.play(FadeIn(bad), FadeIn(good), run_time=0.3)
            self.wait(1.6)
            for p in pans:
                p.clear_updaters()
            old = Group(new, bad, good)
        self.wait(0.4)


# ================================================================== E4: 1000 images by band power
DIST = os.path.join(SOC, "data", "dist_atv2")      # v4: the paper's Table 1 run (precompute_dist_atv2.py)
# v6b (Brian, 2026-12-05): Brian's own Fig. S5 picks from this same run (S5 Picks page): mooncakes on orange (smooth,
# power rank 65 of 1000) and a hill town under mountains (detailed, rank 953, in the top 5 %). v4 had 53626 / 47034.
PICK_LO, PICK_HI = 68631, 66597


def _dist():
    """meta[idx] = {band, spd (full res / ours, this prompt)}; z = all.npz; pos = row of idx in z; tails = set speedups."""
    z = np.load(os.path.join(DIST, "all.npz"))
    tails = json.load(open(os.path.join(DIST, "meta.json")))["tails"]
    meta = {int(i): {"band": float(b), "spd": float(f / o)} for i, b, f, o in zip(z["idx"], z["band"], z["total_full"], z["total_ours"])}
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    return meta, z, pos, tails


class E4_Power(MovingCameraScene):
    """1000 random prompts of the main 2K benchmark (4KLSDB), each thumbnail stacked by its band power (the paper's
    ranking: mean ln P over rings 32..128). Smooth images on the left, detailed on the right, the average in the middle.
    The camera zooms into both tails; then one smooth and one detailed image with their own time and first grow."""

    def construct(self):
        meta, z, pos, tails = _dist()
        ids = sorted(meta, key=lambda i: meta[i]["band"])
        b = np.array([meta[i]["band"] for i in ids])
        NB = 90
        lo, hi = np.quantile(b, [0.005, 0.995])                 # the few outliers go into the edge bins
        bins = np.clip(((b - lo) / (hi - lo) * NB).astype(int), 0, NB - 1)
        cnt = np.bincount(bins, minlength=NB)
        s = min(11.8 / NB, 5.0 / cnt.max())
        X0, Y0 = -NB * s / 2, -2.55
        slot, fill = [], np.zeros(NB, int)
        for k in range(len(ids)):
            slot.append(np.array([X0 + (bins[k] + 0.5) * s, Y0 + (fill[bins[k]] + 0.5) * s, 0]))
            fill[bins[k]] += 1
        rng = np.random.default_rng(1)
        start = [np.array([rng.uniform(-6.8, 6.8), rng.uniform(-3.7, 3.7), 0]) for _ in ids]
        ims = Group()
        for i in ids:
            m = ImageMobject(to_rgba(load_px(os.path.join(DIST, "thumb", f"{i}.jpg"), 96)))
            m.height = s * 0.94
            ims.add(m)
        t = ValueTracker(0.0)

        def upd(g, dt):
            a = smooth(float(np.clip(t.get_value(), 0, 1)))
            for m, p0, p1 in zip(g, start, slot):
                m.move_to((1 - a) * p0 + a * p1)
        ims.add_updater(upd)
        upd(ims, 0)
        self.play(FadeIn(ims, lag_ratio=0.002), run_time=1.2)
        self.play(t.animate.set_value(1.0), run_time=2.4, rate_func=linear)
        ims.clear_updaters()

        xb = lambda v: X0 + (v - lo) / (hi - lo) * NB * s      # noqa: E731
        axis = VGroup(Line([X0 - 0.1, Y0, 0], [-X0 + 0.1, Y0, 0], color=GREY_B, stroke_width=2),
                      tx("detail (power at high frequencies) →", 24, GREY_B).move_to([0, Y0 - 0.75, 0]),
                      tx("smooth", 26, "#80DEEA", bold=True).move_to([X0 + 0.5, Y0 - 0.35, 0]),
                      tx("detailed", 26, "#FF8A65", bold=True).move_to([-X0 - 0.6, Y0 - 0.35, 0]))
        mu = float(b.mean())
        avg = VGroup(DashedLine([xb(mu), Y0, 0], [xb(mu), Y0 + cnt.max() * s + 0.35, 0], color=WHITE, stroke_width=2.5, dash_length=0.08),
                     tx("average", 24, WHITE).move_to([xb(mu), Y0 + cnt.max() * s + 0.6, 0]))
        self.play(FadeIn(axis), FadeIn(avg), run_time=0.7)
        self.wait(1.0)

        # zoom into the smooth tail, then the detailed tail
        fr = self.camera.frame
        q = np.quantile(b, [0.05, 0.95])
        tl = [k for k in range(len(ids)) if b[k] <= q[0]]
        th = [k for k in range(len(ids)) if b[k] >= q[1]]
        t_lo, t_hi = tails["low"], tails["high"]          # the paper's bottom / top 5 % power sets (Table 1)

        def tail_box(ks):
            pts = np.array([slot[k] for k in ks])
            return pts[:, 0].min() - s / 2, pts[:, 0].max() + s / 2, pts[:, 1].max() + s / 2
        for ks, col_, word, tt in ((tl, "#80DEEA", "smoothest 5%", t_lo), (th, "#FF8A65", "most detailed 5%", t_hi)):
            x0, x1, ytop = tail_box(ks)
            W = max(x1 - x0 + 1.2, 3.4)
            c = np.array([(x0 + x1) / 2, Y0 + 0.8, 0])
            note = VGroup(tx(word, 13, col_, bold=True), tx(f"{tt:.2f}× faster than full res", 11, WHITE)).arrange(DOWN, buff=0.05)
            nb = RoundedRectangle(width=note.width + 0.2, height=note.height + 0.14, corner_radius=0.06, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=0.8).move_to(note)
            note = VGroup(nb, note).move_to(c + UP * (W * 9 / 32 - 0.3))
            box = Rectangle(width=x1 - x0 + 0.04, height=ytop - Y0 + 0.04, stroke_color=col_, stroke_width=2) \
                .move_to([(x0 + x1) / 2, (Y0 + ytop) / 2, 0])
            self.play(fr.animate.set(width=W).move_to(c), run_time=1.6)
            self.play(Create(box), FadeIn(note), run_time=0.4)
            self.wait(1.6)
            self.play(FadeOut(note), FadeOut(box), run_time=0.2)
        self.play(fr.animate.set(width=config.frame_width).move_to(ORIGIN), run_time=1.4)
        # v6b: the wall is static from here on, so draw it once as one full-frame image (same pixels); 1000
        # ImageMobjects cost 10-30 s per 1080p frame
        self.remove(avg)                     # v6b: "average" stays a separate mobject; it fades out with the dim
        self.renderer.update_frame(self, ignore_skipping=True)
        wall = ImageMobject(np.array(self.renderer.get_frame()))
        wall.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        wall.height = config.frame_height
        wall.move_to(ORIGIN)
        self.remove(ims, axis)
        self.add(wall, avg)

        # one smooth and one detailed image, big
        dim = Rectangle(width=16, height=9, fill_color=BLACK, fill_opacity=0.72, stroke_width=0)
        self.play(FadeIn(dim), FadeOut(avg), run_time=0.4)   # v6b: no "average" label over the town image
        for i, x, col_, word in ((PICK_LO, -3.4, "#80DEEA", "smooth"), (PICK_HI, 3.4, "#FF8A65", "detailed")):
            k = ids.index(i)
            src = ims[k]
            big = ImageMobject(to_rgba(load_px(os.path.join(DIST, f"{i}_720.jpg"), 720)))
            big.height = src.height
            big.move_to(src)
            self.add(big)
            self.play(big.animate.set_height(3.9).move_to([x, 0.75, 0]), run_time=0.9)
            k2 = pos[i]
            lab = VGroup(tx(word, 30, col_, bold=True),
                         tx(f"{meta[i]['spd']:.1f}× faster than full res", 24, WHITE)) \
                .arrange(DOWN, buff=0.12).next_to(big, DOWN, buff=0.22)
            self.play(FadeIn(lab), run_time=0.3)
        self.wait(2.6)


# ================================================================== E10: every image its own schedule
C_LO, C_HI = "#3D8BFF", "#FF3333"      # v6b (Brian, 2026-12-05): saturated blue / red (v6: pale cyan / salmon, too faint)


def _sharp(q, k=9.0):
    """band power rank in [0, 1] -> colour weight; most lines read clearly blue or red, few in the middle (v6b; v6c
    does not use it)."""
    lo, hi = 1 / (1 + np.exp(k / 2)), 1 / (1 + np.exp(-k / 2))
    return float((1 / (1 + np.exp(-k * (q - 0.5))) - lo) / (hi - lo))


GRAD = ["#2FA4FF", "#8C7CFF", "#E455F0", "#FF3D6E", "#FF3333"]   # v6c: smooth (blue) -> detailed (red), all bright


def grad_col(q):
    """v6c: band power rank q in [0, 1] -> a continuous colour along GRAD (linear between stops). Every stop is bright
    and saturated, so thin lines stay readable on black (a plain RGB blend of blue and red goes dull purple in the
    middle; an HSV hue sweep passes a dark pure blue)."""
    x = float(np.clip(q, 0, 1)) * (len(GRAD) - 1)
    i = min(int(x), len(GRAD) - 2)
    return interpolate_color(ManimColor(GRAD[i]), ManimColor(GRAD[i + 1]), x - i)


def grad_bar(w=2.4, h=0.2, n=80):
    return VGroup(*[Rectangle(width=w / n, height=h, stroke_width=1, stroke_color=grad_col(q), fill_opacity=1, fill_color=grad_col(q))
                    for q in np.linspace(0, 1, n)]).arrange(RIGHT, buff=0)      # same-colour stroke hides the seams


class E10_Schedules(Scene):
    """v5: the images play one after another, faster and faster (a fixed shuffled order), each adding its own traced
    schedule (latent size per step, colour = band power rank) and showing its own speedup over full res. Then the plot
    moves to the centre at its own size (v6b), with its words on top. No counts on screen.

    v6c (Brian, 2026-12-06): the smooth -> detailed colouring is a continuous gradient over band power rank (grad_col:
    bright blue -> violet -> magenta -> pink -> red), not two solid colours; a gradient bar is shown while the images
    play and in the end title."""

    def construct(self):
        # v6c (Brian, 2026-12-06, at 15.3 s): "the red to blue should be gradient instead of fixed solid color". Each
        # schedule's colour is now a continuous gradient over its image's band power rank (grad_col: blue = smooth,
        # violet / magenta / pink in between, red = detailed, all bright), not the v6b two-colour sigmoid blend.
        # A gradient colour bar (smooth -> detailed) sits under the image while the images play, and in the end title.
        meta, z, pos, tails = _dist()
        order = json.load(open(os.path.join(DIST, "meta.json")))["order"]
        b = np.array(sorted(meta[i]["band"] for i in meta))
        colof = lambda v: grad_col(np.searchsorted(b, v) / (len(b) - 1))  # noqa: E731
        IM = np.array([-4.55, 0.35, 0])
        geo = {"o": np.array([-1.6, -2.45, 0]), "w": 7.6, "h": 5.0}

        def P(k, n, g):
            return g["o"] + np.array([k / N * g["w"], (n - 64) / (256 - 64) * g["h"], 0])

        def stairs(sides, col_, sw, op, g=geo):
            pts = []
            for k in range(N):
                a_, b_ = P(k, sides[k], g), P(k + 1, sides[k], g)
                if pts:
                    pts.append(a_)
                pts += [a_, b_]
            return VMobject(stroke_color=col_, stroke_width=sw, stroke_opacity=op).set_points_as_corners(pts)

        def axes(g, fs=22):
            o, w, h = g["o"], g["w"], g["h"]
            lines = VGroup(Line(o, o + RIGHT * w, color=GREY_B, stroke_width=2), Line(o, o + UP * h, color=GREY_B, stroke_width=2))
            labs = VGroup(tx("step →", fs, GREY_B).next_to(o + RIGHT * w / 2, DOWN, buff=0.15),
                          tx("latent size →", fs, GREY_B).rotate(PI / 2).next_to(o + UP * h / 2, LEFT, buff=0.2))
            return lines, labs
        ax_l, ax_t = axes(geo)
        lines = [stairs(z["sides"][pos[i]], colof(meta[i]["band"]), 1.4, 0.0) for i in order]
        cloud = VGroup(*lines)
        self.add(ax_l, ax_t, cloud)

        cache = {}

        def px(i):
            if i not in cache:
                h = os.path.join(DIST, "hi", f"{i}.jpg")
                cache[i] = to_rgba(load_px(h if os.path.exists(h) else os.path.join(DIST, "thumb", f"{i}.jpg"), 384))
            return cache[i]
        NT, T = len(order), 11.0
        tt = ValueTracker(0.0)
        n_of = lambda: int(min(NT, max(1, np.floor(NT ** (tt.get_value() / T)))))   # noqa: E731  1 -> all, faster and faster
        shown = [0]

        def reveal(m, dt):
            n = n_of()
            for j in range(shown[0], n):
                lines[j].set_stroke(opacity=0.95 if j < 12 else 0.7, width=2.2 if j < 12 else 1.4)
            shown[0] = max(shown[0], n)
        cloud.add_updater(reveal)
        im = ImageMobject(px(order[0]))
        im.height = 3.4
        im.move_to(IM)
        im.add_updater(lambda m, dt: setattr(m, "pixel_array", px(order[n_of() - 1])))
        rim = always_redraw(lambda: SurroundingRectangle(im, buff=0, color=colof(meta[order[n_of() - 1]]["band"]), stroke_width=4))
        lab = always_redraw(lambda: tx(f"{meta[order[n_of() - 1]]['spd']:.1f}× faster than full res", 22, WHITE).next_to(IM + DOWN * 1.7, DOWN, buff=0.2))
        top = always_redraw(lambda: stairs(z["sides"][pos[order[n_of() - 1]]], OURS, 5, 1.0))
        key0 = VGroup(tx("smooth", 20, grad_col(0), bold=True), grad_bar(1.6, 0.16), tx("detailed", 20, grad_col(1), bold=True)) \
            .arrange(RIGHT, buff=0.12).next_to(IM + DOWN * 1.7, DOWN, buff=0.75)
        self.add(im, rim, lab, top, key0)
        self.wait(0.4)
        self.play(tt.animate.set_value(T), run_time=T, rate_func=linear)
        for m in (cloud, im):
            m.clear_updaters()
        reveal(cloud, 0)
        self.remove(rim, lab, top)
        self.play(FadeOut(im), FadeOut(key0), *[ln.animate.set_stroke(opacity=0.7, width=1.4) for ln in lines[:12]], run_time=0.5)

        # v6b (Brian, 2026-12-05): the plot moves to the centre at its own size (v6 stretched it to fill the frame);
        # the words stay on top
        head = VGroup(tx("every image traces its own schedule", 32, WHITE, bold=True),
                      VGroup(tx("smooth", 22, grad_col(0), bold=True), grad_bar(2.0, 0.2), tx("detailed", 22, grad_col(1), bold=True))
                      .arrange(RIGHT, buff=0.12)).arrange(RIGHT, buff=0.6).move_to([0, 3.4, 0])
        plot = VGroup(ax_l, ax_t, cloud)
        plot.generate_target()
        c0 = ax_l.get_center()
        plot.target.shift(np.array([-c0[0], -0.3 - c0[1], 0]))
        self.play(MoveToTarget(plot), run_time=1.2)
        self.play(FadeIn(head), run_time=0.6)
        self.wait(3.0)


# ================================================================== E1 (v5): linked slices of the spectrogram
class E1_Slices(Scene):
    """The spectrogram (xy: step across, frequency up) with two linked slices. Right (yz): one column = the SNR spectrum
    of the x_t at that step. Bottom (xz): one row = how one frequency comes out of noise over the steps. Both cross the
    delta line at the spectral frontier. Left: the real x_t and its 2D spectrum at the chosen step. Climber (cinematic 14)."""

    def construct(self):
        ls = np.clip(LS[RUN], -4, 2)
        fr_ = FRONT[RUN]
        sp = Spec(RUN, [-0.5, 0.9, 0], 6.2, 4.0, c=0.0)      # linear rows: the slices stay readable
        frame = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        sp.set_pixels(upto=N - 1)
        fr = sp.frontier(sw=3)
        XR0, XRW = sp.right + 0.45, 2.55              # right panel: SNR across, frequency up (shared with the spectrogram)
        YB0, YBH = -3.35, 1.55                         # bottom panel: SNR up, step across (shared)
        xr = lambda v: XR0 + (np.clip(v, -4, 2) + 4) / 6 * XRW     # noqa: E731
        yb = lambda v: YB0 + (np.clip(v, -4, 2) + 4) / 6 * YBH     # noqa: E731
        yf = lambda f: sp.P(0, f)[1]                                # noqa: E731
        xk = lambda k: sp.P(k + 0.5, 0)[0]                          # noqa: E731
        A, Bs, S = np.array([-5.75, 1.95, 0]), np.array([-5.75, -0.6, 0]), 2.05

        k_, f_ = ValueTracker(37), ValueTracker(40)
        K = lambda: int(round(k_.get_value()))        # noqa: E731
        F = lambda: int(round(f_.get_value()))        # noqa: E731
        xc, sc = {}, {}

        def xt_px(i):
            if i not in xc:
                xc[i] = to_rgba(load_px(xt_path(i), 400))
            return xc[i]

        def s2(i):
            if i not in sc:
                sc[i] = map2d_pixels(i)
            return sc[i]
        img = ImageMobject(xt_px(37))
        img.height = S
        img.move_to(A)
        spec = ImageMobject(s2(37))
        spec.height = S
        spec.move_to(Bs)
        img.add_updater(lambda m, dt: setattr(m, "pixel_array", xt_px(K())))
        spec.add_updater(lambda m, dt: setattr(m, "pixel_array", s2(K())))
        la = always_redraw(lambda: tx(f"x{sub('t')} at step {K() + 1}", 20, AMB).next_to(img, UP, buff=0.12))
        lb = tx("its 2D spectrum", 20, GREY_B).next_to(spec, DOWN, buff=0.12)
        lc = tx("spectrogram", 24).next_to(frame, UP, buff=0.15)
        ylab = tx("frequency →", 20, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.12)
        self.add(sp.im, frame, fr, lc, ylab)
        self.play(FadeIn(img), FadeIn(spec), FadeIn(la), FadeIn(lb), run_time=0.8)
        self.wait(0.6)

        # ---- one column = the spectrum of this x_t (the yz view)
        rbase = VGroup(Line([XR0, sp.bottom, 0], [XR0 + XRW, sp.bottom, 0], color=GREY_B, stroke_width=1.5),
                       DashedLine([xr(LD), sp.bottom, 0], [xr(LD), sp.top, 0], color=WHITE, stroke_width=2, dash_length=0.07),
                       tx("δ", 20, WHITE).next_to([xr(LD), sp.top - 0.15, 0], RIGHT, buff=0.08),
                       tx("SNR →", 18, GREY_B).next_to([XR0 + XRW / 2, sp.bottom, 0], DOWN, buff=0.1))
        rtitle = tx("one column:", 20, AMB).next_to([XR0 + XRW / 2, sp.top, 0], UP, buff=0.4)
        rtitle2 = tx(f"the spectrum of this x{sub('t')}", 20, AMB).next_to(rtitle, DOWN, buff=0.04)
        col = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=AMB, stroke_width=2.5).move_to([xk(K()), sp.center[1], 0]))
        rcurve = always_redraw(lambda: VMobject(stroke_color=AMB, stroke_width=3).set_points_as_corners(
            [[xr(ls[K(), f]), yf(f), 0] for f in range(1, NF // 2 + 1)]))

        def rdot():
            f0 = fr_[K()]
            g = VGroup()
            if f0 >= 1:
                g.add(Dot([xr(LD), yf(f0), 0], radius=0.07, color=WHITE), Dot([xk(K()), yf(f0), 0], radius=0.07, color=WHITE))
            return g
        rd = always_redraw(rdot)
        self.play(Create(col), FadeIn(rbase), FadeIn(rtitle), FadeIn(rtitle2), Create(rcurve), run_time=1.2)
        self.add(rd)
        self.wait(1.0)
        self.play(k_.animate.set_value(6), run_time=1.6, rate_func=smooth)
        self.play(k_.animate.set_value(45), run_time=2.6, rate_func=smooth)
        self.play(k_.animate.set_value(37), run_time=0.8, rate_func=smooth)
        self.wait(0.4)

        # ---- one row = one frequency over time (the xz view)
        bbase = VGroup(Line([sp.left, YB0, 0], [sp.left, YB0 + YBH, 0], color=GREY_B, stroke_width=1.5),
                       DashedLine([sp.left, yb(LD), 0], [sp.right, yb(LD), 0], color=WHITE, stroke_width=2, dash_length=0.07),
                       tx("δ", 20, WHITE).next_to([sp.right, yb(LD), 0], RIGHT, buff=0.06),
                       tx("step →", 18, GREY_B).next_to([sp.center[0], YB0, 0], DOWN, buff=0.08),
                       tx("SNR →", 18, GREY_B).rotate(PI / 2).next_to([sp.left, YB0 + YBH / 2, 0], LEFT, buff=0.1))
        btitle = always_redraw(lambda: VGroup(tx("one row:", 20, "#80DEEA"), tx(f"frequency {F()} over time", 20, "#80DEEA"))
                               .arrange(DOWN, buff=0.04).move_to([XR0 + XRW / 2, YB0 + YBH / 2, 0]))
        row = always_redraw(lambda: Line([sp.left, yf(F()), 0], [sp.right, yf(F()), 0], color="#80DEEA", stroke_width=2.5))
        bcurve = always_redraw(lambda: VMobject(stroke_color="#80DEEA", stroke_width=3).set_points_as_corners(
            [[xk(k), yb(ls[k, F()]), 0] for k in range(N)]))

        def bdot():
            ks = [k for k in range(N) if ls[k, F()] >= LD]
            g = VGroup()
            if ks:
                g.add(Dot([xk(ks[0]), yb(LD), 0], radius=0.07, color=WHITE), Dot([xk(ks[0]), yf(F()), 0], radius=0.07, color=WHITE))
            return g
        bd = always_redraw(bdot)
        self.play(Create(row), FadeIn(bbase), FadeIn(btitle), Create(bcurve), run_time=1.2)
        self.add(bd)
        self.wait(1.0)
        self.play(f_.animate.set_value(6), run_time=1.4, rate_func=smooth)
        self.play(f_.animate.set_value(120), run_time=2.4, rate_func=smooth)
        self.play(f_.animate.set_value(40), run_time=0.8, rate_func=smooth)
        note = tx("both cross δ on the spectral frontier", 22, WHITE, bold=True).to_edge(UP, buff=0.2)
        self.play(FadeIn(note), run_time=0.4)
        self.wait(2.2)


# ================================================================== E2 (v2): a turning radius takes in the spectrum
class E2_Sweep(Scene):
    """x_t -> its 2D spectrum. A radius turns once; the swept part leaves the disc (a shrinking fan is left) and the line
    holds the running ring mean of what it swept. After the turn the line is one column; it moves onto the spectrogram.
    Then noise -> image: one turn per step, the spectrogram fills in sync. Climber (cinematic 14), the same data as M2.

    v6c (Brian, 2026-12-06): this clip replaces M2_Spectrogram in main post 2, so it ends the way M2 does: the full
    spectrogram gets the "signal" and "noise" labels (bold white with a black outline, outlined()), then the spectral
    frontier (black line with a white edge, sw 4 as M2) and its label. The moving column marker is M2's black line with
    thin white edges (edged()) instead of yellow."""

    def construct(self):
        side = 3.3
        A, B, C = np.array([-5.0, 0.35, 0]), np.array([-1.15, 0.35, 0]), np.array([3.75, 0.35, 0])
        R = side / 2
        sp = Spec(RUN, C, 4.7, side, c=0.0)
        i0, NR, NA, NSEG = 37, NF // 2, 512, 64

        # polar samples of the 2D power map (radius 0.5..127.5, angle CCW from +x), for the running ring mean
        r = np.arange(NR) + 0.5
        th = (np.arange(NA) + 0.5) / NA * 2 * np.pi
        yy = np.clip(np.round(NF // 2 - r[:, None] * np.sin(th)[None]).astype(int), 0, NF - 1)
        xx = np.clip(np.round(NF // 2 + r[:, None] * np.cos(th)[None]).astype(int), 0, NF - 1)
        Ppol = np.nan_to_num(P2D)[yy, xx]
        cum = np.cumsum(Ppol, axis=1)
        seg_r = np.linspace(0, NR, NSEG + 1)                 # the line is NSEG coloured pieces, centre -> edge

        def lsnr(i, P):
            with np.errstate(divide="ignore"):
                return np.log10(np.maximum((1 - SIGMA[i]) ** 2 * P / SIGMA[i] ** 2, 1e-12))

        def line_vals(i, a):
            """per piece: log SNR of the mean power over the angles swept so far (the full turn = the ring mean, LS)."""
            if a >= 2 * np.pi - 1e-6:
                v = LS[RUN][i]
                return np.array([v[int(np.clip(round((seg_r[j] + seg_r[j + 1]) / 2), 1, NR))] for j in range(NSEG)])
            n = max(1, int(a / (2 * np.pi) * NA))
            m = cum[:, n - 1] / n
            return np.array([lsnr(i, m[int(seg_r[j]):max(int(seg_r[j]) + 1, int(seg_r[j + 1]))].mean()) for j in range(NSEG)])

        def strip(i, a, start=None, end=None, sw=17):
            """the line: coloured pieces from start to end (default: from the disc centre along angle a)."""
            if start is None:
                start, end = B, B + R * np.array([np.cos(a), np.sin(a), 0])
            v = line_vals(i, a)
            d = end - start
            g = VGroup(Line(start - d * 0.01, end + d * 0.01, color=BLACK, stroke_width=sw + 5))
            for j in range(NSEG):                       # pieces overlap a little, so no gaps show between them
                g.add(Line(start + d * max(0, seg_r[j] - 0.6) / NR, start + d * min(NR, seg_r[j + 1] + 0.6) / NR,
                           color=hexof(v[j]), stroke_width=sw, cap_style=CapStyleType.BUTT))
            g.add(Line(start, end, color=OURS, stroke_width=1.5).shift(np.array([-d[1], d[0], 0]) / max(1e-6, np.linalg.norm(d)) * 0.07))
            return g

        # the disc, with the swept angles removed
        H = 2 * NF
        yy2, xx2 = np.mgrid[0:H, 0:H]
        ANG = np.mod(np.arctan2(-(yy2 - H / 2 + 0.5), xx2 - H / 2 + 0.5), 2 * np.pi)
        scache, xcache = {}, {}

        def sp2d(i):
            if i not in scache:
                scache[i] = map2d_pixels(i)
            return scache[i]

        def disc(i, a):
            px = sp2d(i)
            if a <= 0:
                return px
            px = px.copy()
            px[ANG < a, 3] = 0
            return px

        def xt_px(i):
            if i not in xcache:
                xcache[i] = to_rgba(load_px(xt_path(i), 540))
            return xcache[i]

        left = ImageMobject(xt_px(i0))
        left.height = side
        left.move_to(A)
        lab_a = tx("noisy image", 26).next_to(left, UP, buff=0.22)
        u = ValueTracker(i0)
        kk = lambda: int(min(N - 1, np.floor(u.get_value())))                                        # noqa: E731
        ang = lambda: 2 * np.pi * (u.get_value() - np.floor(u.get_value())) if u.get_value() < N else 2 * np.pi  # noqa: E731
        stp = always_redraw(lambda: tx(f"step {kk() + 1} of {N}", 22, AMB).next_to(left, DOWN, buff=0.2))
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        sp.set_pixels(only=(i0, -1))
        lab_c = tx("spectrogram", 26).next_to(frame_c, UP, buff=0.22)
        ax = VGroup(tx("step →", 22, GREY_B).next_to(frame_c, DOWN, buff=0.15),
                    tx("frequency →", 22, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.15))
        self.add(left, lab_a, stp, frame_c, sp.im, lab_c, ax)
        self.wait(0.8)

        # ---- x_t becomes its 2D spectrum
        m2 = ImageMobject(sp2d(i0))
        m2.height = side
        m2.move_to(B)
        ghost = ImageMobject(xt_px(i0))
        ghost.height = side
        ghost.move_to(A)
        self.play(ghost.animate.move_to(B), run_time=0.7)
        self.play(FadeOut(ghost), FadeIn(m2), run_time=0.6)
        lab_b = tx("its spectrum", 26).next_to(m2, UP, buff=0.22)
        sub_b = tx("centre: coarse · edge: fine", 20, GREY_B).next_to(m2, DOWN, buff=0.2)
        self.add(lab_b, sub_b)
        self.wait(0.6)

        # ---- one turn: the radius takes in every ring as it goes
        rim = Circle(radius=R, color="#3A3A3A", stroke_width=1.5).move_to(B)
        m2.add_updater(lambda m, dt: setattr(m, "pixel_array", disc(kk(), ang())))
        ln = always_redraw(lambda: strip(kk(), max(1e-3, ang())))
        note = tx("the line keeps the average of each ring", 22, OURS).next_to(sub_b, DOWN, buff=0.15)
        self.add(rim, ln)
        self.bring_to_front(ln)
        self.play(u.animate.set_value(i0 + 0.9999), FadeIn(note), run_time=3.6, rate_func=linear)
        m2.clear_updaters()
        ln.clear_updaters()
        m2.pixel_array = disc(i0, 2 * np.pi)
        self.remove(ln)
        full = strip(i0, 2 * np.pi)                              # the ring means, pointing right
        self.add(full)
        self.wait(0.4)

        # ---- the line becomes this step's column
        x = sp.P(i0 + 0.5, 0)[0]
        target = strip(i0, 2 * np.pi, start=np.array([x, sp.bottom, 0]), end=np.array([x, sp.top, 0]), sw=sp.w / N * 72)
        self.play(Transform(full, target), FadeOut(note), run_time=1.4)
        sp.set_pixels(only=(i0, NF // 2))
        self.remove(full)
        lab_col = tx(f"column {i0 + 1}", 22, OURS).next_to([x, sp.top - 0.35, 0], LEFT, buff=0.15)
        self.add(lab_col)
        self.wait(1.0)
        self.remove(lab_col)

        # ---- v3: the spectrum leaves; the image and the spectrogram grow to fill the frame
        S2 = 4.9
        W2 = S2 * sp.w / sp.h
        A2 = np.array([-6.55 + S2 / 2, -0.15, 0])
        C2 = np.array([A2[0] + S2 / 2 + 1.05 + W2 / 2, -0.15, 0])
        self.play(*[FadeOut(m) for m in (m2, lab_b, sub_b, rim, lab_c, ax)], FadeOut(stp), FadeOut(lab_a), run_time=0.5)
        k_ = sp.h
        self.play(left.animate.set_height(S2).move_to(A2),
                  Group(sp.im, frame_c).animate.scale(S2 / k_).move_to(C2), run_time=1.0)
        sp.center, sp.w, sp.h = C2.copy(), W2, S2
        lab_a = tx("noisy image", 30).next_to(left, UP, buff=0.22)
        stp = always_redraw(lambda: tx(f"step {kk() + 1} of {N}", 24, AMB).next_to(left, DOWN, buff=0.2))
        lab_c = tx("spectrogram", 30).next_to(frame_c, UP, buff=0.22)
        ax = VGroup(tx("step →", 24, GREY_B).next_to(frame_c, DOWN, buff=0.15),
                    tx("frequency →", 24, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.15))
        u.set_value(0)
        left.pixel_array = xt_px(0)
        sp.set_pixels(only=(0, -1))
        self.play(FadeIn(lab_a), FadeIn(lab_c), FadeIn(ax), FadeIn(stp), run_time=0.4)

        # ---- noise to image, the spectrogram fills in sync
        left.add_updater(lambda m, dt: setattr(m, "pixel_array", xt_px(kk())))
        sp.im.add_updater(lambda m, dt: sp.set_pixels(upto=kk() - 1) if kk() > 0 else sp.set_pixels(only=(0, -1)))
        PADC = 0.07                                        # v6c: M2's marker, just outside the column so the column shows
        colm = always_redraw(lambda: edged(Rectangle(width=sp.w / N + 2 * PADC, height=sp.h + 2 * PADC)
                                           .move_to([sp.P(kk() + 0.5, 0)[0], sp.center[1], 0]), 3.5, 1.5))
        self.add(colm)
        self.play(u.animate.set_value(N - 1e-4), run_time=6.0, rate_func=linear)
        for m in (left, sp.im):
            m.clear_updaters()
        self.remove(colm)
        sp.set_pixels(upto=N - 1)

        # ---- the clean image and the frontier
        fin = ImageMobject(to_rgba(load_px(FULLPNG, 720)))
        fin.height = S2
        fin.move_to(A2)
        lab_f = tx("final image", 30).move_to(lab_a)
        self.play(FadeIn(fin), FadeOut(lab_a), FadeIn(lab_f), FadeOut(stp), run_time=0.6)
        # v6c: signal and noise, as M2
        f41 = float(FRONT[RUN][41])
        sig = outlined("signal", 32).move_to(sp.P(44.0, min(14.0, 0.45 * f41)))
        sig.shift(LEFT * max(0.0, sig.get_right()[0] - (sp.right - 0.15)))      # keep it inside the frame
        noi = outlined("noise", 34).move_to(sp.P(12, 96))
        self.play(FadeIn(sig), FadeIn(noi), run_time=0.5)
        self.wait(0.9)
        fr = sp.frontier(sw=4)
        kf = int(next(i for i in range(N) if FRONT[RUN][i] >= 40))
        tip = sp.P(kf, 40)
        fl = tx("spectral frontier", 28, WHITE, bold=True)
        fl.add_background_rectangle(color=BLACK, opacity=0.7, buff=0.06)
        fl.move_to(tip + LEFT * (fl.width / 2 + 0.7) + UP * 0.8)
        fl.shift(RIGHT * max(0.0, sp.left + 0.1 - fl.get_left()[0]))
        fa = Arrow(fl.get_right() + RIGHT * 0.02, tip, buff=0.06, stroke_width=3, color=WHITE, tip_length=0.15,
                   max_tip_length_to_length_ratio=0.3)
        fa_bg = fa.copy().set_stroke(BLACK, width=7).set_fill(BLACK)        # dark outline: the tip sits on the white band
        fa = VGroup(fa_bg, fa)
        self.play(Create(fr), FadeIn(fl), FadeIn(fa), run_time=1.0)
        self.wait(2.2)


# ================================================================== E11 (v6): more tokens, more gains
from x_clips_v6 import _flop_fit          # noqa: E402  (a leading underscore is not in "import *")
RESD = os.path.join(SOC, "data", "res")
RES_LAB = {"1k": ("1K", "1024 × 1024"), "2k": ("2K", "2048 × 2048"), "4k": ("4K", "4096 × 4096")}
WALK_I = 8                                   # the tomato bassist (cinematic_v2 #8)


class E11_Resolution(Scene):
    """The same prompt at 1K, then 2K, then 4K. Each time ours' x_t grows to scale inside the same square from noise, and
    two bars race on one wall clock (full res and ours, measured total_s). The speedup over full res is larger at each
    resolution. At 4K the model runs past the size it was trained at. Then six other prompts, each with its three
    speedups."""

    GROW_S, REST_S = 3.2, 1.3

    def construct(self):
        meta = json.load(open(os.path.join(RESD, "meta.json")))
        fl = _flop_fit()
        S, IC = 5.2, np.array([-3.35, -0.25, 0])
        BX, BW, BH = 0.55, 5.6, 0.2
        old = None
        hist = []
        for r in ("1k", "2k", "4k"):
            R = meta["res"][r]
            w = R["walk"][str(WALK_I)]
            nfull = R["full"]
            sides = np.asarray(w["sides"], int)
            d = fl(sides).astype(float)
            d *= w["wall_s"] / d.sum()
            ends = w["text_s"] + np.cumsum(d)
            fr = [to_rgba(load_px(os.path.join(RESD, f"{r}_{WALK_I}", f"xt_{k:02d}.jpg"), 512)) for k in range(N)]
            fin = to_rgba(load_px(os.path.join(RESD, f"{r}_{WALK_I}", "final.jpg"), 512))
            T = ValueTracker(0.0)

            def state(t, ends=ends, fr=fr, fin=fin, sides=sides, tot=w["total_s"]):
                k = int(np.searchsorted(ends, t, side="right"))
                if k < N:
                    return fr[k], sides[k], k
                f = float(np.clip((t - ends[-1]) / max(1e-3, tot - ends[-1]), 0, 1))
                return ((1 - f) * fr[N - 1].astype(float) + f * fin.astype(float)).astype(np.uint8), sides[-1], N
            im = ImageMobject(fr[0])
            im.height = S * sides[0] / nfull
            im.move_to(IC)

            def upd(m, dt, state=state, nfull=nfull):
                a, n, _ = state(T.get_value())
                m.pixel_array = a
                m.height = S * n / nfull
                m.move_to(IC)
            im.add_updater(upd)
            big, px = RES_LAB[r]
            head = VGroup(tx(big, 56, WHITE, bold=True), tx(px, 22, GREY_B)).arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
            head.move_to([BX + BW / 2, 2.85, 0])
            note = tx("past the size the model was trained at", 24, "#FF8A65") if r == "4k" else tx(" ", 24)
            note.next_to(head, DOWN, buff=0.22)

            def bar(y, total, col_, name, T=T, done_col=None):
                back = RoundedRectangle(width=BW, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                        fill_opacity=1).move_to([BX + BW / 2, y, 0])

                def fill():
                    f = float(np.clip(T.get_value() / total, 0, 1))
                    ww = max(1e-3, BW * f)
                    return RoundedRectangle(width=ww, height=BH, corner_radius=min(BH / 2, ww / 2), stroke_width=0,
                                            fill_color=col_, fill_opacity=1).move_to([BX + ww / 2, y, 0])

                def lab():
                    t = T.get_value()
                    done = t >= total
                    a = tx(name, 24, col_ if col_ != FULL_C else WHITE).move_to([BX, y + 0.36, 0], aligned_edge=LEFT)
                    b = tx(f"{min(t, total):.0f} s" if total > 60 else f"{min(t, total):.1f} s", 24 if done else 22,
                           col_ if done else WHITE, bold=done).move_to([BX + BW, y + 0.36, 0], aligned_edge=RIGHT)
                    return VGroup(a, b)
                return VGroup(back, always_redraw(fill), always_redraw(lab))
            bf = bar(0.75, w["full_s"], FULL_C, "full resolution")
            bo = bar(-0.55, w["total_s"], OURS, "Spectral Tracing (ours)")
            new = Group(im, head, note, bf, bo)
            if old is None:
                self.add(new)
            else:
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
                self.play(FadeIn(cover), run_time=0.3)
                self.remove(*old.get_family())
                self.add(new)
                self.bring_to_front(cover)
                self.play(FadeOut(cover), run_time=0.3)
                self.remove(cover)
            self.wait(0.5)
            self.play(T.animate.set_value(w["total_s"]), run_time=self.GROW_S, rate_func=linear)
            self.play(T.animate.set_value(w["full_s"]), run_time=self.REST_S, rate_func=linear)
            im.clear_updaters()
            spd = w["full_s"] / w["total_s"]
            sp_ = tx(f"{spd:.1f}× faster", 54, SPD_C, bold=True).move_to([BX + BW / 2, -1.85, 0])
            self.play(FadeIn(sp_, scale=1.2), run_time=0.4)
            hist.append((big, spd))
            row = VGroup(*[tx(f"{b_} {v:.1f}×", 24, SPD_C if j == len(hist) - 1 else GREY_B, bold=j == len(hist) - 1)
                           for j, (b_, v) in enumerate(hist)]).arrange(RIGHT, buff=0.45).move_to([BX + BW / 2, -2.75, 0])
            self.add(row)
            self.wait(1.0)
            for m in new:
                m.clear_updaters() if hasattr(m, "clear_updaters") else None
            old = Group(new, sp_, row)

        # ending: other prompts, each with its 1K / 2K / 4K speedups
        cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0, fill_color=BLACK, fill_opacity=1)
        self.play(FadeIn(cover), run_time=0.3)
        self.remove(*old.get_family())
        avg = "   ·   ".join(f"{RES_LAB[r][0]} {meta['res'][r]['mean']:.2f}×" for r in ("1k", "2k", "4k"))
        head = VGroup(tx("more pixels, more gain", 40, WHITE, bold=True), tx(f"on average:   {avg}", 24, SPD_C)) \
            .arrange(DOWN, buff=0.15).move_to([0, 3.2, 0])
        cells = Group()
        XS, YS, TS = (-4.4, 0.0, 4.4), (0.85, -2.25), 1.9
        HB = 1.5
        vmax = max(meta["res"]["4k"]["spd"][str(i)] for i in meta["grid"])
        for j, i in enumerate(meta["grid"]):
            c = np.array([XS[j % 3], YS[j // 3], 0])
            th = ImageMobject(to_rgba(load_px(os.path.join(RESD, "thumb", f"{i}.jpg"), 384)))
            th.height = TS
            th.move_to(c + LEFT * 1.05)
            bars = VGroup()
            for q, r in enumerate(("1k", "2k", "4k")):
                v = meta["res"][r]["spd"][str(i)]
                h = HB * v / vmax
                x = c[0] + 0.45 + q * 0.62
                y0 = c[1] - TS / 2
                bars.add(Rectangle(width=0.42, height=h, stroke_width=0, fill_color=SPD_C, fill_opacity=0.45 + 0.27 * q)
                         .move_to([x, y0 + h / 2, 0]),
                         tx(RES_LAB[r][0], 18, GREY_B).move_to([x, y0 - 0.2, 0]),
                         tx(f"{v:.1f}×", 18, WHITE).move_to([x, y0 + h + 0.18, 0]))
            cells.add(Group(th, bars))
        self.add(head, cells)
        self.bring_to_front(cover)
        self.play(FadeOut(cover), run_time=0.3)
        self.remove(cover)
        self.wait(3.2)
