"""Spectral Tracing explainer clips, v3 (2026-11-19).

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


def _stretch(steps, ceils):
    """a schedule on its own step axis (steps per stage), stretched over the 50 steps by share (paper Fig. 2b)."""
    b = np.round(np.cumsum(steps) / sum(steps) * N).astype(int)
    out, s = np.zeros(N), 0
    for e, c in zip(b, ceils):
        out[s:e] = c
        s = e
    return out


RULES = [   # (name, rule, ceiling ring per step), paper Fig. 2b schedules (fig2_pipeline_v8.py), as x_clips_v5 SCHED
    ("SPEED", ["128² → 256²: one 2× jump,", "at the same step for every image"], ceil_of(np.where(np.arange(N) < 36, 128, 256))),
    ("Bottleneck Sampling", ["256² → 128² → 256²: 2× jumps,", "stage lengths set by hand"], _stretch((4, 12, 4), (64, 32, 64)) * 2),
    ("RALU", ["128² → 177² → 256²,", "stage lengths set by hand"], _stretch((5, 6, 7), (64, 64 * np.sqrt(1.9), 128))),
]


class E7_Heuristic(Scene):
    """Fixed rules grow in 2x jumps at set steps, the same for every image, and spend compute on noise above the
    frontier (paper grey hatch). Ours grows by a few tokens whenever the frontier reaches the latent's edge."""

    def construct(self):
        sp = Spec(RUN, [-1.75, 0.15, 0], 7.4, 4.9, c=1.0)
        fr = sp.frontier(sw=4)
        frame = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        yt = VGroup()
        for f in (32, 64, 128):
            p = sp.P(0, f)
            yt.add(Line(p, p + LEFT * 0.1, stroke_width=1.5, color=GREY_B), tx(f"{TOK(2 * f):,}", 20, GREY_B).next_to(p + LEFT * 0.1, LEFT, buff=0.08))
        yt.add(tx("tokens = compute per step", 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.95))
        xl = tx("step →", 22, GREY_B).next_to(frame, DOWN, buff=0.15)
        RX = 4.55
        head = tx("fixed rules", 36, WHITE, bold=True).move_to([RX, 2.75, 0])
        self.add(sp.im, frame, fr, yt, xl, key(["frontier"], 20).move_to([RX, -2.95, 0]))
        self.play(FadeIn(head), run_time=0.5)

        def ht_of(ceil):
            m = ImageMobject(waste_pixels(FRONT[RUN], ceil, 1.0, N))
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.stretch_to_fit_width(sp.w)
            m.stretch_to_fit_height(sp.h)
            return m.move_to(sp.center)

        def jumps(ceil, col_):
            g = VGroup()
            for k in range(1, N):
                if ceil[k] > ceil[k - 1] * 1.3 or ceil[k] < ceil[k - 1] / 1.3:
                    r = ceil[k] / ceil[k - 1]
                    t = f"×{r * r:.0f}" if r > 1 else f"÷{1 / (r * r):.0f}"
                    g.add(badge(t + " tokens", 18, col_).next_to(sp.P(k, max(ceil[k], ceil[k - 1])), UP, buff=0.08))
            return g
        cur = None
        for name, rule, ceil in RULES:
            st = sp.stairs(ceil, WHITE, 5, halo=BLACK)
            ht = ht_of(ceil)
            pct = waste(ceil, FRONT[RUN])
            lab = VGroup(tx(name, 30, WHITE, bold=True), *[tx(r, 20, GREY_B) for r in rule],
                         tx(f"{pct * 100:.0f}%", 54, AMB, bold=True), tx("of its compute is noise", 22, GREY_B)) \
                .arrange(DOWN, buff=0.12).move_to([RX, 0.45, 0])
            lab[-2].shift(DOWN * 0.15)
            lab[-1].shift(DOWN * 0.15)
            jm = jumps(ceil, WHITE)
            new = Group(ht, st, lab, jm)
            if cur is None:
                self.play(FadeIn(ht), Create(st), FadeIn(lab), run_time=0.9)
            else:
                self.play(FadeOut(cur), FadeIn(ht), Create(st), FadeIn(lab), run_time=0.8)
            self.add(fr)
            self.bring_to_front(st)
            self.play(FadeIn(jm), run_time=0.4)
            cur = new
            self.wait(1.9)

        # ours
        oc = ours_ceil(RUN)
        st = sp.stairs(oc, OURS, 5, halo=BLACK)
        ht = ht_of(oc)
        pct = waste(oc, FRONT[RUN])
        head2 = tx("traced", 36, OURS, bold=True).move_to(head)
        lab = VGroup(tx("Spectral Tracing (ours)", 30, OURS, bold=True),
                     tx("grows a few tokens whenever", 20, GREY_B), tx("the frontier reaches the latent's edge", 20, GREY_B),
                     tx(f"{pct * 100:.0f}%", 54, AMB, bold=True), tx("of its compute is noise", 22, GREY_B)) \
            .arrange(DOWN, buff=0.12).move_to([RX, 0.45, 0])
        lab[-2].shift(DOWN * 0.15)
        lab[-1].shift(DOWN * 0.15)
        self.play(FadeOut(cur), FadeOut(head), run_time=0.5)
        self.play(FadeIn(head2), FadeIn(ht), Create(st), FadeIn(lab), run_time=1.0)
        self.add(fr)
        self.bring_to_front(st)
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
            ims = {a: Image.open(os.path.join(T4, f"{m['idx']}_{a}.jpg")) for a in ("fullres", "ours")}
            z = ValueTracker(0.0)

            def view(a, m=m, ims=ims, z=z):
                x0, y0, s = m["win"][a]
                t = smooth(float(np.clip(z.get_value(), 0, 1)))
                L, T_, W = (1 - t) * 0 + t * x0, (1 - t) * 0 + t * y0, (1 - t) * 4096 + t * s
                box = [L / 2, T_ / 2, (L + W) / 2, (T_ + W) / 2]                 # the cache is 2048 px
                return to_rgba(np.asarray(ims[a].resize((self.PX, self.PX), Image.LANCZOS, box=box), np.uint8))
            pans = Group()
            for a, x in zip(("fullres", "ours"), XS):
                im = ImageMobject(view(a))
                im.height = S
                im.move_to([x, Y0, 0])
                im.add_updater(lambda mob, dt, a=a, x=x: (setattr(mob, "pixel_array", view(a)), mob.set_height(S), mob.move_to([x, Y0, 0])))
                pans.add(im)
            ask = VGroup(tx("the prompt asks for", 24, GREY_B), tx(f"“{m['target']}”", 34, WHITE, bold=True)) \
                .arrange(RIGHT, buff=0.25).move_to([0, 3.35, 0])
            labs = VGroup(tx(f"full resolution · {m['total_s']['fullres']:.0f} s", 26).move_to([XS[0], Y0 - S / 2 - 0.32, 0]),
                          tx(f"Spectral Tracing (ours) · {m['total_s']['ours']:.0f} s", 26, OURS).move_to([XS[1], Y0 - S / 2 - 0.32, 0]))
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
DIST = os.path.join(SOC, "data", "dist")
PICK_LO, PICK_HI = 113710, 227303         # a bee-eater on a branch (smooth), a harbour town (detailed); Brian's ask: one each


def _dist():
    meta = {int(k): v for k, v in json.load(open(os.path.join(DIST, "meta.json"))).items()}
    z = np.load(os.path.join(DIST, "all.npz"))
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    return meta, z, pos


class E4_Power(MovingCameraScene):
    """1000 random prompts of the main 2K benchmark (4KLSDB), each thumbnail stacked by its band power (the paper's
    ranking: mean ln P over rings 32..128). Smooth images on the left, detailed on the right, the average in the middle.
    The camera zooms into both tails; then one smooth and one detailed image with their own time and first grow."""

    def construct(self):
        meta, z, pos = _dist()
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
        cap = tx(f"{len(ids):,} random prompts at 2048²", 26, GREY_B).to_edge(UP, buff=0.35)
        self.play(FadeIn(axis), FadeIn(avg), FadeIn(cap), run_time=0.7)
        self.wait(1.0)

        # zoom into the smooth tail, then the detailed tail
        fr = self.camera.frame
        q = np.quantile(b, [0.05, 0.95])
        tl = [k for k in range(len(ids)) if b[k] <= q[0]]
        th = [k for k in range(len(ids)) if b[k] >= q[1]]
        tt_ = np.array([meta[i]["total_s"] for i in ids])
        t_lo, t_hi = float(tt_[tl].mean()), float(tt_[th].mean())          # ours, mean over the shown tail

        def tail_box(ks):
            pts = np.array([slot[k] for k in ks])
            return pts[:, 0].min() - s / 2, pts[:, 0].max() + s / 2, pts[:, 1].max() + s / 2
        for ks, col_, word, tt in ((tl, "#80DEEA", "smoothest 5%", t_lo), (th, "#FF8A65", "most detailed 5%", t_hi)):
            x0, x1, ytop = tail_box(ks)
            W = max(x1 - x0 + 1.2, 3.4)
            c = np.array([(x0 + x1) / 2, Y0 + 0.8, 0])
            note = VGroup(tx(word, 13, col_, bold=True), tx(f"ours: {tt:.1f} s on average", 11, WHITE)).arrange(DOWN, buff=0.05)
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

        # one smooth and one detailed image, big
        dim = Rectangle(width=16, height=9, fill_color=BLACK, fill_opacity=0.72, stroke_width=0)
        self.play(FadeIn(dim), FadeOut(cap), run_time=0.4)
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
                         tx(f"first grows at step {int(z['first_grow'][k2])} · {float(z['total_s'][k2]):.1f} s", 24, WHITE)) \
                .arrange(DOWN, buff=0.12).next_to(big, DOWN, buff=0.22)
            self.play(FadeIn(lab), run_time=0.3)
        self.wait(2.6)


# ================================================================== E10: every image its own schedule
C_LO, C_HI = "#80DEEA", "#FF8A65"


class E10_Schedules(Scene):
    """One image after another (smooth to detailed), each drawn with its own traced schedule (latent side per step);
    then the schedules of all 1000 images at once, coloured by band power, against SPEED's one fixed schedule."""

    def construct(self):
        meta, z, pos = _dist()
        ids = sorted(meta, key=lambda i: meta[i]["band"])
        b = np.array([meta[i]["band"] for i in ids])
        colof = lambda v: interpolate_color(ManimColor(C_LO), ManimColor(C_HI), float(np.searchsorted(b, v) / (len(b) - 1)))  # noqa: E731  by rank
        IM = np.array([-4.55, 0.35, 0])
        o, PW, PH = np.array([-1.6, -2.45, 0]), 7.6, 5.0

        def P(k, n):
            return o + np.array([k / N * PW, (n - 64) / (256 - 64) * PH, 0])

        def stairs(sides, col_, sw, op=1.0):
            pts = []
            for k in range(N):
                a_, b_ = P(k, sides[k]), P(k + 1, sides[k])
                if pts:
                    pts.append(a_)
                pts += [a_, b_]
            return VMobject(stroke_color=col_, stroke_width=sw, stroke_opacity=op).set_points_as_corners(pts)
        axes = VGroup(Line(o, o + RIGHT * PW, color=GREY_B, stroke_width=2), Line(o, o + UP * PH, color=GREY_B, stroke_width=2),
                      tx("step →", 22, GREY_B).next_to(o + RIGHT * PW / 2, DOWN, buff=0.15),
                      tx("latent side", 22, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.55))
        for n in (64, 128, 192, 256):
            axes.add(tx(f"{n}²", 18, GREY_B).next_to(P(0, n), LEFT, buff=0.1))
        self.add(axes)

        # one image after another, each leaves its schedule behind
        picks = [ids[int(q * (len(ids) - 1))] for q in (0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.88, 0.98)]
        cur, trail = None, VGroup()
        self.add(trail)
        for j, i in enumerate(picks):
            k2 = pos[i]
            sides = z["sides"][k2]
            im = ImageMobject(to_rgba(load_px(os.path.join(DIST, "thumb", f"{i}.jpg"), 192)))
            im.height = 3.4
            im.move_to(IM)
            col_ = colof(meta[i]["band"])
            frame_ = SurroundingRectangle(im, buff=0, color=col_, stroke_width=4)
            lab = tx(f"first grows at step {int(z['first_grow'][k2])}", 22, WHITE).next_to(im, DOWN, buff=0.2)
            st = stairs(sides, OURS, 5)
            new = Group(im, frame_, lab)
            if cur is None:
                self.play(FadeIn(new), Create(st), run_time=0.9)
            else:
                self.play(FadeOut(cur[0]), FadeIn(new), cur[1].animate.set_stroke(color=cur[2], width=2.5, opacity=0.8),
                          Create(st), run_time=0.7)
                trail.add(cur[1])
            self.wait(0.5)
            cur = (new, st, col_)
        self.play(FadeOut(cur[0]), cur[1].animate.set_stroke(color=cur[2], width=2.5, opacity=0.8), run_time=0.5)
        trail.add(cur[1])

        # all 1000 at once
        cloud = VGroup(*[stairs(z["sides"][pos[i]], colof(meta[i]["band"]), 1.2, 0.35) for i in ids])
        key_ = VGroup(tx(f"{len(ids):,} images,", 30, WHITE, bold=True), tx(f"{len(ids):,} schedules", 30, OURS, bold=True)) \
            .arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([-4.55, 1.3, 0])
        grad = VGroup(*[Rectangle(width=0.08, height=0.14, stroke_width=0, fill_opacity=1,
                                  fill_color=interpolate_color(ManimColor(C_LO), ManimColor(C_HI), q)) for q in np.linspace(0, 1, 20)]).arrange(RIGHT, buff=0)
        bar = VGroup(tx("smooth", 20, C_LO), grad, tx("detailed", 20, C_HI)).arrange(RIGHT, buff=0.12).move_to([-4.6, 0.25, 0])
        self.play(FadeOut(trail), FadeIn(cloud, lag_ratio=0.001), FadeIn(key_), FadeIn(bar), run_time=2.0)
        self.wait(1.2)
        sp_ = DashedVMobject(stairs(np.where(np.arange(N) < 36, 128, 256), WHITE, 4), num_dashes=50, dashed_ratio=0.6)
        sk = VGroup(DashedLine(LEFT * 0.25, RIGHT * 0.25, color=WHITE, stroke_width=4, dash_length=0.08),
                    tx("SPEED: one schedule for all", 22, WHITE)).arrange(RIGHT, buff=0.14).move_to([-4.75, -0.6, 0])
        self.play(Create(sp_), FadeIn(sk), run_time=1.0)
        self.wait(2.4)




# ================================================================== E2 (v2): a turning radius takes in the spectrum
class E2_Sweep(Scene):
    """x_t -> its 2D spectrum. A radius turns once; the swept part leaves the disc (a shrinking fan is left) and the line
    holds the running ring mean of what it swept. After the turn the line is one column; it moves onto the spectrogram.
    Then noise -> image: one turn per step, the spectrogram fills in sync. Climber (cinematic 14), the same data as M2."""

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
        colm = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=OURS, stroke_width=2.5)
                             .move_to([sp.P(kk() + 0.5, 0)[0], sp.center[1], 0]))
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
        fr = sp.frontier(sw=3)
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
