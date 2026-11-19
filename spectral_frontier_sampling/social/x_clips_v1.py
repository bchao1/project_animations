"""Spectral Tracing X launch clips (thread M), v1 (2026-11-13). Storyboard: social/x_posts.md + social/clips_storyboard.md.

Black 3b1b style, no captions, no provenance text: only layout labels, counts and earned numbers.
Helpers, data and colors come from ../animation_sfs_v15.py (paper spectrogram logic: log10 SNR, RdBu_r centred at delta).

    cd social && ./render_clips.sh l [Scene ...]     (480p15 check)
    cd social && ./render_clips.sh h [Scene ...]     (1080p60 final, copied to social/clips/)

Scenes: M1_Race, M2_Spectrogram (more follow in later versions).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from animation_sfs_v15 import *          # noqa: E402,F401,F403  (style, Spec, data)
from animation_sfs_v15 import _spec2d    # noqa: E402,F401

SOC = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.splitext(os.path.basename(__file__))[0]
config.text_dir = os.path.join(SOC, "media", "texts", str(os.getpid()))
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

WD = "/home/bchao/bulk/wd"
PREV = f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews"      # x_t per step, both arms, prompt 14
FINAL = f"{WD}/figure_prompts/cinematic/4klsdb/2k"                           # final 2048² images
TIME = {a: json.load(open(f"{FINAL}/{a}/14.json")) for a in ("fullres", "cont_mode")}
TOK = lambda n: (n // 2) ** 2                                                  # noqa: E731  image tokens (2x2 patches)


def cost(n):
    """per-step cost relative to full res: the paper's FLOP model F(n) = aT + bT², T = (n/2)² + 512 (data/sfs_v3.npz)."""
    return float(np.interp(n / 2, AX_F, AX_Y))


def load_px(p, px=720):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB").resize((px, px), Image.LANCZOS), np.uint8)


def to_rgba(a):
    out = np.empty(a.shape[:2] + (4,), np.uint8)
    out[..., :3] = a
    out[..., 3] = 255
    return out


class Arm:
    """one sampler run of prompt 14: x_t frames per step, grid side per step, a clock from the measured total time.
    Per-step durations follow the FLOP model, scaled so their sum equals the measured denoising wall time; the text
    encoder runs before step 1 and the VAE decode after step 50 (both measured)."""

    def __init__(self, arm, sides):
        t = TIME[arm]
        self.sides = np.asarray(sides, int)
        d = np.array([cost(n) for n in self.sides])
        d *= t["wall_s"] / d.sum()
        self.t0 = t["text_s"]
        self.ends = self.t0 + np.cumsum(d)                  # time step k (1-based) finished = ends[k-1]
        self.total = t["total_s"]
        d_ = f"{PREV}/{arm}/14"
        files = {int(f[3:5]): f for f in os.listdir(d_) if f.startswith("xt_")}
        self.fr = [to_rgba(load_px(os.path.join(d_, files[i]))) for i in range(N)]
        self.fin = to_rgba(load_px(f"{FINAL}/{arm}/14.png"))

    def done(self, T):
        return int(np.searchsorted(self.ends, T, side="right"))

    def state(self, T):
        """(rgba frame, grid side of the shown state, steps done, crossfade to final 0..1)"""
        k = self.done(T)
        if k < N:
            return self.fr[k], self.sides[k], k, 0.0
        f = float(np.clip((T - self.ends[-1]) / max(1e-3, self.total - self.ends[-1]), 0, 1))
        a = (1 - f) * self.fr[N - 1].astype(float) + f * self.fin.astype(float)
        return a.astype(np.uint8), self.sides[-1], N, f


# ================================================================== M1 race
class M1_Race(Scene):
    """Full res (left) vs ours (right) on one wall clock. Ours is drawn to scale: its latent grows inside the full frame."""
    SPEEDUP = 7.0

    def construct(self):
        full = Arm("fullres", np.full(N, 256))
        ours = Arm("cont_mode", Z["ours_14"])
        S, Y = 4.6, 0.72
        XL, XR = -3.4, 3.4
        T = ValueTracker(0.0)

        def panel(arm, x, scale):
            m = ImageMobject(arm.fin)
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["linear"])
            m.height = S
            m.move_to([x, Y, 0])

            def upd(mob, dt):
                a, n, _, _ = arm.state(T.get_value())
                mob.pixel_array = a
                mob.height = S * (n / 256 if scale else 1)
                mob.move_to([x, Y, 0])
            return m, upd

        imf, uf = panel(full, XL, False)
        imo, uo = panel(ours, XR, True)
        frame = DashedVMobject(Square(S, stroke_color=GREY_B, stroke_width=1.5).move_to([XR, Y, 0]), num_dashes=64,
                               dashed_ratio=0.5).set_stroke(opacity=0.6)
        la = tx("full resolution", 28).move_to([XL, Y + S / 2 + 0.35, 0])
        lb = tx("Spectral Tracing (ours)", 28, OURS).move_to([XR, Y + S / 2 + 0.35, 0])

        def count(arm, x):
            def f():
                _, n, _, _ = arm.state(T.get_value())
                return tx(f"{TOK(n):,} of {TOK(256):,} tokens", 24, AMB).move_to([x, Y - S / 2 - 0.32, 0])
            return always_redraw(f)

        BW, BH, BY = S, 0.2, -2.45

        def bar(arm, x, c):
            back = RoundedRectangle(width=BW, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                    fill_opacity=1).move_to([x, BY, 0])

            def fill():
                k = arm.done(T.get_value())
                w = max(1e-3, BW * k / N)
                return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0, fill_color=c,
                                        fill_opacity=1).move_to([x - BW / 2 + w / 2, BY, 0])

            def lab():
                t = T.get_value()
                k = arm.done(t)
                fin = t >= arm.total
                left = tx(f"step {k} / {N}", 22, GREY_B).move_to([x - BW / 2, BY - 0.42, 0], aligned_edge=LEFT)
                tt = tx((f"done · {arm.total:.1f} s" if fin else f"{min(t, arm.total):.1f} s"), 24,
                        c if fin else WHITE, bold=fin).move_to([x + BW / 2, BY - 0.42, 0], aligned_edge=RIGHT)
                return VGroup(left, tt)
            return back, always_redraw(fill), always_redraw(lab)

        bf = bar(full, XL, FULL_C)
        bo = bar(ours, XR, OURS)

        # poster frame: both final images, then rewind to noise and race
        self.add(imf, imo, la, lb)
        self.wait(1.0)
        T.set_value(0.0)
        uf(imf, 0)
        uo(imo, 0)
        self.play(FadeIn(frame), run_time=0.4)
        cf, co = count(full, XL), count(ours, XR)
        self.add(cf, co, *bf, *bo)
        self.wait(0.6)
        imf.add_updater(uf)
        imo.add_updater(uo)
        self.play(T.animate.set_value(full.total), run_time=full.total / self.SPEEDUP, rate_func=linear)
        self.wait(0.4)
        sp = full.total / ours.total
        self.add(tx(f"{sp:.1f}× faster", 40, SPD_C, bold=True).move_to([XR, -3.45, 0]))
        self.wait(2.6)


# ================================================================== M2 spectrogram
class M2_Spectrogram(Scene):
    """x_t -> its 2D spectrum (SNR per frequency) -> one ring average = one column; then x_T -> x_0 fills the spectrogram
    column by column, the frontier is drawn, and two other images show their own frontiers."""

    def construct(self):
        A, B, C = np.array([-5.0, 0.4, 0]), np.array([-1.3, 0.4, 0]), np.array([3.35, 0.4, 0])
        side = 3.2
        k = ValueTracker(37)                               # step k = 38: a half-noisy x_t (poster frame)
        fin = ValueTracker(0)
        i0 = 37
        left = frames_player(side, A, k, fin=fin)
        lab_a = tx("noisy image", 26).next_to(left, UP, buff=0.22)
        sl = always_redraw(lambda: (tx("final image", 22, AMB) if fin.get_value() > 0.5 else
                                    tx(f"step {int(round(k.get_value())) + 1} of 50", 22, AMB)).next_to(left, DOWN, buff=0.2))
        sp = Spec(RUN, C, 4.2, side, c=0.0)
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        sp.set_pixels(only=(i0, -1))
        lab_c = tx("spectrogram", 26).next_to(frame_c, UP, buff=0.22)
        ax = VGroup(tx("step →", 22, GREY_B).next_to(frame_c, DOWN, buff=0.15),
                    tx("frequency →", 22, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.15))
        self.add(left, lab_a, sl, frame_c, sp.im, lab_c, ax)
        self.wait(1.0)

        # ---- the image becomes its spectrum: SNR of every 2D frequency at this step
        m2 = ImageMobject(map2d_pixels(i0))
        m2.height = side
        m2.move_to(B)
        ghost = ImageMobject(left.pixel_array.copy())
        ghost.height = side
        ghost.move_to(A)
        arr1 = Arrow(A + RIGHT * (side / 2 + 0.05), B + LEFT * (side / 2 + 0.05), buff=0.05, stroke_width=3, color=GREY_B,
                     max_tip_length_to_length_ratio=0.25)
        self.play(ghost.animate.move_to(B), run_time=0.8)
        self.play(FadeOut(ghost), FadeIn(m2), GrowArrow(arr1), run_time=0.7)
        lab_b = tx("its spectrum", 26).next_to(m2, UP, buff=0.22)
        sub_b = VGroup(tx("coarse", 20, GREY_B).move_to(B + DOWN * 0.0), tx("fine", 20, GREY_B))
        cen = tx("coarse", 20, WHITE).next_to(m2, DOWN, buff=0.2).shift(LEFT * 0.75)
        edg = tx("fine", 20, WHITE).next_to(m2, DOWN, buff=0.2).shift(RIGHT * 1.0)
        sub_b = tx("center: coarse · edge: fine", 20, GREY_B).next_to(m2, DOWN, buff=0.2)
        self.add(lab_b, sub_b)
        self.wait(0.6)

        # ---- one ring = one pixel of this step's column
        rad = ValueTracker(1.0)
        R = side / 2
        ring = always_redraw(lambda: Circle(radius=max(0.01, rad.get_value() / (NF / 2) * R), color=OURS,
                                            stroke_width=3).move_to(B))
        cell = always_redraw(lambda: Rectangle(width=sp.w / N, height=max(0.02, yfrac(rad.get_value(), 0) * sp.h),
                                               stroke_color=OURS, stroke_width=2.5)
                             .move_to(sp.P(i0 + 0.5, 0) + UP * yfrac(rad.get_value(), 0) * sp.h / 2))
        sp.im.add_updater(lambda m, dt: sp.set_pixels(only=(i0, rad.get_value())))
        self.add(ring, cell)
        self.play(rad.animate.set_value(NF / 2), run_time=2.6, rate_func=linear)
        sp.im.clear_updaters()
        ring.clear_updaters()
        cell.clear_updaters()
        self.remove(ring)
        lab_col = tx(f"step {i0 + 1}", 20, OURS).next_to(cell, DOWN, buff=0.1)
        self.add(lab_col)
        self.wait(0.8)
        self.remove(cell, lab_col)

        # ---- noise to image: every step adds its column
        k.set_value(0)
        m2.add_updater(lambda mob, dt: setattr(mob, "pixel_array", map2d_pixels(int(round(k.get_value())))))
        colm = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=OURS, stroke_width=2)
                             .move_to(sp.P(int(round(k.get_value())) + 0.5, NF / 4, 0.0)))
        sp.im.add_updater(lambda m, dt: sp.set_pixels(upto=int(round(k.get_value()))))
        self.add(colm)
        self.play(k.animate.set_value(N - 1), run_time=5.0, rate_func=linear)
        sp.im.clear_updaters()
        m2.clear_updaters()
        colm.clear_updaters()
        self.remove(colm)
        self.play(fin.animate.set_value(1), run_time=0.7)
        sig = tx("signal", 26, WHITE, bold=True).move_to(sp.P(38, 14))
        noi = tx("noise", 26, WHITE, bold=True).move_to(sp.P(12, 96))
        self.add(sig, noi)
        self.wait(0.8)

        # ---- the frontier: the edge between signal and noise
        fr = sp.frontier(sw=4)
        self.play(Create(fr), run_time=1.0)
        fl = tx("spectral frontier", 24, WHITE, bold=True)
        fl.add_background_rectangle(color=BLACK, opacity=0.7, buff=0.08)
        fl.move_to(sp.P(29, FRONT[RUN][29] + 22))
        self.add(fl)
        self.wait(1.4)

        # ---- every image has its own frontier
        self.play(FadeOut(m2), FadeOut(arr1), FadeOut(lab_b), FadeOut(sub_b), FadeOut(sl), FadeOut(fl), run_time=0.5)
        left.clear_updaters()
        lab_a2 = tx("final image", 26).move_to(lab_a)
        self.remove(lab_a)
        self.add(lab_a2)
        for idx in (LO, HI):
            th = img(os.path.join(IMGD, f"ours_{idx}.jpg"), side).move_to(A)
            sp.set_pixels(idx=idx)
            self.play(FadeOut(left), FadeIn(th), Transform(fr, sp.frontier(idx, sw=4)), run_time=0.8)
            left = th
            self.wait(1.3)
        self.wait(0.6)
