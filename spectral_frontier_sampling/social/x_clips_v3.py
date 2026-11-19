"""Spectral Tracing X launch clips (thread M), v3 (2026-11-13).

v3 changes from v2:
- M2: "spectral frontier" label sits inside the noise area with an arrow (it overlapped "noise" and the axis label);
  the left label switches to "final image" when the image is clean.
- M4: the keep / grow verdict moved under the plot and "edge of n²" to the bottom of the plot (both overlapped the dots
  and the panel title); taller y range so more measured rings show.
- M8: more space between the speedup and "on average".
 Storyboard: social/clips_storyboard.md (post text: x_posts.md).

v2 changes from v1:
- M1: the clock plays at 2.5x real time until ours is done, then at 15x, so ours' growing latent is visible (v1: 7x
  throughout, ours grew in under 1 s of video). The clock on screen stays the real wall clock.
- M2: the "step 38" label sits left of its column (it overlapped the axis label); "signal" and "spectral frontier"
  labels no longer collide; the end keeps three panels: each new image shows its own spectrum (final step).
- New: M3_Waste, M4_Trace, M5_Results, M7_Stacks, M8_Video. M6 is 4 still images (no clip).

Black 3b1b style, no captions, no provenance text: only layout labels, counts and earned numbers.
Helpers, data and colors come from ../animation_sfs_v15.py (paper spectrogram logic: log10 SNR, RdBu_r centred at delta).

    ./render_clips.sh l x_clips_v2.py [Scene ...]     (480p15 check)
    ./render_clips.sh h x_clips_v2.py [Scene ...]     (1080p60 final, copied to clips/ with faststart)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from animation_sfs_v15 import *          # noqa: E402,F401,F403  (style, Spec, data)

SOC = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.splitext(os.path.basename(__file__))[0]
config.text_dir = os.path.join(SOC, "media", "texts", str(os.getpid()))
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

WD = "/home/bchao/bulk/wd"
PREV = f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews"      # x_t per step, both arms, prompt 14
FINAL = f"{WD}/figure_prompts/cinematic/4klsdb/2k"                           # final 2048² images
TOK = lambda n: (n // 2) ** 2                                                  # noqa: E731  image tokens (2x2 patches)
NOISE_C = "#6BAED6"                                                            # noise floor (light RdBu blue)
RED = "#FF5252"


def cost(n):
    """per-step cost relative to full res: the paper's FLOP model F(n) = aT + bT², T = (n/2)² + 512 (data/sfs_v3.npz)."""
    return float(np.interp(n / 2, AX_F, AX_Y))


def load_px(p, px=720, w=None):
    from PIL import Image
    im = Image.open(p).convert("RGB")
    size = (px, px) if w is None else (w, round(w * im.height / im.width))
    return np.asarray(im.resize(size, Image.LANCZOS), np.uint8)


def to_rgba(a):
    out = np.empty(a.shape[:2] + (4,), np.uint8)
    out[..., :3] = a
    out[..., 3] = 255
    return out


def pic(p, h, px=900):
    m = ImageMobject(to_rgba(load_px(p, px)))
    m.height = h
    return m


def badge(s, size=24, color=SPD_C):
    t = tx(s, size, color, bold=True)
    box = RoundedRectangle(width=t.width + 0.22, height=t.height + 0.16, corner_radius=0.08, stroke_width=0,
                           fill_color=BLACK, fill_opacity=0.72).move_to(t)
    return VGroup(box, t)


def on_corner(b, im, corner=UL, buff=0.1):
    return b.move_to(im.get_corner(corner) - corner * (np.array([b.width, b.height, 0]) / 2 + buff))


# ------------------------------------------------------------------ 2D SNR map for any image (M2)
def spec2d(path, P):
    """2D power of an image (256², grey), rescaled per ring so the ring average equals the latent P(omega)."""
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L").resize((NF, NF), Image.LANCZOS), float) / 255.0
    g -= g.mean()
    g *= np.outer(np.hanning(NF), np.hanning(NF))
    F = np.fft.fftshift(np.fft.fft2(g, norm="ortho"))
    pw = np.abs(F) ** 2
    pp = np.pad(pw, 2, mode="wrap")
    pw = sum(pp[2 + dy:2 + dy + NF, 2 + dx:2 + dx + NF] for dy in range(-2, 3) for dx in range(-2, 3)) / 25.0
    fy = np.arange(-NF // 2, NF // 2)
    r = np.round(np.sqrt(fy[None, :] ** 2 + fy[:, None] ** 2)).astype(int)
    keep = r <= NF // 2
    cnt = np.bincount(r[keep], minlength=NF // 2 + 1)
    mean = np.bincount(r[keep], weights=pw[keep], minlength=NF // 2 + 1) / np.maximum(cnt, 1)
    out = np.full(pw.shape, np.nan)
    out[keep] = pw[keep] / np.maximum(mean[r[keep]], 1e-30) * P[r[keep]]
    out[r == 0] = P[0]
    return out, keep


def map_px(p2d, keep, i):
    with np.errstate(divide="ignore", invalid="ignore"):
        l2 = np.log10(np.maximum((1 - SIGMA[i]) ** 2 * np.nan_to_num(p2d) / SIGMA[i] ** 2, 1e-12))
    a = snr_rgb(l2)
    a[~keep] = 0.0
    return rgba(np.repeat(np.repeat(a, 2, axis=0), 2, axis=1))


# ------------------------------------------------------------------ race clock (M1)
TIME = {a: json.load(open(f"{FINAL}/{a}/14.json")) for a in ("fullres", "cont_mode")}


class Arm:
    """one sampler run of prompt 14: x_t frames per step, grid side per step, a clock from the measured total time.
    Per-step durations follow the FLOP model, scaled so their sum equals the measured denoising wall time; the text
    encoder runs before step 1 and the VAE decode after step 50 (both measured)."""

    def __init__(self, arm, sides):
        t = TIME[arm]
        self.sides = np.asarray(sides, int)
        d = np.array([cost(n) for n in self.sides])
        d *= t["wall_s"] / d.sum()
        self.ends = t["text_s"] + np.cumsum(d)
        self.total = t["total_s"]
        d_ = f"{PREV}/{arm}/14"
        files = {int(f[3:5]): f for f in os.listdir(d_) if f.startswith("xt_")}
        self.fr = [to_rgba(load_px(os.path.join(d_, files[i]))) for i in range(N)]
        self.fin = to_rgba(load_px(f"{FINAL}/{arm}/14.png"))

    def done(self, T):
        return int(np.searchsorted(self.ends, T, side="right"))

    def state(self, T):
        k = self.done(T)
        if k < N:
            return self.fr[k], self.sides[k], k
        f = float(np.clip((T - self.ends[-1]) / max(1e-3, self.total - self.ends[-1]), 0, 1))
        a = (1 - f) * self.fr[N - 1].astype(float) + f * self.fin.astype(float)
        return a.astype(np.uint8), self.sides[-1], N


# ================================================================== M1 race
class M1_Race(Scene):
    """Full res (left) vs ours (right) on one wall clock. Ours is drawn to scale: its latent grows inside the full frame."""
    SLOW, FAST = 2.5, 15.0

    def construct(self):
        full = Arm("fullres", np.full(N, 256))
        ours = Arm("cont_mode", Z["ours_14"])
        S, Y = 4.6, 0.72
        XL, XR = -3.4, 3.4
        T = ValueTracker(0.0)

        def panel(arm, x, scale):
            m = ImageMobject(arm.fin)
            m.height = S
            m.move_to([x, Y, 0])

            def upd(mob, dt):
                a, n, _ = arm.state(T.get_value())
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
                _, n, _ = arm.state(T.get_value())
                return tx(f"{TOK(n):,} of {TOK(256):,} tokens", 24, AMB).move_to([x, Y - S / 2 - 0.32, 0])
            return always_redraw(f)

        BW, BH, BY = S, 0.2, -2.45

        def bar(arm, x, c):
            back = RoundedRectangle(width=BW, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                    fill_opacity=1).move_to([x, BY, 0])

            def fill():
                w = max(1e-3, BW * arm.done(T.get_value()) / N)
                return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0, fill_color=c,
                                        fill_opacity=1).move_to([x - BW / 2 + w / 2, BY, 0])

            def lab():
                t = T.get_value()
                fin = t >= arm.total
                left = tx(f"step {arm.done(t)} / {N}", 22, GREY_B).move_to([x - BW / 2, BY - 0.42, 0], aligned_edge=LEFT)
                tt = tx((f"done · {arm.total:.1f} s" if fin else f"{min(t, arm.total):.1f} s"), 24,
                        c if fin else WHITE, bold=fin).move_to([x + BW / 2, BY - 0.42, 0], aligned_edge=RIGHT)
                return VGroup(left, tt)
            return back, always_redraw(fill), always_redraw(lab)

        bf = bar(full, XL, FULL_C)
        bo = bar(ours, XR, OURS)
        # poster frame: both final images, then rewind to noise and race
        self.add(imf, imo, la, lb)
        self.wait(1.0)
        uf(imf, 0)
        uo(imo, 0)
        self.play(FadeIn(frame), run_time=0.4)
        self.add(count(full, XL), count(ours, XR), *bf, *bo)
        self.wait(0.6)
        imf.add_updater(uf)
        imo.add_updater(uo)
        self.play(T.animate.set_value(ours.total), run_time=ours.total / self.SLOW, rate_func=linear)
        self.play(T.animate.set_value(full.total), run_time=(full.total - ours.total) / self.FAST, rate_func=linear)
        self.wait(0.4)
        self.add(tx(f"{full.total / ours.total:.1f}× faster", 40, SPD_C, bold=True).move_to([XR, -3.45, 0]))
        self.wait(2.6)


# ================================================================== M2 spectrogram
class M2_Spectrogram(Scene):
    """x_t -> its 2D spectrum (SNR per frequency) -> one ring average = one column; then x_T -> x_0 fills the spectrogram
    column by column, the frontier is drawn, and two other images show their own spectrum and frontier."""

    def construct(self):
        A, B, C = np.array([-5.0, 0.4, 0]), np.array([-1.3, 0.4, 0]), np.array([3.35, 0.4, 0])
        side = 3.2
        k = ValueTracker(37)                               # step k = 38: a half-noisy x_t (poster frame)
        fin = ValueTracker(0)
        i0 = 37
        left = frames_player(side, A, k, fin=fin)
        lab_a = tx("noisy image", 26).next_to(left, UP, buff=0.22)
        sl = always_redraw(lambda: (tx("step 50 of 50", 22, AMB).set_opacity(0) if fin.get_value() > 0.5 else
                                    tx(f"step {int(round(k.get_value())) + 1} of 50", 22, AMB)).next_to(left, DOWN, buff=0.2))
        sp = Spec(RUN, C, 4.2, side, c=0.0)
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        sp.set_pixels(only=(i0, -1))
        lab_c = tx("spectrogram", 26).next_to(frame_c, UP, buff=0.22)
        ax = VGroup(tx("step →", 22, GREY_B).next_to(frame_c, DOWN, buff=0.15),
                    tx("frequency →", 22, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.15))
        self.add(left, lab_a, sl, frame_c, sp.im, lab_c, ax)
        self.wait(1.0)

        # ---- the image becomes its spectrum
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
        lab_col = tx(f"step {i0 + 1}", 22, OURS).next_to(cell, LEFT, buff=0.12)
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
        self.remove(lab_a)
        lab_a = tx("final image", 26).move_to(lab_a)
        self.add(lab_a)
        f41 = float(FRONT[RUN][41])
        sig = tx("signal", 24, WHITE, bold=True).move_to(sp.P(44.0, min(14.0, 0.45 * f41)))
        noi = tx("noise", 26, WHITE, bold=True).move_to(sp.P(12, 96))
        self.add(sig, noi)
        self.wait(0.8)

        # ---- the frontier
        fr = sp.frontier(sw=4)
        self.play(Create(fr), run_time=1.0)
        kf = int(next(i for i in range(N) if FRONT[RUN][i] >= 40))
        tip = sp.P(kf, 40)
        fl = tx("spectral frontier", 24, WHITE, bold=True)
        fl.move_to(tip + LEFT * (fl.width / 2 + 0.45) + UP * 0.55)
        fl.shift(RIGHT * max(0.0, sp.left + 0.12 - fl.get_left()[0]))
        fl.add_background_rectangle(color=BLACK, opacity=0.7, buff=0.08)
        fa = Arrow(fl.get_right() + RIGHT * 0.02, tip, buff=0.06, stroke_width=3, color=WHITE, tip_length=0.15,
                   max_tip_length_to_length_ratio=0.3)
        self.add(fl, fa)
        self.wait(1.4)

        # ---- every image has its own frontier
        self.play(FadeOut(fl), FadeOut(fa), FadeOut(sig), FadeOut(noi), run_time=0.4)
        left.clear_updaters()
        self.remove(sl)
        for idx, word in ((LO, "smooth"), (HI, "detailed")):
            path = os.path.join(IMGD, f"ours_{idx}.jpg")
            th = img(path, side).move_to(A)
            p2d, keep = spec2d(path, P_of(idx))
            m3 = ImageMobject(map_px(p2d, keep, N - 1))
            m3.height = side
            m3.move_to(B)
            wl = tx(word, 22, AMB).next_to(th, DOWN, buff=0.2)
            sp.set_pixels(idx=idx)
            olds = [m for m in (left, m2) if m in self.mobjects]
            self.play(*[FadeOut(m) for m in olds], FadeIn(th), FadeIn(m3), Transform(fr, sp.frontier(idx, sw=4)),
                      *([FadeOut(self.wl)] if hasattr(self, "wl") else []), run_time=0.8)
            self.add(wl)
            self.wl = wl
            left, m2 = th, m3
            self.wait(1.4)
        self.wait(0.4)


# ================================================================== M3 waste
TC_RUN = [0, 7, 15, 22, 28, 33, 38, 43, 47, 49]          # TeaCache (thresh 0.3312): the 10 steps it runs, same on all prompts


def stretch(steps, ceils):
    """a schedule on its own step axis (steps per stage), stretched over the 50 steps by share (paper Fig. 2b)."""
    b = np.round(np.cumsum(steps) / sum(steps) * N).astype(int)
    out, s = np.zeros(N), 0
    for e, c in zip(b, ceils):
        out[s:e] = c
        s = e
    return out


SCHED = [   # (name, ceiling ring per step = latent side / 2), paper Fig. 2b (fig2_pipeline_v8.py) + TeaCache
    ("full resolution", FULL_CEIL),
    ("TeaCache", np.array([NF / 2 if i in TC_RUN else 0.0 for i in range(N)])),
    ("Bottleneck Sampling", stretch((4, 12, 4), (64, 32, 64)) * 2),
    ("RALU", stretch((5, 6, 7), (64, 64 * np.sqrt(1.9), 128))),
    ("SPEED", ceil_of(np.where(np.arange(N) < 36, 128, 256))),
    ("Spectral Tracing (ours)", ours_ceil(RUN)),
]


def waste(ceil, front):
    yc, yf = yfrac(ceil, 1.0), yfrac(np.minimum(front, ceil), 1.0)
    return float((yc - yf).sum() / max(1e-9, yc.sum()))


class M3_Waste(Scene):
    """Nyquist: a latent of side n holds frequencies up to n/2, so the height of the spectrogram is a token count and,
    re-spaced, compute per step. Then each method's latent size per step over the same spectrogram, the compute it
    spends above the frontier hatched."""

    def construct(self):
        sp = Spec(RUN, [-1.75, 0.15, 0], 7.4, 4.9, c=0.0)
        fr = sp.frontier(sw=4)
        th = ValueTracker(0.0)
        frame = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)

        def yticks():
            c = th.get_value()
            g = VGroup()
            for f in (32, 64, 128):
                p = sp.P(0, f, c)
                lab = f"{TOK(2 * f):,}" if c > 0.5 else str(f)
                g.add(Line(p, p + LEFT * 0.1, stroke_width=1.5, color=GREY_B), tx(lab, 20, GREY_B).next_to(p + LEFT * 0.1, LEFT, buff=0.08))
            ttl = "tokens = compute per step" if c > 0.5 else "frequency"
            g.add(tx(ttl, 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.95))
            return g
        yt = always_redraw(yticks)
        xl = tx("step →", 22, GREY_B).next_to(frame, DOWN, buff=0.15)
        self.add(sp.im, frame, fr, yt, xl)
        RX = 4.55

        # ---- Nyquist: side n holds frequencies up to n/2
        w = ValueTracker(16)
        line = always_redraw(lambda: Line(sp.P(0, w.get_value(), th.get_value()), sp.P(N, w.get_value(), th.get_value()),
                                          color=OURS, stroke_width=4))

        def ny():
            n = 2 * int(round(w.get_value()))
            s = 0.5 + 1.3 * n / 256
            sq = Square(s, stroke_color=OURS, stroke_width=2.5, fill_color=OURS, fill_opacity=0.12).move_to([RX, 1.75, 0])
            t1 = tx(f"{n}×{n} latent", 28, AMB).move_to([RX, 0.55, 0])
            t2 = tx(f"holds frequencies up to {n // 2}", 22).move_to([RX, 0.08, 0])
            t3 = tx(f"{TOK(n):,} tokens", 28, AMB, bold=True).move_to([RX, -0.45, 0])
            return VGroup(sq, t1, t2, t3)
        nyg = always_redraw(ny)
        self.add(line, nyg)
        self.wait(0.6)
        self.play(w.animate.set_value(128), run_time=2.2, rate_func=smooth)
        self.wait(0.5)

        # ---- height = compute: rows re-space so that area = cost
        def upd(m, dt):
            sp.set_pixels(c=th.get_value())
            m.become(sp.frontier(c=th.get_value(), sw=4))
        fr.add_updater(upd)
        self.play(th.animate.set_value(1.0), w.animate.set_value(32), run_time=1.6)
        fr.clear_updaters()
        sp.c = 1.0
        hint = tx("height = compute at that step", 24, WHITE).move_to([RX, -1.25, 0])
        self.add(hint)
        self.play(w.animate.set_value(128), run_time=1.2)
        self.wait(1.0)
        line.clear_updaters()
        nyg.clear_updaters()
        self.play(FadeOut(line), FadeOut(nyg), FadeOut(hint), run_time=0.4)

        # ---- each method: its latent per step, the compute above the frontier hatched
        cur = None
        self.add(key(["waste=compute spent on noise"], 20).move_to([RX, -2.55, 0]))
        for name, ceil in SCHED:
            is_ours = "ours" in name
            col_ = OURS if is_ours else WHITE
            st = sp.stairs(ceil, col_, 5, halo=BLACK)
            ht = sp.hatch(FRONT[RUN], ceil)
            pct = waste(ceil, FRONT[RUN])
            lab = VGroup(tx(name, 30, col_, bold=True),
                         tx(f"{pct * 100:.0f}%", 56, AMB, bold=True),
                         tx("of its compute is noise", 22, GREY_B)).arrange(DOWN, buff=0.18).move_to([RX, 0.6, 0])
            new = Group(ht, st, lab)
            if cur is None:
                self.play(FadeIn(ht), Create(st), FadeIn(lab), run_time=0.8)
            else:
                self.play(FadeOut(cur), FadeIn(ht), Create(st), FadeIn(lab), run_time=0.7)
            self.add(fr)
            self.bring_to_front(st)
            cur = new
            self.wait(1.9 if is_ours else 1.3)
        self.wait(1.0)


# ================================================================== M4 trace
M4 = {s["i"]: s for s in json.load(open(os.path.join(SOC, "data", "m4_states.json"))) if "err" not in s}


class M4_Trace(Scene):
    """At every step: the clean estimate x̂0 on its current latent; its resolved low rings, the online estimate out to
    the latent's edge, and the noise floor (paper Fig. 3 logic, real values of the climber run); keep or grow; the
    traced schedule on the spectrogram."""

    def construct(self):
        oc = ours_ceil(RUN)
        sides = Z["ours_14"]
        IA, side = np.array([-5.15, 0.35, 0]), 2.9
        PC, PW, PH = np.array([-0.55, 0.35, 0]), 4.3, 3.0
        sp = Spec(RUN, [4.75, 0.35, 0], 3.3, 2.9, c=0.0)
        i_ = ValueTracker(0)
        cur = lambda: int(round(i_.get_value()))   # noqa: E731

        # left: x̂0 at its latent size
        frame = DashedVMobject(Square(side, stroke_color=GREY_B, stroke_width=1.5).move_to(IA), num_dashes=48,
                               dashed_ratio=0.5).set_stroke(opacity=0.6)
        cache = {}

        def x0(i):
            if i not in cache:
                cache[i] = to_rgba(load_px(xhat(RUN, i), 512))
            return cache[i]
        im = ImageMobject(x0(0))
        im.height = side * sides[0] / 256
        im.move_to(IA)

        def uim(m, dt):
            i = cur()
            m.pixel_array = x0(i)
            m.height = side * sides[i] / 256
            m.move_to(IA)
        im.add_updater(uim)
        la = tx("clean estimate", 26).next_to(frame, UP, buff=0.22)
        cnt = always_redraw(lambda: VGroup(tx(f"{sides[cur()]}² latent", 24, AMB),
                                           tx(f"{TOK(int(sides[cur()])):,} of {TOK(256):,} tokens", 20, AMB))
                            .arrange(DOWN, buff=0.08).next_to(frame, DOWN, buff=0.18))

        # middle: keep or grow?
        o = PC - np.array([PW / 2, PH / 2, 0])
        X0, X1 = np.log10(1.8), np.log10(175)
        Y0, Y1 = -2.0, 4.5
        VERD = PC + DOWN * (PH / 2 + 0.85)

        def P2(w, y):
            return o + np.array([(np.log10(w) - X0) / (X1 - X0) * PW, (np.clip(y, Y0, Y1) - Y0) / (Y1 - Y0) * PH, 0])
        base = VGroup(Line(o, o + RIGHT * PW, stroke_width=2, color=GREY_B), Line(o, o + UP * PH, stroke_width=2, color=GREY_B),
                      Rectangle(width=PW, height=(0 - Y0) / (Y1 - Y0) * PH, stroke_width=0, fill_color=NOISE_C,
                                fill_opacity=0.13).move_to(o + np.array([PW / 2, (0 - Y0) / (Y1 - Y0) * PH / 2, 0])),
                      Line(P2(1.8, 0), P2(175, 0), color=NOISE_C, stroke_width=3),
                      tx("noise floor", 20, NOISE_C).next_to(P2(4, 0), DOWN, buff=0.08),
                      tx("frequency →", 22, GREY_B).next_to(o + RIGHT * PW / 2, DOWN, buff=0.15),
                      tx("power →", 22, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.15))
        lb = tx("keep or grow?", 26).move_to([PC[0], la.get_center()[1], 0])

        def plot():
            i = cur()
            g = VGroup()
            s = M4.get(i)
            if s is None:
                if i < min(M4):
                    g.add(tx("low frequencies\nstill noisy", 22, GREY_B).move_to(P2(13, 2.4)))
                    g.add(tx("wait", 32, GREY_B, bold=True).move_to(VERD))
                else:                                   # step 45: grows to the full latent (cap), no test after
                    g.add(tx(f"grow → {sides[min(i + 1, N - 1)]}²", 32, OURS, bold=True).move_to(VERD))
                return g
            fl, wc, n, n2 = s["floor"], s["wc"], s["n"], s["n2"]
            grow = n2 > n
            for w, y in zip(s["used"], s["mapped"]):
                if y - fl < Y1:
                    g.add(Dot(P2(w, y - fl), radius=0.055, color=WHITE))
            tt, ln = np.array(s["tt"]), np.array(s["line"]) - fl
            stop = n2 // 2 if grow else wc
            k = tt <= stop
            pts = [P2(a, b) for a, b in zip(tt[k], ln[k])]
            if len(pts) > 1:
                g.add(DashedVMobject(VMobject(stroke_color=OURS, stroke_width=3.5).set_points_as_corners(pts),
                                     num_dashes=max(4, len(pts) // 2), dashed_ratio=0.6))
            g.add(DashedLine(P2(wc, Y0), P2(wc, Y1), color=GREY_B, stroke_width=1.5, dash_length=0.06),
                  tx(f"edge of {n}²", 18, GREY_B).next_to(P2(wc, Y0) + UP * 0.2, LEFT, buff=0.08))
            yP = s["P"] - fl
            if grow:
                g.add(Dot(P2(wc, yP), radius=0.09, color=OURS),
                      DashedLine(P2(n2 // 2, Y0), P2(n2 // 2, Y1), color=OURS, stroke_width=1.5, dash_length=0.06),
                      tx(f"grow → {n2}²", 32, OURS, bold=True).move_to(VERD))
            else:
                g.add(Circle(radius=0.09, color=OURS, stroke_width=3).move_to(P2(wc, yP)),
                      tx("keep", 32, GREY_B, bold=True).move_to(VERD))
            return g
        pl = always_redraw(plot)

        # right: the traced schedule
        fr = sp.frontier(sw=2)
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        lc = tx("traced latent size", 26).move_to([sp.center[0], la.get_center()[1], 0])
        stl = always_redraw(lambda: sp.stairs(oc, OURS, 4, upto=cur() + 1, halo=BLACK))
        colm = always_redraw(lambda: Rectangle(width=sp.w / N, height=sp.h, stroke_color=WHITE, stroke_width=1.5)
                             .move_to(sp.P(cur() + 0.5, NF / 4)))
        stp = always_redraw(lambda: tx(f"step {cur() + 1} / {N}", 22, GREY_B).next_to(frame_c, DOWN, buff=0.18))
        self.add(frame, im, la, cnt, base, lb, pl, sp.im, frame_c, fr, lc, stl, colm, stp)
        self.wait(0.8)
        first = min(M4)
        self.play(i_.animate.set_value(first), run_time=1.4, rate_func=linear)
        self.wait(0.4)
        for i in range(first, N - 1):
            grow = sides[i + 1] > sides[i]
            self.wait(0.75 if grow else 0.2)
            i_.set_value(i + 1)
        self.wait(0.6)
        self.remove(colm)
        self.wait(1.4)


# ================================================================== M5 results
FP = f"{WD}/figure_prompts"
FIG4 = [   # paper Fig. 4, 2K rows: (full res, TeaCache, Bottleneck, RALU, SPEED-2 time-matched, ours)
    [f"{FP}/cinematic_v2/4klsdb/2k/fullres/10"] + [f"{FP}/baselines/cinematic_v2/2k/{a}/10" for a in
                                                     ("teacache", "bottleneck", "ralu", "speed2_d1600")]
    + [f"{FP}/cinematic_v2/4klsdb/2k/cont_mode_floor/10"],
    [f"{FP}/hpsv3/4klsdb/2k/fullres/11"] + [f"{FP}/baselines/hpsv3_picks/2k/{a}/11" for a in
                                              ("teacache", "bottleneck", "ralu", "speed2_d1600")]
    + [f"{FP}/hpsv3/4klsdb/2k/cont_mode_floor/11"],
]
COLS = ["full resolution", "TeaCache", "Bottleneck", "RALU", "SPEED", "Spectral Tracing (ours)"]
NOTES = {(1, 3): "two leopards"}


class M5_Results(Scene):
    """Same prompt and noise, time-matched baselines vs ours (speedup vs full res on each cell), two prompts."""

    def construct(self):
        S = 2.75
        XS, YS = (-3.3, 0.0, 3.3), (1.6, -1.9)
        pos = [np.array([XS[j % 3], YS[j // 3], 0]) for j in range(6)]
        for j, nm in enumerate(COLS):
            self.add(tx(nm, 24, OURS if j == 5 else WHITE, bold=(j == 5)).move_to(pos[j] + UP * (S / 2 + 0.22)))
        cur = None
        for r, row in enumerate(FIG4):
            tf = json.load(open(row[0] + ".json"))["total_s"]
            g = Group()
            for j, p in enumerate(row):
                m = pic(p + ".png", S).move_to(pos[j])
                cell = Group(m)
                if j > 0:
                    sp_ = tf / json.load(open(p + ".json"))["total_s"]
                    cell.add(on_corner(badge(f"{sp_:.1f}×", 24, OURS if j == 5 else SPD_C), m, UL))
                if (r, j) in NOTES:
                    cell.add(on_corner(badge(NOTES[(r, j)], 22, RED), m, DOWN))
                g.add(cell)
            if cur is None:
                self.add(*[c[0] for c in g])
                self.wait(0.6)
                self.play(LaggedStart(*[FadeIn(Group(*c[1:])) for c in g if len(c) > 1], lag_ratio=0.15), run_time=1.0)
            else:
                self.play(LaggedStart(*[FadeOut(c) for c in cur], lag_ratio=0.08), run_time=0.6)
                self.play(LaggedStart(*[FadeIn(c) for c in g], lag_ratio=0.12), run_time=1.0)
            cur = g
            self.wait(3.0)


# ================================================================== M7 stacks
FIG7 = [   # paper Fig. 7: (column, alone, + ours, paper mean speedup of + ours over the method alone)
    ("4-step distilled", f"{WD}/klein_distilled_cont/rhoda_atv2/aesthetic_train_v2/2k/fullres/9096.png",
     f"{WD}/klein_distilled_cont/rhoda_atv2/aesthetic_train_v2/2k/cont_mode/9096.png", 2.5),
    ("TeaCache", f"{WD}/teacache_cont/rhoda_test/aesthetic_train_v2/2k/fullres_tc100/86285.png",
     f"{WD}/teacache_cont/rhoda_test/aesthetic_train_v2/2k/cont_mode_floor_tc100/86285.png", 2.8),
    ("SpargeAttn", f"{WD}/sparge_cont/fig7_2k/aesthetic_train_v2/2k/fullres_sp30/11224.png",
     f"{WD}/sparge_cont/fig7_2k/aesthetic_train_v2/2k/cont_mode_floor_spfull30/11224.png", 4.0),
]


class M7_Stacks(Scene):
    """Each accelerator alone (top) and with Spectral Tracing on top (bottom); speedup over the method alone."""

    def construct(self):
        S = 2.6
        XS, YT, YB = (-2.4, 0.95, 4.3), 1.75, -1.35
        self.add(tx("alone", 26, WHITE).move_to([-5.45, YT, 0]),
                 VGroup(tx("+ Spectral", 26, OURS), tx("Tracing", 26, OURS)).arrange(DOWN, buff=0.08).move_to([-5.45, YB, 0]))
        for x, (nm, _, _, _) in zip(XS, FIG7):
            self.add(tx(nm, 26, WHITE, bold=True).move_to([x, YT + S / 2 + 0.3, 0]))
        tops = [pic(a, S).move_to([x, YT, 0]) for x, (_, a, _, _) in zip(XS, FIG7)]
        bots = [pic(b, S).move_to([x, YB, 0]) for x, (_, _, b, _) in zip(XS, FIG7)]
        self.add(*tops)
        self.wait(0.8)
        for x, t, b, (_, _, _, s) in zip(XS, tops, bots, FIG7):
            arr = Arrow([x, YT - S / 2 - 0.02, 0], [x, YB + S / 2 + 0.02, 0], buff=0.0, stroke_width=3, color=GREY_B,
                        max_tip_length_to_length_ratio=0.5, tip_length=0.12)
            self.play(FadeIn(b, shift=DOWN * 0.15), GrowArrow(arr), run_time=0.6)
            self.add(tx(f"{s:.1f}× faster", 30, SPD_C, bold=True).next_to(b, DOWN, buff=0.15))
            self.wait(1.0)
        self.add(tx("than the method alone, on average", 20, DIM).move_to([XS[1], -3.68, 0]))
        self.wait(2.5)


# ================================================================== M8 video
VID = [   # paper Fig. 6 clips: (frames dir full, ours, fps, paper mean speedup (Table 3))
    ("wan_full", "wan_ours", 24, 1.46),
    ("sf_full", "sf_ours", 16, 1.42),
]


class M8_Video(Scene):
    """Video results: full res (left) vs ours (right), same prompt and seed, played in sync."""

    def construct(self):
        W_ = 6.6
        XL, XR, Y = -3.45, 3.45, 0.35
        self.add(tx("full resolution", 28).move_to([XL, Y + 2.35, 0]),
                 tx("Spectral Tracing (ours)", 28, OURS).move_to([XR, Y + 2.35, 0]))
        cur = None
        for a, b, fps, s in VID:
            fa = [os.path.join(SOC, "data", "video", a, f) for f in sorted(os.listdir(os.path.join(SOC, "data", "video", a)))]
            fb = [os.path.join(SOC, "data", "video", b, f) for f in sorted(os.listdir(os.path.join(SOC, "data", "video", b)))]
            from PIL import Image
            A_ = [to_rgba(np.asarray(Image.open(f).convert("RGB"))) for f in fa]
            B_ = [to_rgba(np.asarray(Image.open(f).convert("RGB"))) for f in fb]
            n = min(len(A_), len(B_))
            t = ValueTracker(0)
            ma, mb = ImageMobject(A_[0]), ImageMobject(B_[0])
            for m, x in ((ma, XL), (mb, XR)):
                m.width = W_
                m.move_to([x, Y, 0])
            ma.add_updater(lambda m, dt, A_=A_, t=t, n=n: setattr(m, "pixel_array", A_[min(n - 1, int(t.get_value()))]))
            mb.add_updater(lambda m, dt, B_=B_, t=t, n=n: setattr(m, "pixel_array", B_[min(n - 1, int(t.get_value()))]))
            lab = VGroup(tx(f"{s:.2f}× faster", 36, SPD_C, bold=True), tx("on average", 20, DIM)).arrange(DOWN, buff=0.2)
            lab.next_to(mb, DOWN, buff=0.3)
            if cur is None:
                self.add(ma, mb)
                self.wait(0.3)
            else:
                self.play(FadeOut(cur), FadeIn(ma), FadeIn(mb), run_time=0.5)
            self.add(lab)
            self.play(t.animate.set_value(n - 1), run_time=(n - 1) / fps, rate_func=linear)
            self.wait(0.6)
            cur = Group(ma, mb, lab)
        self.wait(0.8)
