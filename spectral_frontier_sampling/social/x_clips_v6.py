"""Spectral Tracing X launch clips (thread M), v6 (2026-11-19), edited in place on 2026-12-05 ("v7" notes).

2026-12-05 edits (Brian's review of the v6 finals):
- M2: the ring on the 2D spectrum and the column marks on the spectrogram are black lines with thin white edges
  (yellow did not show on the colormap). "signal", "noise" and "step 38" are white with a black outline.
- M4: the black spectral-frontier line is removed from the right panel; only the traced latent size stays.
- M5: the 4K rows have no failure notes. Every image except ours has a red outline and a "broken generation" badge.

v6 changes from v5 (Brian's feedback on the v5 finals):
- M3: only full resolution, no baselines and no ours. The wasted compute (above the frontier) uses the paper's style:
  see-through grey (#8a8a8a, alpha 0.55) under black '/' hatching (fig1_teaser_v8 / fig2_pipeline_v12), filled left
  to right, with "wasted compute" written in the area. v5's black hatch on dark blue was hard to see.
- M4: the left panel shows the noisy x_t at its latent size (v5: the clean estimate); the right panel uses the
  compute-scaled frequency axis (as in M3 and paper Fig. 1).
- M8: the clip sets change through a dip to black, and every member of the old set is removed. In v5 the Wan2.2
  title, labels, speedup and videos were added one by one but only their parent group was removed, so they stayed
  behind the Self-Forcing clips from 5 to 6 s on.

v5 changes from v4 (Brian's feedback on the v4 finals):
- M4: the plot now uses the climber's true latent spectrum and the paper's noise floor (SNR = delta), the same data as
  the spectrogram. Rings appear one by one as they rise above the floor (from step 5), instead of all at once at
  step 17. The floor meets the power law at the spectral frontier. No "wait" phase.
- M5: 2K rows (paper Fig. 4 rows 1-2) and then 4K rows (rows 3-4), with a large resolution label.
- M8: both models named with their kind (bidirectional Wan2.2-TI2V-5B; autoregressive Self-Forcing, distilled from
  Wan2.1-T2V-1.3B); each section is centred vertically; row labels are corner badges; the speedup sits right under
  the videos.

v4 changes from v3 (Brian's feedback on the v3 finals):
v4 changes from v3 (Brian's feedback on the v3 finals):
- M4: the power law is fixed (one fit through the measured rings, extrapolated past the latent's edge); dots are added
  as rings get measured; the noise floor drops each step (absolute log power) and the latent grows where the floor
  meets the line. v3 drew everything relative to the floor, so the line moved up.
- M5: the paper's 4K rows (rocket, tin robot) instead of the 2K rows; the baselines' failures are circled (the
  "red smear" note sits above its circle so it does not cover it).
- M7: two images per method; white = speedup over full resolution, purple = speedup over the method alone; ends on
  the paper means.
- M8: model names on screen; Self-Forcing gets six clips (three pairs at a time) after the Wan2.2 pair.

v3 changes from v2:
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

    ./render_clips.sh l x_clips_v5.py [Scene ...]     (480p15 check)
    ./render_clips.sh h x_clips_v5.py [Scene ...]     (1080p60 final, copied to clips/ with faststart)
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

from sfs_paths import WD, WDREPO   # noqa: E402  (see ../sfs_paths.py)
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


def outlined(s, size=26, w=6):
    """v7: white bold text with a black outline behind the fill, readable on any colormap (Brian, M2 review)."""
    return tx(s, size, WHITE, bold=True).set_stroke(BLACK, w, background=True)


def edged(m, core=6, edge=2):
    """v7: a black marker line with thin white edges on both sides (yellow vanished on the RdBu map)."""
    return VGroup(m.copy().set_stroke(WHITE, core + 2 * edge).set_fill(opacity=0), m.set_stroke(BLACK, core).set_fill(opacity=0))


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
    """Full res (left) vs ours (right) on one wall clock. Ours is drawn to scale: its latent grows inside the full frame.

    v6c (Brian, 2026-12-06, review at 1.5 s): the right label is "Spectral Tracing", without "(ours)".
    """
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
        la = tx("full resolution", 28).move_to([XL, Y + S / 2 + 0.35, 0])
        lb = tx("Spectral Tracing", 28, OURS).move_to([XR, Y + S / 2 + 0.35, 0])     # v6c: no "(ours)"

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
        # v6: start from noise (no poster frame of the final images, no dashed frame)
        uf(imf, 0)
        uo(imo, 0)
        self.add(imf, imo, la, lb, count(full, XL), count(ours, XR), *bf, *bo)
        self.wait(0.8)
        imf.add_updater(uf)
        imo.add_updater(uo)
        self.play(T.animate.set_value(ours.total), run_time=ours.total / self.SLOW, rate_func=linear)
        self.play(T.animate.set_value(full.total), run_time=(full.total - ours.total) / self.FAST, rate_func=linear)
        self.wait(0.4)
        self.add(tx(f"{full.total / ours.total:.1f}× faster", 40, SPD_C, bold=True).move_to([XR, -3.45, 0]))
        self.wait(2.6)


# ================================================================== M1G gallery (v6, new): ours only, 12 images
# The cinematic samples of the paper and the supp that have per-step x_t previews (cache: precompute_m1g.py):
# 2K = cinematic 14 (paper Fig. 1) + cinematic_v2 8, 22, 31, 37, 52 (supp Fig. S6); 4K = cinematic_v2 1, 6, 8, 48, 52, 43
# (supp Fig. S7). Each image grows on its own schedule and finishes at its own measured total_s.
M1G = os.path.join(SOC, "data", "m1g")
M1G_SETS = [("2K", "2048 × 2048", ["c14", "s6c-8", "s6c-22", "s6c-31", "s6c-37", "s6c-52"], 256),
            ("4K", "4096 × 4096", ["s7c-1", "s7c-6", "s7c-8", "s7c-48", "s7c-52", "s7c-43"], 512)]
GROW_S, REST_S = 5.0, 2.0     # video seconds: until all latents are full size, then to the last finish


def _flop_fit():
    """per-step FLOPs F(n) = aT + bT², T = (n/2)² + 512, fit to the measured 64/128/256 grids (as supp_website_videos.py)."""
    F = json.load(open(f"{WDREPO}/experiments/klein_innovation_aesthetic4k/results/flops_per_step.json"))["per_step_flops"]
    T = np.array([(int(k) / 2) ** 2 + 512 for k in F])
    coef, *_ = np.linalg.lstsq(np.stack([T, T ** 2], 1), np.array(list(F.values()), float), rcond=None)
    return lambda n: coef[0] * ((np.asarray(n) / 2) ** 2 + 512) + coef[1] * ((np.asarray(n) / 2) ** 2 + 512) ** 2


class GArm(Arm):
    """one gallery sample: x_t per step at its grid, step times from the FLOP model scaled to the measured wall time."""

    def __init__(self, key, meta, fl):
        m = meta[key]
        self.sides = np.asarray(m["sides"], int)
        d = fl(self.sides).astype(float)
        d *= m["wall_s"] / d.sum()
        self.ends = m["text_s"] + np.cumsum(d)
        self.total = m["total_s"]
        self.fr = [to_rgba(load_px(f"{M1G}/{key}/xt_{i:02d}.jpg", 360)) for i in range(N)]
        self.fin = to_rgba(load_px(f"{M1G}/{key}/final.jpg", 360))


class M1G_Gallery(Scene):
    """Ours only, no full res: six 2K images, then six 4K images, each from noise on one wall clock. Each latent is drawn
    to scale and grows on its own schedule; each bar ends at that image's measured time."""

    def construct(self):
        meta = json.load(open(os.path.join(M1G, "meta.json")))
        fl = _flop_fit()
        S, XS, YS = 2.75, (-2.15, 1.45, 5.05), (1.95, -1.75)
        BH = 0.1
        old = None
        for res, px, keys, nfull in M1G_SETS:
            arms = [GArm(k, meta, fl) for k in keys]
            T = ValueTracker(0.0)
            g = Group()
            for j, arm in enumerate(arms):
                c = np.array([XS[j % 3], YS[j // 3], 0])
                im = ImageMobject(arm.fr[0])
                im.height = S * arm.sides[0] / nfull
                im.move_to(c)

                def upd(m, dt, arm=arm, c=c):
                    a, n, _ = arm.state(T.get_value())
                    m.pixel_array = a
                    m.height = S * n / nfull
                    m.move_to(c)
                im.add_updater(upd)
                by = c[1] - S / 2 - 0.2
                back = RoundedRectangle(width=S, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                        fill_opacity=1).move_to([c[0], by, 0])

                def fill(arm=arm, c=c, by=by):
                    w = max(1e-3, S * arm.done(T.get_value()) / N)
                    return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0,
                                            fill_color=OURS, fill_opacity=1).move_to([c[0] - S / 2 + w / 2, by, 0])

                def lab(arm=arm, c=c, by=by):
                    t = T.get_value()
                    _, n, _ = arm.state(t)
                    fin = t >= arm.total
                    a = tx(f"{n}²", 20, AMB).move_to([c[0] - S / 2, by - 0.26, 0], aligned_edge=LEFT)
                    b = tx(f"{min(t, arm.total):.1f} s", 22 if fin else 20, AMB if fin else WHITE,
                           bold=fin).move_to([c[0] + S / 2, by - 0.26, 0], aligned_edge=RIGHT)
                    return VGroup(a, b)
                g.add(im, back, always_redraw(fill), always_redraw(lab))
            head = VGroup(tx(res, 60, WHITE, bold=True), tx(px, 20, GREY_B)).arrange(DOWN, buff=0.15).move_to([-5.75, 0.1, 0])
            new = Group(head, g)
            if old is None:
                self.add(new)
            else:   # dip to black: the frame updaters reset each image's opacity, so the images cannot fade on their own
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
                self.play(FadeIn(cover), run_time=0.35)
                self.remove(*old.get_family())
                self.add(new)
                self.bring_to_front(cover)
                self.play(FadeOut(cover), run_time=0.35)
                self.remove(cover)
            self.wait(0.6)
            # two-speed clock (as M1): slow until every latent is at full size, then fast to the last finish
            t1 = max(a.ends[int(np.argmax(a.sides == nfull)) - 1] for a in arms)
            end = max(a.total for a in arms)
            self.play(T.animate.set_value(t1), run_time=GROW_S, rate_func=linear)
            self.play(T.animate.set_value(end), run_time=REST_S, rate_func=linear)
            self.wait(2.0)
            for m in g:
                m.clear_updaters()
            old = new
        self.wait(0.5)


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
        ring = always_redraw(lambda: edged(Circle(radius=max(0.01, rad.get_value() / (NF / 2) * R)).move_to(B)))
        PADC = 0.07                                        # the marker sits just outside the column, so the column shows
        cell = always_redraw(lambda: edged(Rectangle(width=sp.w / N + 2 * PADC,
                                                     height=max(0.02, yfrac(rad.get_value(), 0) * sp.h) + 2 * PADC)
                                           .move_to(sp.P(i0 + 0.5, 0) + UP * yfrac(rad.get_value(), 0) * sp.h / 2), 3.5, 1.5))
        sp.im.add_updater(lambda m, dt: sp.set_pixels(only=(i0, rad.get_value())))
        self.add(ring, cell)
        self.play(rad.animate.set_value(NF / 2), run_time=2.6, rate_func=linear)
        sp.im.clear_updaters()
        ring.clear_updaters()
        cell.clear_updaters()
        self.remove(ring)
        lab_col = outlined(f"step {i0 + 1}", 22).next_to(cell, LEFT, buff=0.12)
        self.add(lab_col)
        self.wait(0.8)
        self.remove(cell, lab_col)

        # ---- noise to image: every step adds its column
        k.set_value(0)
        m2.add_updater(lambda mob, dt: setattr(mob, "pixel_array", map2d_pixels(int(round(k.get_value())))))
        colm = always_redraw(lambda: edged(Rectangle(width=sp.w / N + 2 * PADC, height=sp.h + 2 * PADC)
                                           .move_to(sp.P(int(round(k.get_value())) + 0.5, NF / 4, 0.0)), 3.5, 1.5))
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
        sig = outlined("signal", 26).move_to(sp.P(44.0, min(14.0, 0.45 * f41)))
        sig.shift(LEFT * max(0.0, sig.get_right()[0] - (sp.center[0] + sp.w / 2 - 0.12)))   # keep it inside the frame
        noi = outlined("noise", 28).move_to(sp.P(12, 96))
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
WASTE_GREY, WASTE_A = (0x8A, 0x8A, 0x8A), 0.55      # the paper's see-through grey under the hatch (fig1_teaser_v8, fig2_pipeline_v12)


def waste_pixels(lo, hi, c, upto, H=720, colw=16, period=11, width=3):
    """paper-style wasted compute where lo[step] < omega <= hi[step], for steps < upto: grey (alpha 0.55) under black
    '/' hatching, RGBA."""
    rows = np.linspace(1, 0, H)
    fr = f_of_y(rows, c)
    X, Y = np.meshgrid(np.arange(N * colw), np.arange(H))
    stripe = ((X + Y) % period) < width
    m = np.zeros((H, N * colw), bool)
    for i in range(min(upto, N)):
        if hi[i] > lo[i] + 0.01:
            m[:, i * colw:(i + 1) * colw] = ((fr > lo[i]) & (fr <= hi[i] + 0.5))[:, None]
    out = np.zeros((H, N * colw, 4), np.uint8)
    out[m, :3] = WASTE_GREY
    out[m, 3] = int(255 * WASTE_A)
    out[m & stripe] = (0x1A, 0x1A, 0x1A, 255)
    return out


def waste(ceil, front):
    yc, yf = yfrac(ceil, 1.0), yfrac(np.minimum(front, ceil), 1.0)
    return float((yc - yf).sum() / max(1e-9, yc.sum()))


class M3_Waste(Scene):
    """Nyquist: a latent of side n holds frequencies up to n/2, so the height of the spectrogram is a token count and,
    re-spaced, compute per step. Then each method's latent size per step over the same spectrogram, the compute it
    spends above the frontier hatched.

    v6c (Brian, 2026-12-06, review at 5.4 s: "the transition from freq to resolution is weird, not clear what is
    happening, with the yellow line moving up and down"). The yellow line now only rises once (the Nyquist sweep) and
    then stays at the top (256², full resolution) through the change of axis. The change is two steps, one at a time,
    each with a short caption on the right: (1) the rows keep their place and get token labels (frequency f needs f²
    tokens); (2) the rows stretch so that height is compute per step (the yellow line does not move, only the ticks and
    the image). Then the yellow line becomes the full-resolution line. v6 dropped the line to 32 during the stretch and
    swept it back up to 128, with the tick labels switching halfway.
    """

    def construct(self):
        sp = Spec(RUN, [-1.75, 0.15, 0], 7.4, 4.9, c=0.0)
        fr = sp.frontier(sw=4)
        th = ValueTracker(0.0)
        frame = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)

        def yticks(tok, title):
            """tick marks at frequencies 32, 64, 128 on the current row spacing; labels are frequencies or tokens (f² tokens)."""
            c = th.get_value()
            g = VGroup()
            for f in (32, 64, 128):
                p = sp.P(0, f, c)
                g.add(Line(p, p + LEFT * 0.1, stroke_width=1.5, color=GREY_B),
                      tx(f"{TOK(2 * f):,}" if tok else str(f), 20, GREY_B).next_to(p + LEFT * 0.1, LEFT, buff=0.08))
            g.add(tx(title, 22, GREY_B).rotate(PI / 2).next_to(frame, LEFT, buff=0.95))
            return g
        yt = yticks(False, "frequency")
        xl = tx("step →", 22, GREY_B).next_to(frame, DOWN, buff=0.15)
        self.add(sp.im, frame, fr, yt, xl)
        RX = 4.55

        # ---- Nyquist: side n holds frequencies up to n/2 (frequency rows). The only motion of the yellow line.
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
        nyg.clear_updaters()                       # v6c: the panel stays at 256² (full resolution) from here on
        self.wait(0.6)

        def caption(a, b):
            return VGroup(tx(a, 26, WHITE, bold=True), tx(b, 22, GREY_B)).arrange(DOWN, buff=0.12).move_to([RX, -1.45, 0])

        # ---- step 1: same rows, labelled by tokens (no geometry change)
        cap1 = caption("label rows by tokens", "frequency <i>f</i> needs <i>f</i>² tokens")
        yt1 = yticks(True, "tokens")
        self.play(ReplacementTransform(yt, yt1), FadeIn(cap1, shift=UP * 0.15), run_time=0.9)
        self.wait(1.1)

        # ---- step 2: rows stretch so that height = compute per step (the yellow line stays at the top)
        cap2 = caption("stretch rows by compute", "height = compute per step")
        self.play(FadeOut(cap1, shift=UP * 0.15), FadeIn(cap2, shift=UP * 0.15), run_time=0.5)
        self.remove(yt1)
        yt2 = always_redraw(lambda: yticks(True, "compute per step"))
        self.add(yt2)

        def upd(m, dt):
            sp.set_pixels(c=th.get_value())
            m.become(sp.frontier(c=th.get_value(), sw=4))
        fr.add_updater(upd)
        self.play(th.animate.set_value(1.0), run_time=1.8, rate_func=smooth)
        fr.clear_updaters()
        yt2.clear_updaters()
        sp.c = 1.0
        self.wait(1.3)
        line.clear_updaters()
        self.play(FadeOut(nyg), FadeOut(cap2), run_time=0.4)

        # ---- v6: full res only. Its latent stays at 256² every step; the compute above the frontier is hatched in the
        # paper's style (see-through grey under black '/' hatching), filled in left to right.
        st = sp.stairs(FULL_CEIL, WHITE, 5, halo=BLACK)
        lab_f = tx("full resolution", 30, WHITE, bold=True).move_to([RX, 1.35, 0])
        self.play(ReplacementTransform(line, st), FadeIn(lab_f), run_time=0.9)    # v6c: the yellow 256² line is full res
        self.wait(0.4)
        k = ValueTracker(0.0)
        ht = ImageMobject(waste_pixels(FRONT[RUN], FULL_CEIL, 1.0, 0))
        ht.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        ht.stretch_to_fit_width(sp.w)
        ht.stretch_to_fit_height(sp.h)
        ht.move_to(sp.center)
        ht.add_updater(lambda m, dt: setattr(m, "pixel_array", waste_pixels(FRONT[RUN], FULL_CEIL, 1.0, int(round(k.get_value())))))
        self.add(ht, fr, st)
        self.play(k.animate.set_value(N), run_time=2.4, rate_func=linear)
        ht.clear_updaters()
        pct = waste(FULL_CEIL, FRONT[RUN])
        wl = tx("wasted compute", 34, WHITE, bold=True).set_stroke(BLACK, 5, background=True).move_to(sp.P(19, 80))
        num = VGroup(tx(f"{pct * 100:.0f}%", 64, AMB, bold=True),
                     tx("of its compute", 24, GREY_B), tx("is spent on noise", 24, GREY_B)).arrange(DOWN, buff=0.14)
        num.next_to(lab_f, DOWN, buff=0.35)
        self.play(FadeIn(wl), FadeIn(num), run_time=0.6)
        self.wait(3.5)


# ================================================================== M4 trace
# v5: M4 uses the climber's true latent spectrum P(omega) (data/sfs_v3.npz P_14, the same data as the spectrogram) and
# the paper's noise floor, where the SNR (1 - sigma)^2 P / sigma^2 equals delta. A ring is shown once its power rises
# above the floor and it fits in the current latent, so rings come out of the noise one by one. The floor meets the
# power law at the spectral frontier (v7: that line is no longer drawn on the right panel). Keep / grow = the real schedule.
P14 = np.log10(Z["P_14"])
SIG = Z["sig"].astype(float)
with np.errstate(divide="ignore"):
    FLOOR = np.log10(DELTA * SIG ** 2 / (1 - SIG) ** 2)          # step 0: sigma = 1, floor = +inf
_wf = np.arange(1, NF // 2 + 1)
PL_B, PL_A = np.polyfit(np.log10(_wf), P14[1:], 1)
RINGS = np.unique(np.round(np.geomspace(1, NF // 2, 48)).astype(int))   # rings drawn as dots (even on a log axis)


_XTD = f"{PREV}/cont_mode/14"
XT14 = {int(f[3:5]): os.path.join(_XTD, f) for f in os.listdir(_XTD) if f.startswith("xt_")}   # v6: noisy x_t per step


# v6c: M4 plays the rule's real per-step test, the same data and the same look as the project page's method animation
# (project_website/static/js/method_trace.js, data from figure_scripts/web_method_anim_climber.py). Test data:
# data/e12_rule.json (precompute_e12.py; also used by E12_Test and the page). Frames: data/m4trace/xt_<i>.jpg and
# final.jpg, copied from the page's static/viz/method_climber/ (gitignored, *.jpg): the decoded x_t of the same run.
M4_ST = {s["i"]: s for s in json.load(open(os.path.join(SOC, "data", "e12_rule.json")))["steps"]}
M4_DIR = os.path.join(SOC, "data", "m4trace")
M4_NEW = "#FF8A65"                   # the new edge (orange, as on the page and in E12_Test)
M4_YL, M4_YH = -4.0, 7.5             # ln power range of the page's test panel


class M4_Trace(Scene):
    """At every step the rule's real test, as on the project page: dots = the resolved rings it measures (ln power), dashed
    = its estimate past them, blue = the noise floor at the next step, amber = the latent edge n/2. If the estimate at
    the edge is above the floor, it follows the estimate to the first frequency below the floor (the new edge, orange)
    and the latent grows to twice that. Left: the noisy x_t to scale. Right: the spectrogram with the traced edge.

    v6c (2026-12-06). Co-author: "the noise floor and grow frequency does not match, should do the same as the
    website's animation". Brian: use the website's assets and sources for the true samples. v6/v7 drew a power-law fit
    of the final image's spectrum against a floor from the noise level alone, so the floor crossing did not land on
    the new latent edge. Now every number comes from data/e12_rule.json (the rule's real per-step estimate, floor,
    keep / grow and new size, asserted against the release run by precompute_e12.py), with the page's frames, its
    linear frequency axes (test panel and spectrogram, 0 to 128) and its timing (each grow plays its test; the first
    one slowly). No spectral-frontier line, only our traced edge (yellow).
    """

    def construct(self):
        sides = np.array([M4_ST[i]["n"] if i in M4_ST else NF for i in range(N)])
        assert (sides == np.asarray(Z["ours_14"])).all()            # the rule data follows the stored schedule
        W, PY, GAP, MG = 4.0, 0.45, 0.85, 0.26
        PH = W
        x0 = -config.frame_width / 2 + MG
        IMC = np.array([x0 + W / 2, PY, 0])
        PC = np.array([x0 + 1.5 * W + GAP, PY, 0])
        sp = Spec(RUN, [x0 + 2.5 * W + 2 * GAP, PY, 0], W, PH, c=0.0, upto=0)   # linear frequency rows, as the page
        o = PC - np.array([W / 2, PH / 2, 0])
        TY = PY + PH / 2 + 0.42
        R = NF // 2

        def kind(i):
            s = M4_ST.get(i)
            return "full" if s is None or s["n"] >= NF else "early" if "line" not in s else "grow" if s["fire"] else "keep"
        first = min(i for i in range(N) if kind(i) == "grow")
        DUR = [{"early": 0.08, "keep": 0.2, "full": 0.12, "grow": 2.4 if i == first else 0.8}[kind(i)] for i in range(N)]
        T0 = np.concatenate([[0.0], np.cumsum(DUR)])
        T_END = float(T0[-1])
        t = ValueTracker(0.0)
        hold = ValueTracker(0.0)
        ease = lambda u: 2 * u * u if u < 0.5 else 1 - 2 * (1 - u) ** 2   # noqa: E731
        clamp = lambda v, a, b: max(a, min(b, v))                             # noqa: E731

        def state():
            if hold.get_value() > 0.5:
                return N - 1, 1.0, True
            tv = t.get_value()
            k = int(clamp(np.searchsorted(T0, tv, side="right") - 1, 0, N - 1))
            return k, clamp((tv - T0[k]) / DUR[k], 0.0, 1.0), False

        def edge_at(k, g):
            a = sides[k] / 2
            if kind(k) != "grow" or g < 0.7:
                return a
            return a + (M4_ST[k]["next"] / 2 - a) * ease((g - 0.7) / 0.3)

        xF = lambda w: o[0] + w / R * W                                                    # noqa: E731
        yP = lambda v: o[1] + (clamp(v, M4_YL, M4_YH) - M4_YL) / (M4_YH - M4_YL) * PH       # noqa: E731

        # ---- left: the noisy x_t, to scale inside the full-res frame (the page's frames)
        px = {i: to_rgba(load_px(os.path.join(M4_DIR, f"xt_{i:02d}.jpg"), 512)) for i in range(N)}
        px[N] = to_rgba(load_px(os.path.join(M4_DIR, "final.jpg"), 512))
        frame = DashedVMobject(Square(W, stroke_color=GREY_B, stroke_width=1.5).move_to(IMC), num_dashes=48,
                               dashed_ratio=0.5).set_stroke(opacity=0.6)
        im = ImageMobject(px[0])
        im.height = W * sides[0] / NF
        im.move_to(IMC)

        def shown():
            """frame index and drawn side: after a grow's test the next frame, growing with the edge; the final image in the hold."""
            k, g, h = state()
            if h:
                return N, NF
            ii = k + 1 if kind(k) == "grow" and g >= 0.7 else k
            return ii, 2 * edge_at(k, g)

        def uim(m, dt):
            ii, side = shown()
            m.pixel_array = px[ii]
            m.height = W * side / NF
            m.move_to(IMC)
        im.add_updater(uim)
        lt_im = always_redraw(lambda: tx("final image" if state()[2] else "noisy image, to scale", 24).move_to([IMC[0], TY, 0]))

        def count():
            ii, _ = shown()
            n = NF if ii >= N else int(sides[ii])
            return VGroup(tx(f"{n}² latent", 24, AMB), tx(f"{TOK(n):,} of {TOK(NF):,} tokens", 20, AMB)) \
                .arrange(DOWN, buff=0.08).next_to(frame, DOWN, buff=0.18)
        cnt = always_redraw(count)

        # ---- middle: this step's test (linear frequency 0..128 across, ln power up)
        axes = VGroup(Line(o, o + RIGHT * W, stroke_width=2, color=GREY_B), Line(o, o + UP * PH, stroke_width=2, color=GREY_B),
                      tx("frequency →", 20, GREY_B).next_to(o + RIGHT * W / 2, DOWN, buff=0.36),
                      tx("power →", 20, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.14))
        for w_ in (0, 64, 128):
            axes.add(Line([xF(w_), o[1], 0], [xF(w_), o[1] - 0.07, 0], stroke_width=1.5, color=GREY_B),
                     tx(str(w_), 18, GREY_B).next_to([xF(w_), o[1] - 0.07, 0], DOWN, buff=0.05))
        lt_test = tx("keep or grow?", 24).move_to([PC[0], TY, 0])
        VY = o[1] - 1.0

        def line_at(s, w):
            return s["line"][s["tt"].index(w)] if s is not None and "tt" in s and w in s["tt"] else None

        def test():
            k, g, h = state()
            s, kd = M4_ST.get(k), kind(k)
            e = NF / 2 if h else edge_at(k, g)
            xe = xF(min(e, R))
            G = VGroup()
            verdict, vc = "", WHITE
            if h or kd == "full":
                verdict, vc = "full size", GREY_B
            elif kd == "early":
                verdict, vc = "too noisy to read yet", GREY_B
            else:
                # the rule redoes its estimate every step: glide from the previous step's values (as the page)
                pr = M4_ST.get(k - 1) if k > 0 and "line" in M4_ST.get(k - 1, {}) else None
                u0 = ease(clamp(g / (0.16 if kd == "grow" else 0.45), 0, 1)) if pr else 1.0
                mix = lambda a, b: a + (b - a) * u0                                        # noqa: E731
                fl = mix(pr["floor"], s["floor"]) if pr else s["floor"]
                yf = yP(fl)
                G.add(Rectangle(width=W, height=max(yf - o[1], 1e-3), stroke_width=0, fill_color=NOISE_C, fill_opacity=0.12)
                      .move_to([PC[0], (yf + o[1]) / 2, 0]),
                      Line([o[0], yf, 0], [o[0] + W, yf, 0], color=NOISE_C, stroke_width=3),
                      # under the line: at the left (as the page) once the edge is far enough right, else at the right end
                      tx("noise floor", 18, NOISE_C).set_stroke(BLACK, 4, background=True)
                      .next_to([o[0], yf, 0] if xe > o[0] + 1.6 else [o[0] + W, yf, 0], DOWN, buff=0.07,
                               aligned_edge=LEFT if xe > o[0] + 1.6 else RIGHT)
                      .shift(RIGHT * 0.08 if xe > o[0] + 1.6 else LEFT * 0.08))
                pts = []
                for w_, v in zip(s["tt"], s["line"]):
                    pv = line_at(pr, w_)
                    pts.append([xF(w_), yP(v if pv is None else mix(pv, v)), 0])
                G.add(DashedVMobject(VMobject(stroke_color=WHITE, stroke_width=2.5).set_points_as_corners(pts),
                                     num_dashes=max(8, len(pts) // 2), dashed_ratio=0.6))
                for j, w_ in enumerate(s["used"]):
                    pj = pr["used"].index(w_) if pr and w_ in pr["used"] else -1
                    y = mix(pr["mapped"][pj], s["mapped"][j]) if pj >= 0 else s["mapped"][j]
                    G.add(Dot([xF(w_), yP(y), 0], radius=0.04, color=WHITE).set_opacity(u0 if (pr and pj < 0) else 1.0))
                wc, up = s["n"] / 2, s["P"] >= s["floor"]
                if u0 >= 1 and (kd == "keep" or g > 0.18):          # the test: the estimate at the edge vs the floor
                    pc = [xF(wc), yP(s["P"]), 0]
                    G.add(Dot(pc, radius=0.09, color=OURS) if up else
                          VGroup(Dot(pc, radius=0.085, color=BLACK), Circle(radius=0.085, color=WHITE, stroke_width=3).move_to(pc)))
                if kd == "grow" and g > 0.35:                       # follow the estimate to the first frequency below the floor
                    w1 = s["next"] / 2
                    u = ease(clamp((g - 0.35) / 0.35, 0, 1))
                    wv = wc + (w1 - wc) * u
                    v = float(np.interp(wv, s["tt"], s["line"]))
                    G.add(Dot([xF(wv), yP(v), 0], radius=0.085, color=M4_NEW))
                    if u >= 1:
                        lab = outlined(f"new edge {int(w1)}", 20, 4).set_color(M4_NEW)
                        lab.next_to([xF(w1), yP(v), 0], UP, buff=0.32)
                        lab.shift(LEFT * max(0.0, lab.get_right()[0] - (o[0] + W - 0.05)))
                        G.add(lab)
                if kd == "keep":
                    verdict = "below the floor: keep"
                elif g > 0.18:
                    verdict, vc = f"above the floor: grow to {s['next']}²", OURS
            if not h and e < R:                 # the latent edge n/2, the same yellow as the traced line on the right
                G.add(Line([xe, o[1], 0], [xe, o[1] + PH, 0], color=OURS, stroke_width=3))
                lab = tx(f"latent edge {int(round(e))}", 18, OURS).set_stroke(BLACK, 4, background=True)
                left = xe > o[0] + W * 0.55
                lab.next_to([xe, o[1] + PH - 0.2, 0], LEFT if left else RIGHT, buff=0.08)
                G.add(lab)
            if verdict:
                G.add(tx(verdict, 28, vc, bold=True).move_to([PC[0], VY, 0]))
            return G
        tm = always_redraw(test)

        def past():
            """past the latent edge: not in the latent (its own layer under the test, so the test draws on top)."""
            k, g, h = state()
            xe = xF(min(NF / 2 if h else edge_at(k, g), R))
            if xe >= o[0] + W - 1e-3:
                return VGroup()
            return Rectangle(width=o[0] + W - xe, height=PH, stroke_width=0, fill_color="#1E1E1E", fill_opacity=1) \
                .move_to([(xe + o[0] + W) / 2, PY, 0])
        pst = always_redraw(past)
        key = VGroup(VGroup(Dot(radius=0.045, color=WHITE), tx("measured power", 18, GREY_B)).arrange(RIGHT, buff=0.1),
                     VGroup(DashedLine(LEFT * 0.22, RIGHT * 0.22, color=WHITE, stroke_width=2.5, dash_length=0.07),
                            tx("estimate", 18, GREY_B)).arrange(RIGHT, buff=0.1),
                     VGroup(Line(LEFT * 0.22, RIGHT * 0.22, color=NOISE_C, stroke_width=3), tx("noise floor at the next step", 18, GREY_B))
                     .arrange(RIGHT, buff=0.1)).arrange(RIGHT, buff=0.35).move_to([PC[0], VY - 0.62, 0])

        # ---- right: the spectrogram, filled step by step, with the traced latent edge (no frontier line)
        frame_c = Rectangle(width=sp.w, height=sp.h, stroke_color="#3A3A3A", stroke_width=1.5).move_to(sp.center)
        lt_sp = tx("traced latent size", 24).move_to([sp.center[0], TY, 0])
        last = {"k": 0}

        def usp(m, dt):
            k, _, h = state()
            k = N - 1 if h else k
            if k != last["k"]:
                sp.set_pixels(upto=k)
                last["k"] = k
        sp.im.add_updater(usp)
        yS = lambda w: sp.bottom + w / R * sp.h       # noqa: E731
        xK = lambda kk: sp.left + kk / N * sp.w       # noqa: E731

        def traced():
            k, g, h = state()
            e = NF / 2 if h else edge_at(k, g)
            ys = [yS(e if kk == k else sides[kk] / 2) for kk in range(k + 1)]
            mask = [[xK(0), sp.top, 0]]
            pts = []
            for kk, y in enumerate(ys):
                mask += [[xK(kk), y, 0], [xK(kk + 1), y, 0]]
                pts += [[xK(kk), y, 0], [xK(kk + 1), y, 0]]
            mask.append([xK(k + 1), sp.top, 0])
            G = VGroup(Polygon(*mask, stroke_width=0, fill_color="#1E1E1E", fill_opacity=0.88))   # not in the latent
            G.add(VMobject(stroke_color=BLACK, stroke_width=7).set_points_as_corners(pts),
                  VMobject(stroke_color=OURS, stroke_width=4).set_points_as_corners(pts))
            if not h:
                G.add(Rectangle(width=sp.w / N, height=sp.h, stroke_color=WHITE, stroke_width=1.5)
                      .move_to([xK(k + 0.5), sp.center[1], 0]))
            return G
        trc = always_redraw(traced)
        sax = VGroup(tx("frequency →", 20, GREY_B).rotate(PI / 2).next_to(frame_c, LEFT, buff=0.5))
        for w_ in (0, 64, 128):
            sax.add(Line([sp.left, yS(w_), 0], [sp.left - 0.07, yS(w_), 0], stroke_width=1.5, color=GREY_B),
                    tx(str(w_), 18, GREY_B).next_to([sp.left - 0.07, yS(w_), 0], LEFT, buff=0.05))
        stp = always_redraw(lambda: tx(f"step {state()[0] + 1} / {N}", 22, GREY_B).next_to(frame_c, DOWN, buff=0.18))

        self.add(frame, im, lt_im, cnt, pst, axes, tm, lt_test, key, sp.im, trc, frame_c, sax, lt_sp, stp)
        self.wait(0.6)
        self.play(t.animate.set_value(T_END - 1e-6), run_time=T_END, rate_func=linear)
        hold.set_value(1.0)
        self.wait(2.2)


# ================================================================== M5 results (v5: the paper's 2K and 4K rows)
FP = f"{WD}/figure_prompts"
K4 = f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k"
K4_ARMS = ("fullres", "fullres_tc600", "bottleneck_n3-15-5", "ralu_n5-6-5", "speed2_d1600", "cont_mode_floor")
FIG4 = [   # paper Fig. 4 (fig3_qual_baselines_v6.py): (resolution label, [full res, TeaCache, Bottleneck, RALU, SPEED, ours])
    ("2K", [f"{FP}/cinematic_v2/4klsdb/2k/fullres/10"] + [f"{FP}/baselines/cinematic_v2/2k/{a}/10" for a in
                                                           ("teacache", "bottleneck", "ralu", "speed2_d1600")]
     + [f"{FP}/cinematic_v2/4klsdb/2k/cont_mode_floor/10"]),
    ("2K", [f"{FP}/hpsv3/4klsdb/2k/fullres/11"] + [f"{FP}/baselines/hpsv3_picks/2k/{a}/11" for a in
                                                    ("teacache", "bottleneck", "ralu", "speed2_d1600")]
     + [f"{FP}/hpsv3/4klsdb/2k/cont_mode_floor/11"]),
    ("4K", [f"{K4}/{a}/26" for a in K4_ARMS]),
    ("4K", [f"{K4}/{a}/23" for a in K4_ARMS]),
]
RES_TXT = {"2K": "2K  (2048 × 2048)", "4K": "4K  (4096 × 4096)"}
COLS = ["full resolution", "TeaCache", "Bottleneck", "RALU", "SPEED", "Spectral Tracing (ours)"]
# (row, column): (note, ring centre u, v and radius as fractions of the image side or None, note corner or None = above
# the ring). 4K notes checked on 4096² crops.
NOTES = {(1, 3): ("two leopards", None, None, None, DOWN),
         # v7: 4K rows have no per-failure notes; every image except ours gets a red outline + "broken generation"
         **{(r, j): ("broken generation", "box", None, None, DOWN) for r in (2, 3) for j in range(5)}}


class M5_Results(Scene):
    """2048² and 4096² generations (paper Fig. 4): same prompt and noise, time-matched baselines vs ours (speedup vs
    full res on each cell), with the baselines' failures marked."""

    def construct(self):
        S = 2.75
        XS, YS = (-3.3, 0.0, 3.3), (1.6, -1.9)
        pos = [np.array([XS[j % 3], YS[j // 3], 0]) for j in range(6)]
        for j, nm in enumerate(COLS):
            self.add(tx(nm, 24, OURS if j == 5 else WHITE, bold=(j == 5)).move_to(pos[j] + UP * (S / 2 + 0.22)))
        cur, res_m = None, None
        for r, (res, row) in enumerate(FIG4):
            tf = json.load(open(row[0] + ".json"))["total_s"]
            g, fails = Group(), []
            for j, p in enumerate(row):
                m = pic(p + ".png", S, px=1100).move_to(pos[j])
                cell = Group(m)
                if j > 0:
                    sp_ = tf / json.load(open(p + ".json"))["total_s"]
                    cell.add(on_corner(badge(f"{sp_:.1f}×", 24, OURS if j == 5 else SPD_C), m, UL))
                if (r, j) in NOTES:
                    nt, u, v, rr, nc = NOTES[(r, j)]
                    f = VGroup()
                    if u == "box":
                        f.add(SurroundingRectangle(m, color=RED, stroke_width=6, buff=0.0))
                    elif u is not None:
                        ring = Circle(radius=rr * S, color=RED, stroke_width=4).move_to(
                            m.get_corner(UL) + np.array([u * S, -v * S, 0]))
                        f.add(ring)
                    f.add(on_corner(badge(nt, 18 if u == "box" else 22, RED), m, nc) if nc is not None
                          else badge(nt, 22, RED).next_to(f[0], UP, buff=0.05))
                    fails.append(f)
                g.add(cell)
            new_res = tx(RES_TXT[res], 28, WHITE, bold=True).move_to([0, -3.68, 0])
            if cur is None:
                self.add(*[c[0] for c in g], new_res)
                self.wait(0.5)
                self.play(LaggedStart(*[FadeIn(Group(*c[1:])) for c in g if len(c) > 1], lag_ratio=0.15), run_time=0.8)
            else:
                anims = [LaggedStart(*[FadeOut(c) for c in cur], lag_ratio=0.06)]
                if res_m.text != new_res.text:
                    anims.append(FadeOut(res_m))
                self.play(*anims, run_time=0.5)
                if res_m.text != new_res.text:
                    self.play(LaggedStart(*[FadeIn(c) for c in g], lag_ratio=0.1), FadeIn(new_res, scale=1.2), run_time=0.9)
                else:
                    new_res = res_m
                    self.play(LaggedStart(*[FadeIn(c) for c in g], lag_ratio=0.1), run_time=0.9)
            res_m = new_res
            if fails:
                self.wait(0.5)
                self.play(LaggedStart(*[Create(f[0]) if len(f) > 1 else FadeIn(f[0]) for f in fails], lag_ratio=0.3),
                          LaggedStart(*[FadeIn(f[-1]) for f in fails], lag_ratio=0.3), run_time=0.9)
                g.add(*fails)
            cur = g
            self.wait(2.4 if res == "4K" else 1.9)


# ================================================================== M7 stacks (v4: two images per method, both speedups)
TC_D = f"{WD}/teacache_cont/rhoda_test/aesthetic_train_v2/2k"          # also the base model's full res (ATV2 prompts)
KD_D = f"{WD}/klein_distilled_cont/rhoda_atv2/aesthetic_train_v2/2k"
SP_D = f"{WD}/sparge_cont/fig7_2k/aesthetic_train_v2/2k"
# (name, run dir, base full-res dir, arm alone, arm + ours, number format, paper mean + ours / alone, picks)
FIG7 = [("4-step distilled", KD_D, TC_D, "fullres", "cont_mode", "{:.0f}×", 2.5, (9096, 74035)),
        ("TeaCache", TC_D, TC_D, "fullres_tc100", "cont_mode_floor_tc100", "{:.1f}×", 2.8, (86285, 13582)),
        ("SpargeAttn", SP_D, SP_D, "fullres_sp30", "cont_mode_floor_spfull30", "{:.1f}×", 4.0, (11224, 46496))]


def _tot(d, a, i):
    return json.load(open(f"{d}/{a}/{i}.json"))["total_s"]


class M7_Stacks(Scene):
    """Each accelerator alone (top) and with Spectral Tracing on top (bottom), two images each. White corner number:
    speedup over 50-step full resolution. Purple: speedup over the method alone. Ends on the paper means."""

    def construct(self):
        S = 2.5
        XS, YT, YB = (-2.4, 0.95, 4.3), 1.85, -1.15
        self.add(tx("alone", 26, WHITE).move_to([-5.45, YT, 0]),
                 VGroup(tx("+ Spectral", 26, OURS), tx("Tracing", 26, OURS)).arrange(DOWN, buff=0.08).move_to([-5.45, YB, 0]))
        for x, c in zip(XS, FIG7):
            self.add(tx(c[0], 26, WHITE, bold=True).move_to([x, YT + S / 2 + 0.3, 0]))
        leg = tx("white: faster than full resolution      purple: faster than the method alone", 18, DIM).move_to([0, -3.75, 0])
        arrows = [Arrow([x, YT - S / 2 - 0.02, 0], [x, YB + S / 2 + 0.02, 0], buff=0.0, stroke_width=3, color=GREY_B,
                        max_tip_length_to_length_ratio=0.5, tip_length=0.12) for x in XS]

        def cells(k):
            tops, bots, gains = Group(), Group(), VGroup()
            for x, arr, (nm, d, base, a, b, fmt, mean, picks) in zip(XS, arrows, FIG7):
                i = picks[k]
                tf = _tot(base, "fullres", i)
                t = pic(f"{d}/{a}/{i}.png", S).move_to([x, YT, 0])
                bo = pic(f"{d}/{b}/{i}.png", S).move_to([x, YB, 0])
                tops.add(Group(t, on_corner(badge(fmt.format(tf / _tot(d, a, i)), 22, WHITE), t, UL)))
                bots.add(Group(bo, on_corner(badge(fmt.format(tf / _tot(d, b, i)), 22, WHITE), bo, UL)))
                gains.add(tx(f"{_tot(d, a, i) / _tot(d, b, i):.1f}×", 28, SPD_C, bold=True).next_to(arr, RIGHT, buff=0.12))
            return tops, bots, gains
        t0, b0, g0 = cells(0)
        self.add(*[c[0] for c in t0])
        self.wait(0.6)
        self.play(LaggedStart(*[FadeIn(c[1]) for c in t0], lag_ratio=0.2), run_time=0.6)
        for b, arr, gn in zip(b0, arrows, g0):
            self.play(FadeIn(b, shift=DOWN * 0.15), GrowArrow(arr), run_time=0.5)
            self.play(FadeIn(gn), run_time=0.25)
        self.add(leg)
        self.wait(2.2)
        t1, b1, g1 = cells(1)
        self.play(FadeOut(t0), FadeOut(b0), FadeOut(g0), run_time=0.4)
        self.play(FadeIn(t1), FadeIn(b1), FadeIn(g1), run_time=0.6)
        self.wait(2.4)
        means = VGroup(*[tx(f"{c[6]:.1f}×", 28, SPD_C, bold=True).next_to(arr, RIGHT, buff=0.12) for c, arr in zip(FIG7, arrows)])
        leg2 = tx("purple: faster than the method alone, on average", 18, SPD_C).move_to(leg)
        self.play(*[Transform(a, b) for a, b in zip(g1, means)], FadeOut(leg), FadeIn(leg2), run_time=0.6)
        self.wait(2.2)




# ================================================================== M8 video (v5: both models named, centred layout)
VDIR = os.path.join(SOC, "data", "video")
WAN = ("wan_full", "wan_ours", 24, 1.46)                    # paper Fig. 6 right; Table 3 mean speedup
SF_MEAN = 1.42                                              # Table 3 mean speedup, Self-Forcing 720p
SF_ROUNDS = [("p0039", "p0003", "p0006"), ("p0001", "p0058", "p0089")]   # Fig. 6 left (39) + Brian's 720p picks


def _frames(d):
    from PIL import Image
    fs = sorted(os.listdir(d))
    return [to_rgba(np.asarray(Image.open(os.path.join(d, f)).convert("RGB"))) for f in fs]


def _title(name, kind):
    return tx(f"<b>{name}</b>   {col(kind, '#9E9E9E')}", 30, WHITE)


class M8_Video(Scene):
    """Video results, full res vs ours, same prompt and seed, played in sync: the bidirectional Wan2.2-TI2V-5B, then
    the autoregressive Self-Forcing (distilled from Wan2.1-T2V-1.3B), six clips, three at a time. Each section's block
    (title, videos, speedup) is centred vertically."""

    def player(self, frames, w, pos):
        t = ValueTracker(0)
        ms = []
        n = min(len(f) for f in frames)
        for F, p in zip(frames, pos):
            m = ImageMobject(F[0])
            m.width = w
            m.move_to(p)
            m.add_updater(lambda m, dt, F=F: setattr(m, "pixel_array", F[min(n - 1, int(t.get_value()))]))
            ms.append(m)
        return t, n, Group(*ms)

    def construct(self):
        # Wan2.2: one large pair, labels above, speedup below; block centred
        W_, XL, XR = 6.6, -3.45, 3.45
        h = W_ * 704 / 1280
        Y = -0.3
        hdr = _title("Wan2.2-TI2V-5B", "bidirectional").move_to([0, Y + h / 2 + 1.05, 0])
        lab = VGroup(tx("full resolution", 28).move_to([XL, Y + h / 2 + 0.35, 0]),
                     tx("Spectral Tracing (ours)", 28, OURS).move_to([XR, Y + h / 2 + 0.35, 0]))
        a, b, fps, s = WAN
        t, n, g = self.player([_frames(os.path.join(VDIR, a)), _frames(os.path.join(VDIR, b))], W_, [[XL, Y, 0], [XR, Y, 0]])
        sp_ = tx(f"{s:.2f}× faster on average", 32, SPD_C, bold=True).move_to([0, Y - h / 2 - 0.5, 0])
        self.add(hdr, lab, g, sp_)
        self.wait(0.3)
        self.play(t.animate.set_value(n - 1), run_time=(n - 1) / fps, rate_func=linear)
        self.wait(0.5)
        # Self-Forcing: three pairs at a time, full res on top, ours below, labels as corner badges
        w = 4.5
        h = w * 720 / 1248
        XS, gap = (-4.65, 0.0, 4.65), 0.22
        YT, YB = 0.05 + (h + gap) / 2, 0.05 - (h + gap) / 2
        hdr2 = _title("Self-Forcing", "autoregressive, distilled from Wan2.1-T2V-1.3B").move_to([0, YT + h / 2 + 0.5, 0])
        sp2 = tx(f"{SF_MEAN:.2f}× faster on average", 32, SPD_C, bold=True).move_to([0, YB - h / 2 - 0.5, 0])
        old = Group(hdr, lab, g, sp_)
        for k, picks in enumerate(SF_ROUNDS):
            fr = [_frames(os.path.join(VDIR, "sf", f"{p}_full")) for p in picks] + \
                 [_frames(os.path.join(VDIR, "sf", f"{p}_ours")) for p in picks]
            t, n, g = self.player(fr, w, [[x, YT, 0] for x in XS] + [[x, YB, 0] for x in XS])
            tags = VGroup(*[on_corner(badge("full resolution", 18, WHITE), m, UL, buff=0.07) for m in g[:3]],
                          *[on_corner(badge("ours", 18, OURS), m, UL, buff=0.07) for m in g[3:]])
            grp = Group(g, tags)
            # v6: dip to black. The video ImageMobjects reset their pixel_array (and so their opacity) every frame, so
            # FadeOut on them did nothing and the old clips stayed behind the new ones (v5, 5 to 6 s). A black cover
            # fades in over the old clips, the clips are swapped under it, and it fades out.
            if k == 0:
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
            else:      # only the video grid; the title and the speedup stay
                cover = Rectangle(width=3 * w + 2 * (XS[1] - XS[0] - w) + 0.3, height=2 * h + gap + 0.3, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1).move_to([0, (YT + YB) / 2, 0])
            for m in old:
                m.clear_updaters()
            self.play(FadeIn(cover), run_time=0.35)
            self.remove(*old.get_family())      # v5 bug: hdr, lab, sp_ were added one by one, so remove(old) kept them
            if k == 0:
                self.add(hdr2, sp2)
            self.add(grp)
            self.bring_to_front(cover)
            self.play(FadeOut(cover), run_time=0.35)
            self.remove(cover)
            self.play(t.animate.set_value(n - 1), run_time=(n - 1) / 16, rate_func=linear)
            self.wait(0.4)
            old = grp
        self.wait(0.6)
