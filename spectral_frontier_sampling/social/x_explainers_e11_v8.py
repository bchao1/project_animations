"""Spectral Tracing X clip E11_Resolution, v8 (2026-12-06): Brian's follow-up post 3/5.

Post text: speedup grows with resolution: 1.4x at 1K, 4.7x at 2K, 6.5x at 4K on this prompt (58-prompt means
1.65x / 4.77x / 6.75x).

v8 changes from v7 (Brian, 2026-12-06 11:00 am PT: "same physical size grid ... or resolution growing? for 4K also mark
full res 4K is broken like the other videos with red outline. at the end of each generation show the actual image not
the token grid, for 1s"):
- Drawn to scale. Inside one resolution every token has one physical size, so a grid's side on screen is proportional
  to its latent side and its area to its token count. Each panel has a dashed full-size frame; the full-res grid fills
  it; our grid is a smaller square centred in its own frame and grows toward it by the same uniform re-tiling as v7
  (new tiles open as zero-width rows and columns spread evenly, never at an edge; content stays in place).
- The full-size frame keeps one on-screen size at every resolution (the tiles get smaller as resolution rises: about
  9 px at 1K, 4.6 px at 2K, 2.3 px at 4K at 1080p). Scaling the frame with resolution (side x2 per step) would leave
  the 1K frame about 1/4 of the 4K frame, too small on a phone. The 4x step is shown instead by the transition: the
  finished image shrinks to half its side inside the same frame ("4,096 of 16,384 tokens"), then the new run starts
  in the full frame, and ours drops to 32 x 32 = 1/4, then 1/8 of the frame side.
- Tile gaps fade out when a tile is under about 3 px (gap 0.2 of the tile at >= 4 px, 0 at <= 2.5 px), so the 4K
  grids read as an image, not a mesh.
- End of each generation: when an arm finishes, its grid crossfades (0.3 s) to the actual final image. Ours holds its
  image while full res keeps running; after full res finishes, both images hold about 1.1 s with the speedup.
- 4K full resolution is marked broken after its run finishes, as in M5_Results: red outline (stroke 6) and the red
  badge "broken generation" in the
  bottom-right corner of the image (M5 puts it bottom centre; here that would cover the repeated tomato). What is wrong with it (checked on the 4096² final):
  the scene repeats below the stage (a second spotlight, a second amp and the top of a second tomato's leaves along
  the bottom edge), the tomato has one arm (a lone green hand on the neck, green smudges on the body), and the amp
  logo is garbled. Ours at 4K has neither the repeat nor the missing arm.
- Holds trimmed (poster 0.5 s, ours' run 1.3 s plus morphs, rest of full res 0.7 s, transitions 1.0 s).

Kept from v7: the numbers, the clock rules, the shared bar axis per resolution, the tabs with earned speedups, the
58-prompt line. Engine helpers come from x_clips_m4_v7.py (its API is unchanged); the to-scale canvas, gap fade and
image crossfades are new helpers in this file.

Numbers and sources:
- Speedups: data/res/meta.json walk["8"] full_s / total_s: 1K 12.41 / 9.05 = 1.37 -> "1.4×", 2K 70.42 / 15.10
  = 4.66 -> "4.7×", 4K 702.3 / 107.8 = 6.51 -> "6.5×". Means: meta.json res[r]["mean"] over meta.json "common" = 58.
- Sides: meta.json walk["8"]["sides"] (ours) and res[r]["full"] (128 / 256 / 512); tokens (n/2)².
- Frames: data/res_x0/<res>_<arm>/x0_NN.jpg and final.jpg (precompute_res_x0.py; finals = the preview runs' 8.png).
- Clock: ours' step times from x_clips_v6._flop_fit scaled to the measured wall_s after text_s; full res 50 equal
  steps over its wall_s after its text_s (data/res_x0/meta_x0.json). Ours' run plays in 1.3 s of video plus
  0.08 s + 0.3 s per octave for each growth (the clock keeps running), the rest of full res in 0.7 s.

    ./render_clips.sh l x_explainers_e11_v8.py E11_Resolution    (480p15)
    ./render_clips.sh h x_explainers_e11_v8.py E11_Resolution    (1080p60, copied to clips/E11_Resolution.mp4)
"""
import json
import os
import sys
from collections import OrderedDict

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, badge, on_corner, RED)
from x_clips_v6 import SOC, _flop_fit   # noqa: E402,F811
from x_clips_m4_v7 import tile_colors, morph_edges, even, raster_e, px_of   # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

RESD = os.path.join(SOC, "data", "res")
RX = os.path.join(SOC, "data", "res_x0")
WALK_I = 8
RLAB = {"1k": "1K", "2k": "2K", "4k": "4K"}
A0, B0 = 1.3, 0.7                    # video s for ours' run without morphs; for the rest of the full-res run
XF = 0.3                             # video s of each grid -> final image crossfade


def sm(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def secs(v):
    return f"{v:.0f} s" if v >= 60 else f"{v:.1f} s"


# ------------------------------------------------------------------ v8 helpers: gap fade, to-scale canvas, images
def gap_for(pitch):
    """tile gap (fraction of the tile): 0.2 at >= 4 px per tile, fading to 0 at <= 2.5 px (reads as an image)."""
    return 0.2 * float(np.clip((pitch - 2.5) / 1.5, 0, 1))


_G = OrderedDict()


def grid_px(path, m, p):
    """even m x m grid of an image at p x p px, gap faded by tile size (cached)."""
    key = (path, m, p)
    if key not in _G:
        e = even(m)
        _G[key] = raster_e(tile_colors(path, e), e, p, gap=gap_for(p / m))
        if len(_G) > 300:
            _G.popitem(last=False)
    return _G[key]


def morph_px(path, m1, m2, u, p):
    if u <= 0:
        return grid_px(path, m1, p)
    if u >= 1:
        return grid_px(path, m2, p)
    e = morph_edges(m1, m2, u)
    return raster_e(tile_colors(path, e), e, p, gap=gap_for(p / max(m1, m2)))


_I = OrderedDict()


def img_px(path, p):
    """the image at p x p px (LANCZOS), cached."""
    key = (path, p)
    if key not in _I:
        from PIL import Image
        _I[key] = np.asarray(Image.open(path).convert("RGB").resize((p, p), Image.LANCZOS), float) / 255.0
        if len(_I) > 60:
            _I.popitem(last=False)
    return _I[key]


def canvas(P, frac, fn):
    """P x P black canvas with fn(p) (a p x p image) centred, p = frac * P."""
    out = np.zeros((P, P, 3))
    p = int(round(P * float(np.clip(frac, 0, 1))))
    if p < 2:
        return out
    o = (P - p) // 2
    out[o:o + p, o:o + p] = fn(p)
    return out


def live(h, center, fn):
    P = px_of(h)
    im = ImageMobject(rgba(fn(P)))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = h
    im.move_to(center)

    def upd(mob, dt):
        mob.pixel_array = rgba(fn(P))
        mob.height = h
        mob.move_to(center)
    im.add_updater(upd)
    return im


class Run:
    """one resolution: both arms' frames, real step times and the video -> real-time warp (as v7)."""

    def __init__(self, r, meta, mx, fl):
        R = meta["res"][r]
        w = R["walk"][str(WALK_I)]
        self.r, self.lab = r, RLAB[r]
        self.mf = R["full"] // 2
        self.sides = np.asarray(w["sides"], int)
        assert list(self.sides) == mx["sides"][f"{r}_ours"]
        self.total, self.full = w["total_s"], w["full_s"]
        self.spd = self.full / self.total
        self.mean = R["mean"]
        d = fl(self.sides).astype(float)
        d *= w["wall_s"] / d.sum()
        self.d = d
        self.ends = w["text_s"] + np.cumsum(d)
        self.starts = np.concatenate([[w["text_s"]], self.ends[:-1]])
        ft = mx["full_t"][r]
        self.fends = ft["text_s"] + ft["wall_s"] * (np.arange(N) + 1) / N
        self.po = [os.path.join(RX, f"{r}_ours", f"x0_{k:02d}.jpg") for k in range(N)]
        self.pf = [os.path.join(RX, f"{r}_full", f"x0_{k:02d}.jpg") for k in range(N)]
        self.fin_o = os.path.join(RX, f"{r}_ours", "final.jpg")
        self.fin_f = os.path.join(RX, f"{r}_full", "final.jpg")
        self.grow = np.array([k > 0 and self.sides[k] != self.sides[k - 1] for k in range(N)])
        c = A0 / self.total
        V, Vk, tk = c * w["text_s"], [0.0], [0.0]
        Vk.append(V)
        tk.append(w["text_s"])
        self.frac = np.zeros(N)
        for k in range(N):
            mk = 0.08 + 0.3 * np.log2(self.sides[k] / self.sides[k - 1]) if self.grow[k] else 0.0
            vd = c * d[k] + mk
            self.frac[k] = mk / vd
            V += vd
            Vk.append(V)
            tk.append(self.ends[k])
        V += c * (self.total - self.ends[-1])
        Vk.append(V)
        tk.append(self.total)
        self.VA = V
        V += B0
        Vk.append(V)
        tk.append(self.full)
        self.VE = V
        self.Vk, self.tk = np.array(Vk), np.array(tk)

    def t(self, V):
        return float(np.interp(V, self.Vk, self.tk))

    def k_ours(self, t):
        return int(min(np.searchsorted(self.ends, t, side="right"), N - 1))

    def side_ours(self, t):
        return int(self.sides[self.k_ours(t)]) // 2

    def ours_canvas(self, V, P):
        """ours to scale: a centred square of side (m / mf) of the frame; the final image after its crossfade."""
        t = self.t(V)
        if V >= self.VA:
            c = sm((V - self.VA) / XF)
            g = grid_px(self.po[-1], self.mf, P)
            return g if c <= 0 else (1 - c) * g + c * img_px(self.fin_o, P)
        k = self.k_ours(t)
        if self.grow[k] and t < self.starts[k] + self.frac[k] * self.d[k]:
            u = sm((t - self.starts[k]) / (self.frac[k] * self.d[k]))
            m1, m2 = int(self.sides[k - 1]) // 2, int(self.sides[k]) // 2
            return canvas(P, (m1 + (m2 - m1) * u) / self.mf, lambda p: morph_px(self.po[k - 1], m1, m2, u, p))
        m = int(self.sides[k]) // 2
        return canvas(P, m / self.mf, lambda p: grid_px(self.po[k], m, p))

    def full_canvas(self, V, P, f):
        k = int(min(np.searchsorted(self.fends, self.t(V), side="right"), N - 1))
        g = grid_px(self.pf[k], self.mf, P)
        c = sm(f)
        return g if c <= 0 else (1 - c) * g + c * img_px(self.fin_f, P)


class E11_Resolution(Scene):
    def construct(self):
        meta = json.load(open(os.path.join(RESD, "meta.json")))
        mx = json.load(open(os.path.join(RX, "meta_x0.json")))
        fl = _flop_fit()
        runs = [Run(r, meta, mx, fl) for r in ("1k", "2k", "4k")]

        S, PY = 4.4, 0.25
        XL, XR = -2.95, 2.95
        CL, CR = np.array([XL, PY, 0]), np.array([XR, PY, 0])
        BOT = PY - S / 2
        st = {"mode": "run", "i": 0, "poster": True}
        V = ValueTracker(runs[0].VE)            # poster: the finished 1K run, final images shown
        F = ValueTracker(1.0)                   # full-res grid -> final image crossfade
        Zt = ValueTracker(0.0)                  # transition 1: the finished images shrink to half their side
        Et = ValueTracker(0.0)                  # transition 2: the new run enters

        def cur():
            return runs[st["i"]]

        def prev():
            return runs[st["i"] - 1]

        def full_fn(P):
            m = st["mode"]
            if m == "run":
                return cur().full_canvas(V.get_value(), P, F.get_value())
            p, q = prev(), cur()
            if m == "zoom":
                return canvas(P, 1 - 0.5 * sm(Zt.get_value()), lambda s: img_px(p.fin_f, s))
            c = sm(Et.get_value())
            old = canvas(P, 0.5, lambda s: img_px(p.fin_f, s))
            return (1 - c) * old + c * grid_px(q.pf[0], q.mf, P)

        def ours_fn(P):
            m = st["mode"]
            if m == "run":
                return cur().ours_canvas(V.get_value(), P)
            p, q = prev(), cur()
            if m == "zoom":
                return canvas(P, 1 - 0.5 * sm(Zt.get_value()), lambda s: img_px(p.fin_o, s))
            c = sm(Et.get_value())
            m2 = int(q.sides[0]) // 2
            fr = 0.5 + (m2 / q.mf - 0.5) * c
            return canvas(P, fr, lambda s: (1 - c) * img_px(p.fin_o, s) + c * grid_px(q.po[0], m2, s))

        gf = live(S, CL, full_fn)
        go = live(S, CR, ours_fn)

        def dframe(c):
            return DashedVMobject(Square(S, stroke_color=GREY_B, stroke_width=1.5).move_to(c), num_dashes=56,
                                  dashed_ratio=0.5).set_stroke(opacity=0.55)
        fr_f, fr_o = dframe(CL), dframe(CR)

        def lab(s, x, c):
            m = tx(s, 28, c)
            return m.move_to([x, PY + S / 2 + 0.3 + m.height / 2 - 0.1, 0])
        lab_f = lab("full resolution", XL, WHITE)
        lab_o = lab("Spectral Tracing", XR, OURS)
        lt = max(lab_f.get_top()[1], lab_o.get_top()[1])
        for m_ in (lab_f, lab_o):
            m_.shift(UP * (lt - m_.get_top()[1]))

        TX = (-3.18, -0.48, 2.22)
        tabs = [tx(r.lab, 40, WHITE, bold=True).move_to([x, 3.5, 0]) for r, x in zip(runs, TX)]

        def tab_state():
            for j, tb in enumerate(tabs):
                tb.set_color(WHITE if j == st["i"] else DIM)

        def view_side(arm):
            m = st["mode"]
            if m == "run":
                return cur().mf if arm == "f" else cur().side_ours(cur().t(V.get_value()))
            p, q = prev(), cur()
            if m == "zoom":
                return p.mf                       # the finished image: the old full size, now a quarter of the new
            return q.mf if arm == "f" else int(q.sides[0]) // 2

        def counter(arm, x, c):
            def f():
                m = view_side(arm)
                return tx(f"{m * m:,} of {cur().mf ** 2:,} tokens", 24, c).move_to([x, BOT - 0.28, 0])
            return always_redraw(f)
        cf = counter("f", XL, WHITE)
        co = counter("o", XR, OURS)

        BY, BH = BOT - 0.72, 0.12

        def bar(x, arm, col_):
            back = RoundedRectangle(width=S, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                    fill_opacity=1).move_to([x, BY, 0])

            def fill():
                if st["mode"] != "run" or st["poster"]:
                    return VGroup()
                r = cur()
                t = r.t(V.get_value())
                end = r.full if arm == "f" else r.total
                ww = S * min(t, end) / r.full
                if ww < 1e-3:
                    return VGroup()
                return RoundedRectangle(width=ww, height=BH, corner_radius=min(BH / 2, ww / 2), stroke_width=0,
                                        fill_color=col_, fill_opacity=1).move_to([x - S / 2 + ww / 2, BY, 0])

            def sec():
                if st["mode"] != "run" or st["poster"]:
                    return VGroup()
                r = cur()
                t = r.t(V.get_value())
                end = r.full if arm == "f" else r.total
                done = t >= end - 1e-9
                ww = S * min(t, end) / r.full
                m = tx(secs(min(t, end)), 22, col_ if done else GREY_B, bold=done)
                xr = max(x - S / 2 + ww, x - S / 2 + m.width)
                return m.move_to([xr, BY - 0.27, 0], aligned_edge=RIGHT)
            return VGroup(back, always_redraw(fill), always_redraw(sec))
        bf = bar(XL, "f", WHITE)
        bo = bar(XR, "o", OURS)

        tab_state()
        self.add(fr_f, fr_o, gf, go, lab_f, lab_o, *tabs, cf, co, bf, bo)

        # poster (the finished 1K run with its two final images), then rewind and play
        self.wait(0.5)
        self.play(V.animate.set_value(0.0), F.animate.set_value(0.0), run_time=0.4, rate_func=smooth)
        st["poster"] = False
        self.wait(0.15)
        big, broken = None, None
        for i, r in enumerate(runs):
            if i > 0:
                # the finished images shrink to half their side (the old full size is a quarter of the new one),
                # then the new run enters: the full frame for full res, 32 x 32 tokens for ours
                self.play(FadeOut(big), run_time=0.2)
                st["i"] = i
                st["mode"] = "zoom"
                tab_state()
                Zt.set_value(0.0)
                self.play(Zt.animate.set_value(1.0), run_time=0.4, rate_func=linear)
                st["mode"] = "enter"
                Et.set_value(0.0)
                self.play(Et.animate.set_value(1.0), run_time=0.4, rate_func=linear)
                V.set_value(0.0)
                F.set_value(0.0)
                st["mode"] = "run"
            self.play(V.animate.set_value(r.VA), run_time=r.VA, rate_func=linear)
            self.play(V.animate.set_value(r.VE), run_time=r.VE - r.VA, rate_func=linear)
            self.play(F.animate.set_value(1.0), run_time=XF, rate_func=linear)
            big = tx(f"{r.spd:.1f}× faster", 40, SPD_C, bold=True).move_to([XR, BY - 0.85, 0])
            tsp = tx(f"{r.spd:.1f}×", 28, SPD_C, bold=True).next_to(tabs[i], RIGHT, buff=0.16, aligned_edge=DOWN)
            anims = [FadeIn(big, scale=1.15), FadeIn(tsp)]
            if r.r == "4k":
                gf.clear_updaters()             # frozen on the final image
                broken = VGroup(SurroundingRectangle(gf, color=RED, stroke_width=6, buff=0.0),
                                on_corner(badge("broken generation", 22, RED), gf, DR))   # bottom right: keeps the repeat visible
                anims += [Create(broken[0]), FadeIn(broken[1])]
            self.play(*anims, run_time=0.35)
            self.wait(0.5)

        avg = VGroup(tx(f"average of {meta['common']} prompts", 20, GREY_B),
                     tx("    ".join(f"{r.lab} {r.mean:.2f}×" for r in runs), 22, GREY_B)) \
            .arrange(DOWN, buff=0.08).move_to([XL, BY - 0.85, 0])
        self.play(FadeIn(avg), run_time=0.3)
        self.wait(1.2)
