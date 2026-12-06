"""Spectral Tracing X clip E11_Resolution, v7 (2026-12-06): Brian's follow-up post 3/5 in the token-grid style of
concept clips C2/C3/C6 (engine from x_clips_m4_v7.py).

Post text: speedup grows with resolution: 1.4x at 1K, 4.7x at 2K, 6.5x at 4K on this prompt (58-prompt means
1.65x / 4.77x / 6.75x).

What you see: the tomato bassist (cinematic_v2 prompt 8) at 1K, then 2K, then 4K. Two token grids side by side, each
tile the block mean of that run's real x0-hat (clean estimate) at the current step:
- "full resolution": a fixed full-size grid, 64 x 64 = 4,096 tokens at 1K, 128 x 128 = 16,384 at 2K,
  256 x 256 = 65,536 at 4K (latent side n = 128 / 256 / 512, (n/2)² tokens).
- "Spectral Tracing": our grid along its real schedule at that resolution, growing by UNIFORM morphs (the grid
  re-tiles evenly to the new size, content stays in place; never a row or column added at an edge; Brian 2026-12-06).
  It starts at 32 x 32 = 1,024 tokens at every resolution.
Counters name the total ("N of 4,096 tokens"). Under each grid a bar runs on one wall clock per resolution, both on the
same axis (full width = the full-res time), so ours stops at 1/speedup of the width. The speedup (purple) appears
only after the full-res run finishes, under ours and next to its resolution tab at the top. Between resolutions the
full-res grid morphs to the 4x larger grid while ours drops back to 32 x 32. The end adds the 58-prompt means.

Numbers and sources:
- Speedups: data/res/meta.json walk["8"] full_s / total_s (measured total wall time incl. text encoder and decode,
  B200): 1K 12.41 / 9.05 = 1.37 -> "1.4×", 2K 70.42 / 15.10 = 4.66 -> "4.7×", 4K 702.3 / 107.8 = 6.51 -> "6.5×".
  Means: meta.json res[r]["mean"] (58 prompts shared by all three resolutions): 1.65 / 4.77 / 6.75.
- Our schedules: meta.json walk["8"]["sides"] (= the side in the x0-hat file names, asserted by precompute_res_x0.py).
- Full-res sides: meta.json res[r]["full"] = 128 / 256 / 512.
- Frames: data/res_x0/<res>_<arm>/x0_NN.jpg (precompute_res_x0.py, from the preview runs that precompute_res.py uses).
  The full-res panel shows the full-res run's own x0-hat (same prompt and seed; its picture differs a little from ours).
- Wall clock inside a run: ours' step times from the paper's FLOP model (x_clips_v6._flop_fit) scaled to the measured
  wall_s, after text_s (as v6); full res: 50 equal steps over its wall_s after its text_s (data/res_x0/meta_x0.json).
  Playback: ours' run (to total_s) is 1.4 s of video plus a short morph time per growth (0.08 s + 0.3 s per octave),
  the clock still running; then the rest of the full-res run in 0.8 s. The bars and seconds always show the real time.

    ./render_clips.sh l x_explainers_e11_v7.py E11_Resolution    (480p15)
    ./render_clips.sh h x_explainers_e11_v7.py E11_Resolution    (1080p60, copied to clips/E11_Resolution.mp4)
"""
import json
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors)
from x_clips_v6 import SOC, _flop_fit   # noqa: E402,F811
from x_clips_m4_v7 import grid_static, grid_morph, live_grid   # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

RESD = os.path.join(SOC, "data", "res")
RX = os.path.join(SOC, "data", "res_x0")
WALK_I = 8
RLAB = {"1k": "1K", "2k": "2K", "4k": "4K"}
A0, B0 = 1.4, 0.8                    # video s for ours' run without morphs; for the rest of the full-res run


def sm(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def secs(v):
    return f"{v:.0f} s" if v >= 60 else f"{v:.1f} s"


class Run:
    """one resolution: both arms' frames, real step times and the video -> real-time warp."""

    def __init__(self, r, meta, mx, fl):
        R = meta["res"][r]
        w = R["walk"][str(WALK_I)]
        self.r, self.lab = r, RLAB[r]
        self.mf = R["full"] // 2                                   # full-res grid side (tokens)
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

    def ours_grid(self, t, P):
        k = self.k_ours(t)
        if self.grow[k] and t < self.starts[k] + self.frac[k] * self.d[k]:
            u = (t - self.starts[k]) / (self.frac[k] * self.d[k])
            return grid_morph(self.po[k - 1], int(self.sides[k - 1]) // 2, int(self.sides[k]) // 2, sm(u), P)
        return grid_static(self.po[k], int(self.sides[k]) // 2, P)

    def full_grid(self, t, P):
        k = int(min(np.searchsorted(self.fends, t, side="right"), N - 1))
        return grid_static(self.pf[k], self.mf, P)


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
        V = ValueTracker(runs[0].VE)            # poster: the finished 1K run
        C = ValueTracker(0.0)                   # transition: content crossfade
        U = ValueTracker(0.0)                   # transition: grid morph

        def cur():
            return runs[st["i"]]

        def prev():
            return runs[st["i"] - 1]

        def tnow():
            return cur().t(V.get_value())

        def full_fn(P):
            m = st["mode"]
            if m == "run":
                return cur().full_grid(tnow(), P)
            p, q = prev(), cur()
            if m == "xfade":
                c = sm(C.get_value())
                return (1 - c) * grid_static(p.pf[-1], p.mf, P) + c * grid_static(q.pf[0], p.mf, P)
            return grid_morph(q.pf[0], p.mf, q.mf, sm(U.get_value()), P)

        def ours_fn(P):
            m = st["mode"]
            if m == "run":
                return cur().ours_grid(tnow(), P)
            p, q = prev(), cur()
            m1, m2 = int(p.sides[-1]) // 2, int(q.sides[0]) // 2
            if m == "xfade":
                c = sm(C.get_value())
                return (1 - c) * grid_static(p.po[-1], m1, P) + c * grid_static(q.po[0], m1, P)
            return grid_morph(q.po[0], m1, m2, sm(U.get_value()), P)

        gf = live_grid(S, CL, full_fn)
        go = live_grid(S, CR, ours_fn)

        def lab(s, x, c):
            m = tx(s, 28, c)
            return m.move_to([x, PY + S / 2 + 0.3 + m.height / 2 - 0.1, 0])
        lab_f = lab("full resolution", XL, WHITE)
        lab_o = lab("Spectral Tracing", XR, OURS)
        lt = max(lab_f.get_top()[1], lab_o.get_top()[1])
        for m_ in (lab_f, lab_o):
            m_.shift(UP * (lt - m_.get_top()[1]))

        # resolution tabs at the top: active white, others dim; the speedup joins each tab once earned
        TX = (-3.18, -0.48, 2.22)          # tab label centres; each tab + its speedup about 1.6 wide
        tabs = [tx(r.lab, 40, WHITE, bold=True).move_to([x, 3.5, 0]) for r, x in zip(runs, TX)]
        tab_sp = [None, None, None]

        def tab_state():
            for j, tb in enumerate(tabs):
                tb.set_color(WHITE if j == st["i"] else DIM)

        def view_side(arm):
            m = st["mode"]
            if m == "run":
                return cur().mf if arm == "f" else cur().side_ours(tnow())
            p, q = prev(), cur()
            if m == "xfade":
                return p.mf if arm == "f" else int(p.sides[-1]) // 2
            return q.mf if arm == "f" else int(q.sides[0]) // 2

        def total_now():
            return (prev().mf if st["mode"] == "xfade" else cur().mf) ** 2

        def counter(arm, x, c):
            def f():
                m = view_side(arm)
                return tx(f"{m * m:,} of {total_now():,} tokens", 24, c).move_to([x, BOT - 0.28, 0])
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
                t = tnow()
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
                t = tnow()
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
        self.add(gf, go, lab_f, lab_o, *tabs, cf, co, bf, bo)

        # poster (the finished 1K run, no clock yet), then rewind and play
        self.wait(0.5)
        self.play(V.animate.set_value(0.0), run_time=0.4, rate_func=smooth)
        st["poster"] = False
        self.wait(0.2)
        big = None
        for i, r in enumerate(runs):
            if i > 0:
                # transition: the speedup goes, both grids take the new run's first frame, then the full-res grid
                # re-tiles to the 4x larger grid while ours drops back to 32 x 32
                self.play(FadeOut(big), run_time=0.25)
                st["i"] = i
                st["mode"] = "xfade"
                tab_state()
                C.set_value(0.0)
                self.play(C.animate.set_value(1.0), run_time=0.3, rate_func=linear)
                st["mode"] = "morph"
                U.set_value(0.0)
                self.play(U.animate.set_value(1.0), run_time=0.6, rate_func=linear)
                V.set_value(0.0)
                st["mode"] = "run"
                self.wait(0.15)
            self.play(V.animate.set_value(r.VA), run_time=r.VA, rate_func=linear)
            self.play(V.animate.set_value(r.VE), run_time=r.VE - r.VA, rate_func=linear)
            big = tx(f"{r.spd:.1f}× faster", 40, SPD_C, bold=True).move_to([XR, BY - 0.85, 0])
            tab_sp[i] = tx(f"{r.spd:.1f}×", 28, SPD_C, bold=True).next_to(tabs[i], RIGHT, buff=0.16, aligned_edge=DOWN)
            self.play(FadeIn(big, scale=1.15), FadeIn(tab_sp[i]), run_time=0.35)
            self.wait(0.5)

        avg = VGroup(tx(f"average of {meta['common']} prompts", 20, GREY_B),
                     tx("    ".join(f"{r.lab} {r.mean:.2f}×" for r in runs), 22, GREY_B)) \
            .arrange(DOWN, buff=0.08).move_to([XL, BY - 0.85, 0])
        self.play(FadeIn(avg), run_time=0.3)
        self.wait(1.4)
