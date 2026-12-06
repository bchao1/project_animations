"""Spectral Tracing X clip M4_Trace, v8 (2026-12-06): Gordon's post 5/9, token grid drawn to scale.

Post text: the estimator infers power at the current latent's Nyquist frequency from the already-clean low frequencies;
when it rises above the noise, the latent grows by a few tokens.

v8 changes from x_clips_m4_v7.py (coordinator, after Brian's E11 v7 review, 2026-12-06):
- The left token grid is drawn to scale: every token has one physical size (1/128 of the frame side), so the grid is a
  centred square of side (n/2) / 128 of a dashed full-size frame (area on screen = tokens). At each grow verdict the
  square grows with the latent edge while it re-tiles by the same uniform resample as v7 (new tiles open as
  zero-width rows and columns spread evenly, never at an edge; the colors are recomputed from the same x0-hat so the
  content stays in place). It starts at 32 x 32 = 1/4 of the frame side.
- Tile gaps fade out when a tile is under about 3 px (0.2 of the tile at >= 4 px, 0 at <= 2.5 px; at 1080p a tile
  is 4.2 px, so the gaps stay).
- End: after the last step the 128 x 128 grid crossfades (0.3 s) to the real final image, which holds 1.5 s. The first
  frame (the poster) is that final image; the rewind crossfades back to the grid.
- Test panel, spectrogram, counters and verdict text are v7's.

Data and sources (as v7):
- data/e12_rule.json (precompute_e12.py): per step the latent side n, measured rings, estimate, noise floor at the
  next step, keep / grow and the new side.
- data/capture_v3/14/x0_<step>_n<side>.png: our x0-hat per step of the same run (sides asserted against
  e12_rule.json and data/sfs_v3.npz ours_14); data/capture_v3/14/final.png: the final image.
- Tokens = (n / 2)² for a latent of side n; full res n = 256 -> 16,384 tokens.

    ./render_clips.sh l x_clips_m4_v8.py M4_Trace    (480p15)
    ./render_clips.sh h x_clips_m4_v8.py M4_Trace    (1080p60, copied to clips/M4_Trace.mp4)
"""
import os
import re
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, data, M4 data)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)


from x_clips_m4_v7 import integral, tile_colors, even, morph_edges, raster_e, px_of   # noqa: E402,F401  (v7 engine)
from x_explainers_e11_v8 import grid_px, morph_px, img_px, canvas, live, sm               # noqa: E402  (v8 helpers)


# ================================================================== M4 trace, v7
def x0_paths(idx):
    d = os.path.join(CAP, str(idx))
    out = {}
    for f in os.listdir(d):
        mm = re.match(r"x0_(\d+)_n(\d+)\.png$", f)
        if mm:
            out[int(mm.group(1))] = (os.path.join(d, f), int(mm.group(2)))
    return out


class M4_Trace(Scene):
    """v8: v7 with the left token grid drawn to scale in a dashed full-size frame and the final image at the end."""

    def construct(self):
        sides = np.array([M4_ST[i]["n"] if i in M4_ST else NF for i in range(N)])
        assert (sides == np.asarray(Z["ours_14"])).all()            # the rule data follows the stored schedule
        X0 = x0_paths(RUN)
        assert all(X0[k][1] == sides[k] for k in range(N))          # the x0-hat frames are the same run
        FIN = os.path.join(CAP, str(RUN), "final.png")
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
        t = ValueTracker(T_END - 1e-6)
        hold = ValueTracker(1.0)        # v7: opens on the finished run (the poster), then rewinds
        rew = [False]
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

        # ---- left (v7): the token grid over the x0-hat, uniform morph at each grow
        X = ValueTracker(1.0)          # v8: grid -> final image crossfade (1 on the poster and in the hold)

        def grid_fn(P):
            k, g, h = state()
            if h:
                x = sm(X.get_value())
                gr = grid_px(FIN, R, P)
                return gr if x <= 0 else (1 - x) * gr + x * img_px(FIN, P)
            m1 = int(sides[k]) // 2
            if kind(k) == "grow" and g >= 0.7:
                m2 = int(M4_ST[k]["next"]) // 2
                e = edge_at(k, g)
                u = (e - m1) / (m2 - m1)
                return canvas(P, e / R, lambda p: morph_px(X0[k][0], m1, m2, u, p))
            return canvas(P, m1 / R, lambda p: grid_px(X0[k][0], m1, p))
        frame = DashedVMobject(Square(W, stroke_color=GREY_B, stroke_width=1.5).move_to(IMC), num_dashes=56,
                               dashed_ratio=0.5).set_stroke(opacity=0.55)
        im = live(W, IMC, grid_fn)
        lt_im = tx("token grid", 24).move_to([IMC[0], TY, 0])

        def side_now():
            k, g, h = state()
            if h:
                return R
            return int(M4_ST[k]["next"]) // 2 if kind(k) == "grow" and g >= 0.7 else int(sides[k]) // 2

        def count():
            m = side_now()
            return VGroup(tx(f"{m * m:,} of {TOK(NF):,} tokens", 24, AMB), tx(f"{m} × {m}", 20, GREY_B)) \
                .arrange(DOWN, buff=0.08).move_to([IMC[0], PY - W / 2 - 0.18, 0], aligned_edge=UP)
        cnt = always_redraw(count)

        # ---- middle: this step's test (linear frequency 0..128 across, ln power up); v6 code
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
            if rew[0]:
                pass                            # v7: rewinding at the start, only the latent edge moves
            elif h or kd == "full":
                verdict, vc = "full size", GREY_B
            elif kd == "early":
                verdict, vc = "too noisy to read yet", GREY_B
            else:
                pr = M4_ST.get(k - 1) if k > 0 and "line" in M4_ST.get(k - 1, {}) else None
                u0 = ease(clamp(g / (0.16 if kd == "grow" else 0.45), 0, 1)) if pr else 1.0
                mix = lambda a, b: a + (b - a) * u0                                        # noqa: E731
                fl = mix(pr["floor"], s["floor"]) if pr else s["floor"]
                yf = yP(fl)
                G.add(Rectangle(width=W, height=max(yf - o[1], 1e-3), stroke_width=0, fill_color=NOISE_C, fill_opacity=0.12)
                      .move_to([PC[0], (yf + o[1]) / 2, 0]),
                      Line([o[0], yf, 0], [o[0] + W, yf, 0], color=NOISE_C, stroke_width=3),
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
                if u0 >= 1 and (kd == "keep" or g > 0.18):
                    pc = [xF(wc), yP(s["P"]), 0]
                    G.add(Dot(pc, radius=0.09, color=OURS) if up else
                          VGroup(Dot(pc, radius=0.085, color=BLACK), Circle(radius=0.085, color=WHITE, stroke_width=3).move_to(pc)))
                if kd == "grow" and g > 0.35:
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
                    m2 = s["next"] // 2
                    verdict, vc = f"above the floor: grow to {m2} × {m2}", OURS
            if not h and e < R:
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

        # ---- right: the spectrogram, filled step by step, with the traced latent edge; v6 code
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
            G = VGroup(Polygon(*mask, stroke_width=0, fill_color="#1E1E1E", fill_opacity=0.88))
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

        sp.set_pixels(upto=N - 1)
        last["k"] = N - 1
        self.add(frame, im, lt_im, cnt, pst, axes, tm, lt_test, key, sp.im, trc, frame_c, sax, lt_sp, stp)
        self.wait(0.8)                                   # poster: the finished run (final image)
        self.play(X.animate.set_value(0.0), run_time=0.25, rate_func=linear)
        hold.set_value(0.0)
        rew[0] = True
        self.play(t.animate.set_value(0.0), run_time=0.6, rate_func=smooth)
        rew[0] = False
        self.wait(0.1)
        self.play(t.animate.set_value(T_END - 1e-6), run_time=T_END, rate_func=linear)
        hold.set_value(1.0)
        self.play(X.animate.set_value(1.0), run_time=0.3, rate_func=linear)   # v8: the real final image
        self.wait(1.5)
