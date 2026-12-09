"""Spectral Tracing explainer E16_VideoTube, v1 (2026-12-07): spectral tracing on an autoregressive video model.

Brian (2026-12-07): "per-frame spectral growth for the autoregressive video results ... a 3D video tube ... at most 15 s".
One Self-Forcing 1080p video (MovieGen prompt 164, motorcycle stunt; arm `chunk`, 480p -> 720p -> 1080p) as a tube of its
21 latent frames along time. Chunks of 3 latent frames are made one after another, 4 steps each:
- every slice shows its noisy x_t at its grid size, then the clean frame;
- above every slice stands its spectrum (log power per frequency of that frame), coloured by the SNR of x_t at the step
  in the paper colours; it ends at the grid's Nyquist bin, so it grows with the grid;
- right, "keep or grow?": the last chunk's spectrum, its power at the 480p and 720p grid edges, and the noise floor of each
  step. An edge above the floor means it has left the noise, so the grid grows. This is the rule of the release
  (experiments/sf_chunk_benchmark, params/chunk_1080.json): k = first step with P(1 + P - delta) >= delta sigma^2 / (1 - sigma)^2.
- a row of mini staircases (grid size per step) fills in, one per chunk: chunks 2-4 stay at 480p for 3 steps, chunks
  5-7 pass through 720p (more detail in the frames before them);
- end: 1.63x faster than full resolution for this video (41.4 s / 25.4 s, B200, run p200/1080), 1.82x on average
  (200 videos, supp Sec. D).
The 3D layer (perspective, painter's order) is rendered by e16_tube.py into JPG frames; this scene plays them and draws
the text and the plot on top, all from one clock.

    python e16_tube.py l && ./render_clips.sh l x_explainers_e16.py E16_VideoTube      (480p15)
    python e16_tube.py h && ./render_clips.sh h x_explainers_e16.py E16_VideoTube      (1080p60, copied to clips/)
"""
import json
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403
from x_clips_v6 import SOC          # noqa: E402,F811
import e16_tube as T                # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

SPEC = T.spec()
SPEEDUP, MEAN_SPEEDUP = "1.63×", "1.82×"      # this video (p200/1080 results.jsonl, prompt 164); supp D_video.tex


def pstar(sigma, d=T.DELTA):
    """the power an edge needs at this step: P(1 + P - delta) = delta sigma² / (1 - sigma)² (the release rule)."""
    if sigma >= 1:
        return np.inf
    r = d * sigma ** 2 / (1 - sigma) ** 2
    return (-(1 - d) + np.sqrt((1 - d) ** 2 + 4 * r)) / 2


def now(t):
    """(chunk b, step k 0..3 or 4 = clean, time into the step) during generation, else None."""
    if t < T.T_GEN or t >= T.T_DONE:
        return None
    b = max(i for i in range(T.NB) if T.CH_T0[i] <= t)
    k = min(int((t - T.CH_T0[b]) / T.STEP_DUR[b]), 4)
    return b, k, t - T.step_t(b, k)


class E16_VideoTube(Scene):
    def construct(self):
        q = "1080p60" if config.pixel_height >= 1000 else "480p15"
        LD_ = os.path.join(T.OUTD, q)
        lay = json.load(open(os.path.join(LD_, "layer.json")))
        FW, FH = config.frame_width, config.frame_height
        to_xy = lambda p: np.array([(p[0] / lay["W"] - 0.5) * FW, (0.5 - p[1] / lay["H"]) * FH, 0])   # noqa: E731
        clock = ValueTracker(0.0)
        t_ = lambda: clock.get_value()                                                              # noqa: E731

        # ---- the 3D layer
        def frame_arr():
            i = int(np.clip(round(t_() * lay["fps"]), 0, lay["n"] - 1))
            from PIL import Image
            a = np.asarray(Image.open(os.path.join(LD_, f"{i:04d}.jpg")).convert("RGB"))
            return to_rgba(a)
        bg = ImageMobject(frame_arr())
        bg.width = FW
        bg.move_to(ORIGIN)
        bg.add_updater(lambda m, dt: setattr(m, "pixel_array", frame_arr()))
        self.add(bg)

        title = tx("one video, made chunk by chunk", 26).move_to([-2.35, 3.55, 0])
        ta = lay["anchors"]["time"]
        tp = to_xy(ta[0]) + 0.8 * (to_xy(ta[1]) - to_xy(ta[0]))      # under the arrow near its tip, clear of the chunk 7 label
        tlab = tx("time", 22, GREY_B).next_to(tp, DR, buff=0.08)
        self.add(title, tlab)

        # ---- the current chunk's label, under its front slice
        def chunk_label():
            s = now(t_())
            if s is None:
                return VGroup()
            b, k, _ = s
            g = T.grids(b)[min(k, 3)] if k < 4 else "full"
            pl, pr = (to_xy(p) for p in lay["anchors"]["chunk"][b])
            lab = VGroup(tx(f"chunk {b + 1}", 22), tx(T.RES[g] if k < 4 else "done", 22, AMB, bold=k < 4)).arrange(RIGHT, buff=0.16)
            # under the whole bottom edge of the front slice (its right end is the lower one in this view)
            return lab.move_to([pl[0], min(pl[1], pr[1]) - 0.2, 0], aligned_edge=UL)
        self.add(always_redraw(chunk_label))

        # ---- right: keep or grow?
        PW, PH = 3.7, 2.7
        PC = np.array([4.65, 0.55, 0])
        o = PC - np.array([PW / 2, PH / 2, 0])
        YL, YH = -2.0, 3.3
        xF = lambda w: o[0] + w / 68 * PW                                                         # noqa: E731
        yP = lambda v: o[1] + (np.clip(np.log10(v), YL, YH) - YL) / (YH - YL) * PH                  # noqa: E731
        TY = o[1] + PH + 0.42
        axes = VGroup(Line(o, o + RIGHT * PW, stroke_width=2, color=GREY_B), Line(o, o + UP * PH, stroke_width=2, color=GREY_B),
                      tx("frequency →", 20, GREY_B).next_to(o + RIGHT * PW / 2, DOWN, buff=0.4),
                      tx("power →", 20, GREY_B).rotate(PI / 2).next_to(o + UP * PH / 2, LEFT, buff=0.14),
                      tx("keep or grow?", 26).move_to([PC[0], TY, 0]))
        for w_, g in ((30, "low"), (45, "mid"), (68, "full")):
            axes.add(Line([xF(w_), o[1], 0], [xF(w_), o[1] - 0.07, 0], stroke_width=1.5, color=GREY_B),
                     tx(T.RES[g], 18, GREY_B).next_to([xF(w_), o[1] - 0.07, 0], DOWN, buff=0.05))
        VY = o[1] - 1.05

        def prev_curve(b):
            P = SPEC["final"][3 * (b - 1):3 * b].mean(0)     # the rule averages the last chunk's power over its 3 frames
            return P

        def test():
            t = t_()
            s = now(t)
            G = VGroup()
            if t < T.T_GEN - 0.01 or t >= T.T_DONE + 0.25:
                return G
            if s is None:
                s = (T.NB - 1, 4, 0.0)
            b, k, dt_ = s
            kk = min(k, 3)
            gr = T.grids(b)
            g = gr[kk]
            # past the current grid's edge: not in the grid
            xe = xF(T.NYQ[g])
            if xe < o[0] + PW - 1e-3:
                G.add(Rectangle(width=o[0] + PW - xe, height=PH, stroke_width=0, fill_color="#1E1E1E", fill_opacity=1)
                      .move_to([(xe + o[0] + PW) / 2, o[1] + PH / 2, 0]))
            for w_ in (30, 45):
                G.add(DashedLine([xF(w_), o[1], 0], [xF(w_), o[1] + PH, 0], color=GREY_D, stroke_width=1.5, dash_length=0.06))
            G.add(Line([xe, o[1], 0], [xe, o[1] + PH, 0], color=OURS, stroke_width=3))
            verdict, vc = "", WHITE
            if b == 0:
                verdict = f"first chunk, fixed start: {T.RES[g]}"
            else:
                P = prev_curve(b)
                pts = [[xF(w), yP(P[w]), 0] for w in range(1, 69)]
                G.add(VMobject(stroke_color=WHITE, stroke_width=2.5).set_points_smoothly(pts))
                G.add(tx("last chunk", 18, WHITE).set_stroke(BLACK, 4, background=True)
                      .next_to([xF(6), yP(P[6]), 0], RIGHT, buff=0.12))
                # the floor of this step, falling from the last step's level
                f1 = pstar(T.SIG[kk])
                f0 = pstar(T.SIG[kk - 1]) if kk > 0 else np.inf
                u = T.ease(min(dt_ / 0.14, 1.0)) if k < 4 else 1.0
                top = 10 ** YH
                lf = np.log10(min(f1, top)) if kk == 0 else np.log10(min(f0, top)) + u * (np.log10(min(f1, top)) - np.log10(min(f0, top)))
                yf = yP(10 ** lf)
                G.add(Rectangle(width=PW, height=max(yf - o[1], 1e-3), stroke_width=0, fill_color=NOISE_C, fill_opacity=0.12)
                      .move_to([PC[0], (yf + o[1]) / 2, 0]),
                      Line([o[0], yf, 0], [o[0] + PW, yf, 0], color=NOISE_C, stroke_width=3),
                      (tx("noise floor", 18, NOISE_C).set_stroke(BLACK, 4, background=True)
                       .next_to([o[0] + PW, yf, 0], DOWN, buff=0.07, aligned_edge=RIGHT).shift(LEFT * 0.08) if yf - o[1] > 0.4 else
                       tx("noise floor", 18, NOISE_C).set_stroke(BLACK, 4, background=True)
                       .next_to([o[0], yf, 0], UP, buff=0.07, aligned_edge=LEFT).shift(RIGHT * 0.3)))
                # the edges the rule reads (exact values of the run's plan)
                P30, P45 = T.PLAN[b][2]
                for w_, pv in ((30, P30), (45, P45)):
                    pc = [xF(w_), yP(pv), 0]
                    up = pv * (1 + pv - T.DELTA) >= T.DELTA * T.SIG[kk] ** 2 / (1 - T.SIG[kk]) ** 2 if kk > 0 else False
                    G.add(Dot(pc, radius=0.085, color=OURS) if up and u >= 1 else
                          VGroup(Dot(pc, radius=0.08, color=BLACK), Circle(radius=0.08, color=WHITE, stroke_width=3).move_to(pc)))
                if k < 4:
                    if kk > 0 and g != gr[kk - 1]:
                        verdict, vc = f"above the floor: grow to {T.RES[g]}", OURS
                    else:
                        verdict = f"below the floor: keep {T.RES[g]}" if kk > 0 else f"keep {T.RES[g]}"
                else:
                    verdict = "chunk done"
            if k >= 4:
                verdict, vc = "chunk done", GREY_B
            vt = tx(verdict, 24, vc, bold=True)
            vt.scale_to_fit_width(min(vt.width, PW + 0.9))
            G.add(vt.move_to([PC[0], VY, 0]))
            if k < 4:
                G.add(tx(f"step {k + 1} of 4", 20, GREY_B).move_to([PC[0], VY - 0.45, 0]))
            return G
        axes_on = always_redraw(lambda: axes.copy() if T.T_GEN - 0.01 <= t_() < T.T_DONE + 0.25 else VGroup())
        self.add(axes_on, always_redraw(test))

        # ---- every chunk's grid size per step, filled in as chunks finish
        RW, RH, RG = 0.38, 0.36, 0.17
        R0 = np.array([PC[0] - (7 * RW + 6 * RG) / 2, -3.45, 0])
        rlab = tx("grid size per step, chunk by chunk", 20, GREY_B).next_to(R0 + UP * (RH + 0.05), UP, buff=0.12, aligned_edge=LEFT)

        def stairs():
            t = t_()
            if t < T.T_GEN:
                return VGroup()
            G = VGroup(rlab.copy())
            for b in range(T.NB):
                x0 = R0[0] + b * (RW + RG)
                G.add(Line([x0, R0[1], 0], [x0 + RW, R0[1], 0], stroke_width=1.5, color=GREY_D),
                      tx(str(b + 1), 16, GREY_B).next_to([x0 + RW / 2, R0[1], 0], DOWN, buff=0.06))
                if t < T.CH_T0[b]:
                    continue
                kmax = min(int((t - T.CH_T0[b]) / T.STEP_DUR[b]), 3)
                pts = []
                for k in range(kmax + 1):
                    y = R0[1] + RH * T.SCALE[T.grids(b)[k]]
                    pts += [[x0 + k * RW / 4, y, 0], [x0 + (k + 1) * RW / 4, y, 0]]
                G.add(VMobject(stroke_color=OURS, stroke_width=3).set_points_as_corners(pts))
            return G
        self.add(always_redraw(stairs))

        # ---- end: the speedup
        def payoff():
            if t_() < T.T_DONE + 0.35:
                return VGroup()
            return VGroup(tx(SPEEDUP, 72, SPD_C, bold=True), tx("faster than full resolution", 26),
                          tx(f"{MEAN_SPEEDUP} on average over 200 videos", 22, SPD_C)).arrange(DOWN, buff=0.2).move_to([PC[0], 0.6, 0])
        self.add(always_redraw(payoff))

        self.play(clock.animate.set_value(T.TOTAL), run_time=T.TOTAL, rate_func=linear)
