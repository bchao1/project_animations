"""Spectral Tracing X clip M1G_Gallery, v2 (2026-12-06): poster fix. The v6 render stays under media/videos/x_clips_v6/.

Brian: v6 opens on tiny grey noise squares, a weak poster. v2 opens on the finished wall (all 12 images done, each
with its final latent size and its measured time) for 0.5 s, then rewinds in 0.9 s to the start and runs exactly as
v6 from there. Nothing else changes.

Beats (1080p60):
  0.0 - 0.5   poster: 2K row (6 images) over 4K row (6 images), all finished, "n²" and the final time under each
  0.5 - 1.4   rewind: the 2K clocks run back to 0, fast at first (images shrink back to noise, bars empty), while the
              2K row moves into v6's 3 x 2 grid; the 4K row and its label fade out in the first 0.36 s

The latent images grow by uniform rescaling (the whole x_t image resamples, content stays in place), as in v6; no
rows or columns are added at an edge, so Brian's 2026-12-06 grid rule needs no change here.
  1.4 - end   v6's M1G_Gallery unchanged (2K run, dip to black, 4K run)

Numbers and sources: the same as x_clips_v6.M1G_Gallery. data/m1g/meta.json (per image: sides per step, text_s,
wall_s, total_s; cache written by precompute_m1g.py), step times from the FLOP fit to
experiments/klein_innovation_aesthetic4k/results/flops_per_step.json (x_clips_v6._flop_fit), x_t frames and finals
in data/m1g/<key>/. The poster shows each image's final state of that same run (final side, total_s).

    ./render_clips.sh l x_clips_m1g_v2.py M1G_Gallery     (480p15)   or h (1080p60, copied to clips/)
"""
import json
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, data, colours)
from x_clips_v6 import SOC, M1G, M1G_SETS, GROW_S, REST_S, GArm, _flop_fit   # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

# v6 layout
S6, XS, YS = 2.75, (-2.15, 1.45, 5.05), (1.95, -1.75)
HEAD6 = np.array([-5.75, 0.1, 0])
BH = 0.1
# poster layout: one row per resolution, 6 tiles each, the resolution label on the left (as v6)
SP, GP = 1.7, 0.25
XP = [-4.75 + SP / 2 + j * (SP + GP) for j in range(6)]
YP = (1.75, -1.6)
HEADX = -6.05


def tile(arm, T, nfull, cfun, sfun):
    """v6's image + bar + labels for one gallery sample, with the centre and the full size given as functions (so a
    layout tracker can move them). With cfun / sfun fixed at v6's values this draws exactly v6's tile."""
    im = ImageMobject(arm.fr[0])

    def upd(m, dt):
        a, n, _ = arm.state(T.get_value())
        m.pixel_array = a
        m.height = sfun() * n / nfull
        m.move_to(cfun())
    upd(im, 0)
    im.add_updater(upd)

    def back():
        c, S = cfun(), sfun()
        return RoundedRectangle(width=S, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                fill_opacity=1).move_to([c[0], c[1] - S / 2 - 0.2, 0])

    def fill():
        c, S = cfun(), sfun()
        by = c[1] - S / 2 - 0.2
        w = max(1e-3, S * arm.done(T.get_value()) / N)
        return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0,
                                fill_color=OURS, fill_opacity=1).move_to([c[0] - S / 2 + w / 2, by, 0])

    def lab():
        c, S = cfun(), sfun()
        by = c[1] - S / 2 - 0.2
        t = T.get_value()
        _, n, _ = arm.state(t)
        fin = t >= arm.total
        a = tx(f"{n}²", 20, AMB).move_to([c[0] - S / 2, by - 0.26, 0], aligned_edge=LEFT)
        b = tx(f"{min(t, arm.total):.1f} s", 22 if fin else 20, AMB if fin else WHITE,
               bold=fin).move_to([c[0] + S / 2, by - 0.26, 0], aligned_edge=RIGHT)
        return VGroup(a, b)
    return [im, always_redraw(back), always_redraw(fill), always_redraw(lab)]


def head_of(res, px):
    return VGroup(tx(res, 60, WHITE, bold=True), tx(px, 20, GREY_B)).arrange(DOWN, buff=0.15)


class M1G_Gallery(Scene):
    """v2: the finished 12-image wall as the poster, a quick rewind, then v6's M1G_Gallery unchanged."""

    def construct(self):
        meta = json.load(open(os.path.join(M1G, "meta.json")))
        fl = _flop_fit()
        sets = [(res, px, [GArm(k, meta, fl) for k in keys], nfull) for res, px, keys, nfull in M1G_SETS]

        # ---- poster: both sets finished, one row each
        lay = ValueTracker(0.0)                     # 0 = poster row, 1 = v6 grid (2K set only)
        res2, px2, arms2, nf2 = sets[0]
        T2 = ValueTracker(max(a.total for a in arms2))
        g2 = Group()
        for j, arm in enumerate(arms2):
            cp, cg = np.array([XP[j], YP[0], 0]), np.array([XS[j % 3], YS[j // 3], 0])
            cf = lambda cp=cp, cg=cg: (1 - lay.get_value()) * cp + lay.get_value() * cg     # noqa: E731
            sf = lambda: (1 - lay.get_value()) * SP + lay.get_value() * S6                    # noqa: E731
            g2.add(*tile(arm, T2, nf2, cf, sf))
        h2 = head_of(res2, px2)
        hp2 = np.array([HEADX, YP[0] - 0.25, 0])
        h2.move_to(hp2)

        res4, px4, arms4, nf4 = sets[1]
        T4 = ValueTracker(max(a.total for a in arms4))
        g4 = Group()
        for j, arm in enumerate(arms4):
            cp = np.array([XP[j], YP[1], 0])
            g4.add(*tile(arm, T4, nf4, lambda cp=cp: cp, lambda: SP))
        h4 = head_of(res4, px4).move_to([HEADX, YP[1] - 0.25, 0])
        self.add(g2, h2, g4, h4)
        self.wait(0.5)

        # ---- rewind: 2K clocks back to 0 and into v6's grid; the 4K row leaves (static, so it can fade)
        for m in g4:
            m.clear_updaters()
        h2.add_updater(lambda m: m.move_to((1 - lay.get_value()) * hp2 + lay.get_value() * HEAD6))
        # the clocks run back fast at first (rush_from), so the images are already small noise squares when they cross
        # each other on the way into the grid; the 4K row is gone in the first 40 % of the rewind
        quick = lambda t: smooth(min(1.0, 2.5 * t))                     # noqa: E731
        self.play(T2.animate(rate_func=rush_from).set_value(0.0), lay.animate(rate_func=smooth).set_value(1.0),
                  FadeOut(g4, shift=DOWN * 0.4, rate_func=quick), FadeOut(h4, shift=DOWN * 0.4, rate_func=quick), run_time=0.9)
        h2.clear_updaters()
        h2.move_to(HEAD6)

        # ---- from here exactly v6's M1G_Gallery (the 2K group above is v6's first group at lay = 1, T = 0)
        old = None
        for si, (res, px, arms, nfull) in enumerate(sets):
            if si == 0:
                T, g, head = T2, g2, h2
            else:
                T = ValueTracker(0.0)
                g = Group()
                for j, arm in enumerate(arms):
                    c = np.array([XS[j % 3], YS[j // 3], 0])
                    g.add(*tile(arm, T, nfull, lambda c=c: c, lambda: S6))
                head = head_of(res, px).move_to(HEAD6)
            new = Group(head, g)
            if old is not None:   # dip to black (v6): the frame updaters reset each image's opacity
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
                self.play(FadeIn(cover), run_time=0.35)
                self.remove(*old.get_family())
                self.add(new)
                self.bring_to_front(cover)
                self.play(FadeOut(cover), run_time=0.35)
                self.remove(cover)
            self.wait(0.6)
            t1 = max(a.ends[int(np.argmax(a.sides == nfull)) - 1] for a in arms)
            end = max(a.total for a in arms)
            self.play(T.animate.set_value(t1), run_time=GROW_S, rate_func=linear)
            self.play(T.animate.set_value(end), run_time=REST_S, rate_func=linear)
            self.wait(2.0)
            for m in g:
                m.clear_updaters()
            old = new
        self.wait(0.5)
