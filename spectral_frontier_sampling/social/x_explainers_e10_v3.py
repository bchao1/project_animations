"""Spectral Tracing X clip E10_WallSchedules, v3 (2026-12-06). New clip; E10_Schedules (x_explainers_v6.py) stays as is.

Brian: keep the opening of C8_Coastlines (a wall of 24 real images that turns into 24 spectrograms with their frontier
curves), then hand off into E10's content (each image with its own schedule and its own measured speedup), ending on
E10's wide bundle of 1000 schedules. C8's own ending (24 frontiers in one tight bundle) is dropped.

Beats (1080p60):
  0.0 -  0.8  poster: the wall of 24 images (C8 layout), colour bar under each, "24 images", smooth -> detailed key
  0.8 -  1.7  each image becomes its spectrogram (step across, frequency up)
  1.9 -  3.7  each image's spectral frontier is traced over the 50 steps, all at once
  4.1 -  5.0  handoff: the mooncakes tile (Brian's Fig. S5 smooth pick, 68631, which is also one of E10's 1000 images)
              flies out to E10's image slot and grows (drawn on top); the other 23 tiles, the count and the key
              leave
  5.0 -  5.9  E10's axes come in; its frontier line becomes its schedule (amber, on E10's plot) while the spectrogram
              turns back into the image; then its colour rim, its speedup (purple) and the key under the image
  6.8 - 14.0  E10: one image after another, faster and faster, each adding its own schedule and speedup (E10's
              exponential reveal, from image 2 on, 7.2 s; E10 had 11 s)
 14.0 - 18.5  the image leaves; the 1000 schedules move to the centre; E10's title and key; hold

No growing token grid is shown (Brian's 2026-12-06 grid-resampling rule does not apply).

Numbers and sources (all from the files the original scenes read):
- Wall (C8): the 24 images, their spectra, band powers and colours via x_concepts_d_v1._images(): data/sfs_v3.npz P_<idx>
  for the 7 capture prompts and project_website_viz/static/viz/viz_data.js samples[].P / band for the page's 19
  examples. Frontier = last ring of the run of rings with SNR = (1 - sigma)^2 P / sigma^2 > delta = 0.01 from ring 1,
  with the paper's shared 2K sigmas (x_concepts_d_v1._front_run). Colour = grad_col of the band power rank in the
  1000 band powers of data/dist_atv2/all.npz (the same rank E10 uses).
- E10 part: data/dist_atv2/all.npz (sides per step = schedule, total_full / total_ours = speedup over full res, band
  = colour) and data/dist_atv2/meta.json (E10's fixed shuffled order), via x_explainers_v6._dist(). The handoff image
  68631 comes first; the other 999 follow in E10's order, so the end bundle is exactly E10's 1000 schedules. Its
  speedup (5.1x) is all.npz total_full / total_ours for 68631 (viz_data.js gives 70.3 s / 13.7 s = 5.1x too).
- Images: the wall uses the C8 thumbnails; the big handoff image is data/dist_atv2/68631_720.jpg; the rest as E10.

    ./render_clips.sh l x_explainers_e10_v3.py E10_WallSchedules    (480p15)   or h (1080p60, copied to clips/)
"""
import json
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, data, colours)
from x_clips_v6 import SOC          # noqa: E402,F811
from x_concepts_d_v1 import _images, _front_run, tile_spec_px, stair_pts, poly, grad_col, grad_bar   # noqa: E402
from x_explainers_v6 import _dist, DIST                                                            # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

HAND = 68631            # Brian's Fig. S5 smooth pick (mooncakes on orange): on the wall (s5-68631) and in E10's 1000
BIGPX = 400             # pixel size of the handoff tile's spectrogram and image (same size, so they can blend)


class E10_WallSchedules(Scene):
    def construct(self):
        # ------------------------------------------------------------ data
        ims, _ = _images()
        n = len(ims)
        meta, z, pos, tails = _dist()
        b1000 = np.sort(z["band"])
        rank = lambda v: np.searchsorted(b1000, v) / (len(b1000) - 1)   # noqa: E731
        cols_ = [grad_col(rank(r[3])) for r in ims]
        fronts = [_front_run(r[2]) for r in ims]
        j0 = [r[0] for r in ims].index(f"s5-{HAND}")
        order = json.load(open(os.path.join(DIST, "meta.json")))["order"]
        order = [HAND] + [i for i in order if i != HAND]
        colof = lambda v: grad_col(rank(v))                              # noqa: E731

        # ------------------------------------------------------------ the wall (C8 layout)
        NC, NR, S, G = 8, 3, 1.42, 0.24
        GW, GH = NC * S + (NC - 1) * G, NR * S + (NR - 1) * G
        GC = np.array([0, 0.45, 0])
        cen = [GC + np.array([-GW / 2 + S / 2 + (j % NC) * (S + G), GH / 2 - S / 2 - (j // NC) * (S + G), 0]) for j in range(n)]
        th_px = [to_rgba(load_px(r[1], 150)).astype(float) for r in ims]
        sp_px = [tile_spec_px(r[2]).astype(float) for r in ims]
        tiles = Group()
        for j in range(n):
            m = ImageMobject(th_px[j].astype(np.uint8))
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            m.height = S
            m.move_to(cen[j])
            tiles.add(m)
        bars = VGroup(*[Rectangle(width=S, height=0.06, stroke_width=0, fill_color=cols_[j], fill_opacity=1)
                        .move_to(cen[j] + DOWN * (S / 2 + 0.09)) for j in range(n)])
        cnt = tx(f"{n} images", 26, AMB, bold=True)
        keyw = VGroup(tx("smooth", 22, grad_col(0), bold=True), grad_bar(2.0, 0.18), tx("detailed", 22, grad_col(1), bold=True)) \
            .arrange(RIGHT, buff=0.12)
        VGroup(cnt, keyw).arrange(RIGHT, buff=0.8).move_to([0, GC[1] - GH / 2 - 0.75, 0])
        self.add(tiles, bars, cnt, keyw)
        self.wait(0.8)

        a = ValueTracker(0.0)
        for j, m in enumerate(tiles):
            m.add_updater(lambda m, dt, j=j: setattr(m, "pixel_array", ((1 - a.get_value()) * th_px[j] + a.get_value() * sp_px[j]).astype(np.uint8)))
        self.play(a.animate.set_value(1.0), run_time=0.9, rate_func=smooth)
        for m in tiles:
            m.clear_updaters()
        self.wait(0.2)

        k = ValueTracker(0.0)

        def tline(j, upto, sw=2.6):
            o = cen[j] - np.array([S / 2, S / 2, 0])
            ys = np.minimum(fronts[j][:upto], NF // 2) / (NF // 2)
            pts = stair_pts(o, S * upto / N, S, ys)
            return VGroup(poly(pts, WHITE, sw + 2.4), poly(pts, BLACK, sw))
        tr = always_redraw(lambda: VGroup(*[tline(j, max(1, int(round(k.get_value())))) for j in range(n)]))
        self.add(tr)
        self.play(k.animate.set_value(N), run_time=1.8, rate_func=linear)
        tr.clear_updaters()
        self.wait(0.4)

        # ------------------------------------------------------------ E10 layout (as x_explainers_v6.E10_Schedules)
        IM = np.array([-4.55, 0.35, 0])
        IMH = 3.4
        geo = {"o": np.array([-1.6, -2.45, 0]), "w": 7.6, "h": 5.0}

        def P(kk, nn, g):
            return g["o"] + np.array([kk / N * g["w"], (nn - 64) / (256 - 64) * g["h"], 0])

        def stairs(sides, col_, sw, op, g=geo):
            pts = []
            for kk in range(N):
                a_, b_ = P(kk, sides[kk], g), P(kk + 1, sides[kk], g)
                if pts:
                    pts.append(a_)
                pts += [a_, b_]
            return VMobject(stroke_color=col_, stroke_width=sw, stroke_opacity=op).set_points_as_corners(pts)

        o, w, h = geo["o"], geo["w"], geo["h"]
        ax_l = VGroup(Line(o, o + RIGHT * w, color=GREY_B, stroke_width=2), Line(o, o + UP * h, color=GREY_B, stroke_width=2))
        ax_t = VGroup(tx("step →", 22, GREY_B).next_to(o + RIGHT * w / 2, DOWN, buff=0.15),
                      tx("latent size →", 22, GREY_B).rotate(PI / 2).next_to(o + UP * h / 2, LEFT, buff=0.2))
        lines = [stairs(z["sides"][pos[i]], colof(meta[i]["band"]), 1.4, 0.0) for i in order]
        cloud = VGroup(*lines)
        key_e = VGroup(tx("smooth", 20, grad_col(0), bold=True), grad_bar(1.6, 0.16), tx("detailed", 20, grad_col(1), bold=True)) \
            .arrange(RIGHT, buff=0.12).next_to(IM + DOWN * 1.7, DOWN, buff=0.75)

        # ------------------------------------------------------------ handoff: one tile flies out and becomes E10's first image
        tile = tiles[j0]
        trj = tr[j0]
        rest = Group(*[tiles[j] for j in range(n) if j != j0], *[tr[j] for j in range(n) if j != j0], bars)
        spec_big = tile_spec_px(ims[j0][2], H=BIGPX, colw=BIGPX // N).astype(float)
        img_big = to_rgba(load_px(os.path.join(DIST, f"{HAND}_720.jpg"), BIGPX)).astype(float)
        tile.pixel_array = spec_big.astype(np.uint8)
        tile.height = S
        tile.move_to(cen[j0])
        self.add(cloud)
        self.add_foreground_mobjects(tile, trj)                          # it flies over the other (fading) tiles
        self.play(Group(tile, trj).animate.scale(IMH / S, about_point=cen[j0]).shift(IM - cen[j0]),
                  FadeOut(rest), FadeOut(cnt), FadeOut(keyw), run_time=0.9)
        self.remove_foreground_mobjects(tile, trj)
        self.add(tile, trj)

        i0 = order[0]
        top0 = stairs(z["sides"][pos[i0]], OURS, 5, 1.0)
        b = ValueTracker(0.0)
        tile.add_updater(lambda m, dt: setattr(m, "pixel_array", ((1 - b.get_value()) * spec_big + b.get_value() * img_big).astype(np.uint8)))
        self.play(ReplacementTransform(trj, top0), b.animate.set_value(1.0), FadeIn(ax_l), FadeIn(ax_t), run_time=0.9, rate_func=smooth)
        tile.clear_updaters()
        rim0 = SurroundingRectangle(tile, buff=0, color=colof(meta[i0]["band"]), stroke_width=4)
        lab0 = tx(f"{meta[i0]['spd']:.1f}× faster than full res", 22, SPD_C, bold=True).next_to(IM + DOWN * 1.7, DOWN, buff=0.2)
        lines[0].set_stroke(opacity=0.95, width=2.2)
        self.play(Create(rim0), FadeIn(lab0), FadeIn(key_e), run_time=0.3)   # the key comes back once the line has landed
        self.wait(0.6)

        # ------------------------------------------------------------ E10: one image after another, faster and faster
        cache = {}

        def px(i):
            if i not in cache:
                hp = os.path.join(DIST, "hi", f"{i}.jpg")
                cache[i] = to_rgba(load_px(hp if os.path.exists(hp) else os.path.join(DIST, "thumb", f"{i}.jpg"), 384))
            return cache[i]
        NT, T = len(order), 8.0
        t0 = T * np.log(1.999) / np.log(NT)                                  # image 1 was shown in the handoff
        tt = ValueTracker(t0)
        n_of = lambda: int(min(NT, max(1, np.floor(NT ** (tt.get_value() / T)))))   # noqa: E731
        shown = [1]

        def reveal(m, dt):
            nn = n_of()
            for j in range(shown[0], nn):
                lines[j].set_stroke(opacity=0.95 if j < 12 else 0.7, width=2.2 if j < 12 else 1.4)
            shown[0] = max(shown[0], nn)
        cloud.add_updater(reveal)
        im = tile
        im.add_updater(lambda m, dt: setattr(m, "pixel_array", img_big.astype(np.uint8) if n_of() == 1 else px(order[n_of() - 1])))
        rim = always_redraw(lambda: SurroundingRectangle(im, buff=0, color=colof(meta[order[n_of() - 1]]["band"]), stroke_width=4))
        lab = always_redraw(lambda: tx(f"{meta[order[n_of() - 1]]['spd']:.1f}× faster than full res", 22, SPD_C, bold=True)
                            .next_to(IM + DOWN * 1.7, DOWN, buff=0.2))
        top = always_redraw(lambda: stairs(z["sides"][pos[order[n_of() - 1]]], OURS, 5, 1.0))
        self.remove(rim0, lab0, top0)
        self.add(rim, lab, top)
        self.play(tt.animate.set_value(T), run_time=T - t0, rate_func=linear)
        for m in (cloud, im):
            m.clear_updaters()
        reveal(cloud, 0)
        self.remove(rim, lab, top)
        im.orig_alpha_pixel_array = im.pixel_array[:, :, 3].copy()     # the tile was built at 150 px; its pixels are 384 px now
        self.play(FadeOut(im), FadeOut(key_e), *[ln.animate.set_stroke(opacity=0.7, width=1.4) for ln in lines[:12]], run_time=0.4)

        # ------------------------------------------------------------ E10's end: the plot at its own size, centred
        head = VGroup(tx("every image traces its own schedule", 32, WHITE, bold=True),
                      VGroup(tx("smooth", 22, grad_col(0), bold=True), grad_bar(2.0, 0.2), tx("detailed", 22, grad_col(1), bold=True))
                      .arrange(RIGHT, buff=0.12)).arrange(RIGHT, buff=0.6).move_to([0, 3.4, 0])
        plot = VGroup(ax_l, ax_t, cloud)
        plot.generate_target()
        c0 = ax_l.get_center()
        plot.target.shift(np.array([-c0[0], -0.3 - c0[1], 0]))
        self.play(MoveToTarget(plot), run_time=1.0)
        self.play(FadeIn(head), run_time=0.5)
        self.wait(2.6)
