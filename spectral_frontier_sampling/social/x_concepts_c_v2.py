"""Spectral Tracing concept clip C4_Goldilocks, v2 (2026-12-06). Storyboard: social/concepts_storyboard.md (C4 row).

Brian on v1 (2026-12-06): "the too small too big is not clear enough. The idea is that at a certain step there is a single
resolution that best explains the image. The too small and too big have to show clear artifacts and waste, where a toy
example is too conceptual." v1's "too small" was a nearest-neighbour downsample and its "too big" was synthetic noise.
v2 uses only real model output: the release sampler (cont_mode, 2K, FLUX.2 [klein] base 9B) on the Kyoto torii (cinematic
prompt 12, seed 7000012) and branches of the same run on a smaller and a larger grid, all noise-matched.

C4_Goldilocks  Three grids at step 41 of 50.
  too small   a run whose grid never passes 92 (2,116 tokens; it follows ours to 92 at step 28 and stays there; at steps 49
              and 50 it must grow 2x to 184, then to 256 to end at full size). Panel = its real x0-hat at step 41 on the
              92 grid, then its real final image: the gate characters come out garbled and the beams streak.
  just right  our real run (grid 166 at step 41, 6,889 tokens; 200 at step 42, 256 from step 43).
  too big     our state just before step 41, put on the full 256 grid by the sampler's own DCT paste, then run at 256 to
              the end. Panel = its real x0-hat at step 41 (the same picture as ours) and its real final (the same picture).
              The extra 16,384 - 6,889 = 9,495 tokens hold noise: the panel shows the band of the full-res sampler's own
              x_t at step 41 outside our 166 grid's DCT block, decoded by the VAE (contrast x3.5 around its mean so the
              static shows). That band is 99.85% seed noise (resid_frac 0.0015: |band - sigma z|^2 / |band|^2).
              One step on 256 takes 3.2x the time of a step on 166 (1.418 s vs 0.444 s, CFG, B200, this run's timers).
  Then all three run to step 50 (crossfade x0-hat 41 -> x0-hat 42 -> final; token counts change at the real grid
  changes), the failures fade and "just right" stays, at full view.
  Every panel shows a zoom on the same region (gate characters at upper left, 22% of the width, about native pixels);
  token boundary lines show the grid (one cell per 2 x 2 latent patch).

Data (all real, from scratch/c4_goldilocks_v2.py, PyTorchJob c4v2-torii2, 1 B200, 5 min, 2026-12-06 10:02-10:07 AM PT):
social/data/c4v2/
  ours_x0_40_n166.jpg, ours_x0_41_n200.jpg, ours_final.jpg            our run (schedule = data/capture_v3/12/rule.json, match)
  held_92_x0_40_n92.jpg, held_92_x0_41_n92.jpg, held_92_final.jpg     grid held at 92
  big_40_x0_40_n256.jpg, big_40_x0_41_n256.jpg, big_40_final.jpg      grid 256 from step 41
  fullres_hi_40.jpg                                                   band of the full-res run's x_t outside the 166 block
  meta.json   runs.<tag>.grid (grid per step), runs.<tag>.fwd_s (forward time per step), bands.fullres_40
Tokens: (n/2)^2 for a latent of side n (2 x 2 patches); full size n = 256 -> 16,384 tokens.
Not shown but in data/c4v2: held_64, held_110, late_92, late_110 (92 until step 40, then ours: characters still garbled),
one_<k>_<n> (one step on a smaller grid from our state), fullres run finals and x_t.

    ./render_clips.sh l x_concepts_c_v2.py C4_Goldilocks    (480p15)
    ./render_clips.sh h x_concepts_c_v2.py C4_Goldilocks    (1080p60, copied to clips/)
"""
import json
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (style helpers, colors)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

D4 = os.path.join(SOC, "data", "c4v2")
META = json.load(open(os.path.join(D4, "meta.json")))
FULL_TOK = TOK(NF)                   # 16,384
K = 40                               # x0 index 40 = step 41 of 50
BOX = (0.205, 0.045, 0.425, 0.265)   # zoom window (fractions of the image): gate characters, upper left
GAIN = 3.5                           # contrast of the decoded noise band (display only)


def fmt(v):
    return f"{int(v):,}"


def px_of(h):
    return max(8, int(round(h * config.pixel_height / config.frame_height)))


_PIL = {}


def pil(name):
    if name not in _PIL:
        from PIL import Image
        im = Image.open(os.path.join(D4, name)).convert("RGB")
        if name.endswith("_hi_40.jpg"):               # noise band: stretch around its mean so the static shows
            a = np.asarray(im, float)
            a = np.clip(128 + GAIN * (a - a.mean((0, 1))), 0, 255).astype(np.uint8)
            im = Image.fromarray(a)
        _PIL[name] = im
    return _PIL[name]


def view(name, px, z):
    """px x px view of an image, zoomed from the full frame (z = 0) to BOX (z = 1)."""
    from PIL import Image
    im = pil(name)
    s = im.size[0]
    e = z * z * (3 - 2 * z)
    b = [s * ((1 - e) * f + e * g) for f, g in zip((0, 0, 1, 1), BOX)]
    return np.asarray(im.resize((px, px), Image.BILINEAR, box=tuple(b)), float) / 255.0


def grid_lines(a, m, z, vis):
    """darken token boundaries of an m x m token grid inside the current view."""
    if vis <= 0:
        return a
    px = a.shape[0]
    e = z * z * (3 - 2 * z)
    x0, x1 = (1 - e) * 0 + e * BOX[0], (1 - e) * 1 + e * BOX[2]
    y0, y1 = (1 - e) * 0 + e * BOX[1], (1 - e) * 1 + e * BOX[3]
    cell = px / (m * (x1 - x0))
    al = vis * 0.6 * float(np.clip((cell - 3.0) / 9.0, 0, 1))
    if al <= 0:
        return a
    w = max(1, int(round(px / 420)))
    out = a.copy()
    for lo, hi, ax in ((x0, x1, 1), (y0, y1, 0)):
        ks = np.arange(np.ceil(lo * m), np.floor(hi * m) + 1)
        pos = ((ks / m - lo) / (hi - lo) * px).astype(int)
        for p in pos:
            sl = slice(max(0, p - w // 2), min(px, p - w // 2 + w))
            if ax == 1:
                out[:, sl] *= 1 - al
            else:
                out[sl, :] *= 1 - al
    return out


def smooth(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


class C4_Goldilocks(Scene):
    def construct(self):
        runs = {"small": "held_92", "ours": "ours", "big": "big_40"}
        grids = {}
        for k, tag in runs.items():
            r = META["runs"][tag]
            g = r["grid"]
            i0 = 50 - len(g)                                    # big_40 starts at index 40
            grids[k] = {i: g[i - i0] for i in range(i0, 50)}
        frames = {"small": ("held_92_x0_40_n92.jpg", "held_92_x0_41_n92.jpg", "held_92_final.jpg"),
                  "ours": ("ours_x0_40_n166.jpg", "ours_x0_41_n200.jpg", "ours_final.jpg"),
                  "big": ("big_40_x0_40_n256.jpg", "big_40_x0_41_n256.jpg", "big_40_final.jpg")}
        t_ours = META["runs"]["ours"]["fwd_s"][K]
        t_big = META["runs"]["big_40"]["fwd_s"][0]
        ratio = t_big / t_ours                                   # 3.2
        extra = FULL_TOK - TOK(grids["ours"][K])                 # 9,495

        z = ValueTracker(0.0)          # zoom
        gv = ValueTracker(0.0)         # token lines
        band = ValueTracker(0.0)       # too big: image -> noise band
        st = ValueTracker(float(K + 1))  # step position 41 .. 50 (50 = final)

        def content(k, px):
            s = st.get_value()
            f0, f1, f2 = frames[k]
            if s <= 42:
                t = smooth(s - 41)
                a = view(f0, px, z.get_value()) if t <= 0 else \
                    (1 - t) * view(f0, px, z.get_value()) + t * view(f1, px, z.get_value())
            else:
                t = smooth((s - 42) / 8)
                a = (1 - t) * view(f1, px, z.get_value()) + t * view(f2, px, z.get_value())
            if k == "big" and band.get_value() > 0:
                b = smooth(band.get_value())
                a = (1 - b) * a + b * view("fullres_hi_40.jpg", px, z.get_value())
            idx = min(int(np.floor(s)) - 1, 49)
            return grid_lines(a, grids[k][idx] // 2, z.get_value(), gv.get_value())

        S, Y = 512 * 8 / 1080, 0.05
        XS = {"small": -4.6, "ours": 0.0, "big": 4.6}
        S2, Y2 = 640 * 8 / 1080, 0.0
        grow = ValueTracker(0.0)

        def live(k):
            def geo():
                if k != "ours":
                    return S, np.array([XS[k], Y, 0])
                g = grow.get_value()
                return S + (S2 - S) * g, np.array([0, Y + (Y2 - Y) * g, 0])
            h, c = geo()
            m = ImageMobject(rgba(content(k, px_of(h))))
            m.height = h
            m.move_to(c)
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["linear"])

            def upd(mob, dt):
                hh, cc = geo()
                mob.pixel_array = rgba(content(k, px_of(hh)))
                mob.height = hh
                mob.move_to(cc)
            m.add_updater(upd)
            return m

        pans = {k: live(k) for k in ("small", "ours", "big")}
        labs = {k: tx(s, 28, OURS if k == "ours" else WHITE).next_to(pans[k], UP, buff=0.22)
                for k, s in (("small", "too small"), ("ours", "just right"), ("big", "too big"))}
        ltop = max(l.get_top()[1] for l in labs.values())
        for l in labs.values():
            l.shift(UP * (ltop - l.get_top()[1]))

        def cnt_mob(k, idx):
            return tx(f"{fmt(TOK(grids[k][idx]))} of {fmt(FULL_TOK)} tokens", 24, OURS).next_to(pans[k], DOWN, buff=0.22)
        cnts = {k: cnt_mob(k, K) for k in pans}
        step = tx(f"step {K + 1} of {N}", 22, DIM).move_to([0, 3.3, 0])

        def note(s, k, below):
            return tx(s, 22, RED).next_to(below, DOWN, buff=0.14)

        self.add(*pans.values(), *labs.values(), *cnts.values(), step)

        # 1. poster: the same step on three grids
        self.wait(1.6)
        # 2. zoom on the gate characters; token lines appear
        self.play(z.animate.set_value(1.0), gv.animate.set_value(1.0), run_time=1.6, rate_func=linear)
        n_small = note("blurred", "small", cnts["small"])
        self.play(FadeIn(n_small, shift=0.1 * UP), run_time=0.4)
        self.wait(0.8)
        # 3. too big: what the extra tokens hold
        self.play(band.animate.set_value(1.0), run_time=0.8, rate_func=linear)
        n_big = note(f"{fmt(extra)} extra tokens: noise", "big", cnts["big"])
        n_big2 = tx(f"{ratio:.1f}× the time per step", 22, RED).next_to(n_big, DOWN, buff=0.1)
        self.play(FadeIn(n_big, shift=0.1 * UP), run_time=0.4)
        self.play(FadeIn(n_big2, shift=0.1 * UP), run_time=0.4)
        self.wait(1.4)
        self.play(band.animate.set_value(0.0), FadeOut(n_big), FadeOut(n_big2), run_time=0.7, rate_func=linear)

        # 4. all three run to the end; counts follow the real grids (token lines fade so the finals show clean)
        self.play(FadeOut(n_small), gv.animate.set_value(0.0), run_time=0.4)
        cur = {k: (cnts[k], K) for k in pans}
        stp = step
        for s in range(K + 2, N + 1):                    # step 42 .. 50
            self.play(st.animate.set_value(float(s)), run_time=0.36, rate_func=linear)
            idx = s - 1
            new_s = tx(f"step {s} of {N}", 22, DIM).move_to(stp)
            self.remove(stp)
            self.add(new_s)
            stp = new_s
            for k in pans:
                m, i_old = cur[k]
                if grids[k][idx] != grids[k][i_old]:
                    nm = cnt_mob(k, idx)
                    self.remove(m)
                    self.add(nm)
                    cur[k] = (nm, idx)
        n_small2 = note("broken detail", "small", cur["small"][0])
        n_big3 = note("same picture", "big", cur["big"][0])
        self.play(FadeIn(n_small2, shift=0.1 * UP), FadeIn(n_big3, shift=0.1 * UP), run_time=0.4)
        self.wait(1.8)

        # 5. zoom out; the failures fade; "just right" stays
        self.play(z.animate.set_value(0.0), run_time=1.1, rate_func=linear)
        lab_t = labs["ours"].copy().move_to([0, Y2 + S2 / 2 + 0.22 + labs["ours"].height / 2, 0])
        c_o = cur["ours"][0]
        cnt_t = c_o.copy().move_to([0, Y2 - S2 / 2 - 0.22 - c_o.height / 2, 0])
        for k in ("small", "big"):
            pans[k].clear_updaters()
        self.play(*[FadeOut(m) for m in (pans["small"], pans["big"], labs["small"], labs["big"], cur["small"][0],
                                         cur["big"][0], n_small2, n_big3, stp)],
                  grow.animate.set_value(1.0), Transform(labs["ours"], lab_t), Transform(c_o, cnt_t), run_time=1.0)
        self.wait(2.0)
