"""Spectral Tracing concept clips C4_Goldilocks_p<idx>, v3 (2026-12-06): C4 v2 for every capture prompt.
Storyboard: social/concepts_storyboard.md (C4 row).

Brian on v2 (2026-12-06): "make the same C4 but with all the other ones so I can pick which to use. Also just right is
Spectral Tracing (ours), don't say just right. The step: change it to a progress bar, not clear (step + progress bar)."
v3 changes from v2:
- one scene per capture prompt (12 torii, 14 climber, 50 mountain lake, 35 astronaut dunes, 58 koi pond, 99 beach
  umbrella, 54 deep-sea jellyfish); clips/C4_Goldilocks_p<idx>.mp4. clips/C4_Goldilocks.mp4 (v2, torii) is unchanged.
- the middle label is "Spectral Tracing" (amber), not "just right".
- "step N of 50" is a thin progress bar at the top that fills left to right, with "step N / 50" beside it (as M1_Race).
- token lines always tile the whole panel evenly (Brian's grid rule: a grid re-tiles uniformly, never adds edge rows).
Design per prompt (same as v2): three panels at one step k. too small = a real run whose grid never passes n (forced
2x growth at steps 49 and 50 to end at full size); Spectral Tracing = our real run; too big = our state just before
step k put on the full 256 grid by the sampler's DCT paste, then run at 256 to the end. Zoom on a detail region with
token lines; too big crossfades to the band of the full-res sampler's own x_t at step k outside our grid's DCT block
(decoded by the VAE, contrast x3.5 around its mean, display only) with "<extra> extra tokens: noise" and the measured
per-step time ratio (big run's step k vs our step k, this job's timers); then all three run to step 50 (crossfade
x0-hat k -> x0-hat k+1 -> final; counts follow the real grids); finals; zoom out; the failures fade.

Data (all real):
  12: social/data/c4v2/ (scratch/c4_goldilocks_v2.py, job c4v2-torii2), see x_concepts_c_v2.py.
  others: social/data/c4v3/<idx>/ (scratch/c4_goldilocks_v3.py, job c4v3-all, 1 B200, 16 min, 2026-12-06 10:25-10:41 AM PT): ours_x0_<k>_n<h>.jpg,
  held_<n>_x0_<k>_n<n>.jpg, big_<k>_x0_<k>_n256.jpg, *_final.jpg, fullres_hi_<k>.jpg, meta.json (runs.<tag>.grid and
  .fwd_s per step; bands.<k>.resid_frac = |band - sigma z|^2 / |band|^2, cos_with_seed_noise).
Tokens: (n/2)^2 for a latent of side n (2 x 2 patches); full size n = 256 -> 16,384 tokens.

    ./render_clips.sh l x_concepts_c_v3.py C4_Goldilocks_p12 ...    (480p15)
    ./render_clips.sh h x_concepts_c_v3.py C4_Goldilocks_p12 ...    (1080p60, copied to clips/)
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

import glob  # noqa: E402

FULL_TOK = TOK(NF)                   # 16,384
GAIN = 3.5                           # contrast of the decoded noise band (display only)
# per prompt: data dir, chosen x0 index K (step K + 1), too-small grid side, zoom window (fractions of the image)
CFG4 = {
    12: dict(d="c4v2", K=40, small=92, box=(0.205, 0.045, 0.425, 0.265), note_k="blurred"),
    14: dict(d="c4v3", K=43, small=102, box=(0.39, 0.38, 0.61, 0.60), note_k=None),        # climber: ice axe, harness
    50: dict(d="c4v3", K=41, small=72, box=(0.02, 0.60, 0.26, 0.84), note_k=None),         # lake: rowing boat
    35: dict(d="c4v3", K=44, small=72, box=(0.387, 0.529, 0.605, 0.748), note_k=None),     # dunes: astronaut's back
    58: dict(d="c4v3", K=36, small=84, box=(0.40, 0.33, 0.64, 0.57), note_k=None),        # koi: one fish and petals
    99: dict(d="c4v3", K=44, small=68, box=(0.641, 0.668, 0.859, 0.887), note_k=None),    # beach: umbrella, chairs
    54: dict(d="c4v3", K=45, small=72, box=(0.529, 0.34, 0.748, 0.559), note_k=None),     # jellyfish: bell rim, tentacles
}
D4 = None
BOX = None


def fmt(v):
    return f"{int(v):,}"


def px_of(h):
    return max(8, int(round(h * config.pixel_height / config.frame_height)))


_PIL = {}


def pil(name):
    if name not in _PIL:
        from PIL import Image
        im = Image.open(name if os.path.isabs(name) else os.path.join(D4, name)).convert("RGB")
        if "_hi_" in os.path.basename(name):               # noise band: stretch around its mean so the static shows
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


class C4_Goldilocks_p12(Scene):
    IDX = 12

    def construct(self):
        global D4, BOX
        c = CFG4[self.IDX]
        D4 = os.path.join(SOC, "data", c["d"]) if c["d"] == "c4v2" else os.path.join(SOC, "data", c["d"], str(self.IDX))
        BOX, K, n_s = c["box"], c["K"], c["small"]
        META = json.load(open(os.path.join(D4, "meta.json")))

        def f(pat):
            g = sorted(glob.glob(os.path.join(D4, pat)))
            assert len(g) == 1, (pat, g)
            return g[0]
        runs = {"small": f"held_{n_s}", "ours": "ours", "big": f"big_{K}"}
        grids = {}
        for k, tag in runs.items():
            r = META["runs"][tag]
            g = r["grid"]
            i0 = 50 - len(g)                                    # big_40 starts at index 40
            grids[k] = {i: g[i - i0] for i in range(i0, 50)}
        frames = {k: (f(f"{t}_x0_{K:02d}_n*.jpg"), f(f"{t}_x0_{K + 1:02d}_n*.jpg"), f(f"{t}_final.jpg"))
                  for k, t in runs.items()}
        hi = f(f"fullres_hi_{K:02d}.jpg")
        t_ours = META["runs"]["ours"]["fwd_s"][K]
        t_big = META["runs"][f"big_{K}"]["fwd_s"][0]
        ratio = t_big / t_ours
        extra = FULL_TOK - TOK(grids["ours"][K])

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
                a = (1 - b) * a + b * view(hi, px, z.get_value())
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
                for k, s in (("small", "too small"), ("ours", "Spectral Tracing"), ("big", "too big"))}
        ltop = max(l.get_top()[1] for l in labs.values())
        for l in labs.values():
            l.shift(UP * (ltop - l.get_top()[1]))

        def cnt_mob(k, idx):
            return tx(f"{fmt(TOK(grids[k][idx]))} of {fmt(FULL_TOK)} tokens", 24, OURS).next_to(pans[k], DOWN, buff=0.22)
        cnts = {k: cnt_mob(k, K) for k in pans}
        BW, BH, BY = 5.2, 0.12, 3.35
        bar_back = RoundedRectangle(width=BW, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                    fill_opacity=1).move_to([-0.6, BY, 0])

        def bar_fill():
            w = max(1e-3, BW * min(st.get_value(), N) / N)
            return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0,
                                    fill_color=GREY_B, fill_opacity=1).move_to([-0.6 - BW / 2 + w / 2, BY, 0])

        def bar_lab():
            return tx(f"step {int(np.floor(st.get_value() + 1e-6))} / {N}", 22, GREY_B).move_to(
                [-0.6 + BW / 2 + 0.25, BY, 0], aligned_edge=LEFT)
        step = VGroup(bar_back, always_redraw(bar_fill), always_redraw(bar_lab))

        def note(s, k, below):
            return tx(s, 22, RED).next_to(below, DOWN, buff=0.14)

        self.add(*pans.values(), *labs.values(), *cnts.values(), step)

        # 1. poster: the same step on three grids
        self.wait(1.6)
        # 2. zoom on the gate characters; token lines appear
        self.play(z.animate.set_value(1.0), gv.animate.set_value(1.0), run_time=1.6, rate_func=linear)
        n_small = note(c["note_k"] or " ", "small", cnts["small"])     # note at step k only where it is visible
        if c["note_k"]:
            self.play(FadeIn(n_small, shift=0.1 * UP), run_time=0.4)
        else:
            self.wait(0.4)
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
        self.play(*([FadeOut(n_small)] if c["note_k"] else []), gv.animate.set_value(0.0), run_time=0.4)
        cur = {k: (cnts[k], K) for k in pans}
        stp = step
        for s in range(K + 2, N + 1):                    # step 42 .. 50
            self.play(st.animate.set_value(float(s)), run_time=min(0.36, 3.3 / (N - K - 1)), rate_func=linear)
            idx = s - 1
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

        # 5. zoom out; the failures fade; Spectral Tracing stays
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


class C4_Goldilocks_p14(C4_Goldilocks_p12):
    IDX = 14


class C4_Goldilocks_p50(C4_Goldilocks_p12):
    IDX = 50


class C4_Goldilocks_p35(C4_Goldilocks_p12):
    IDX = 35


class C4_Goldilocks_p58(C4_Goldilocks_p12):
    IDX = 58


class C4_Goldilocks_p99(C4_Goldilocks_p12):
    IDX = 99


class C4_Goldilocks_p54(C4_Goldilocks_p12):
    IDX = 54
