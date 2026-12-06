"""Spectral Tracing X clip M1G_AdaptiveGrid, v2 (2026-12-06): Day 0 thread post 1/7, replaces M1G_Gallery there.

v2 changes from x_clips_m1g_adaptive_v1.py (Brian, 2026-12-06: "ours M1G adaptive grid is using x0 pred xhat and also
not the res growing version. all others are the res grow ... should we unify M1G adaptive to match others?"):
- Tiles are block means of each image's real decoded x_t per step (data/m1g/<key>/xt_NN.jpg, precompute_m1g.py, from
  the preview runs that M1G_Gallery drew), not the x0-hat. They read as noise early; that is the real state of the run.
- Drawn to scale, as M4 v9 and E11 v9: each run panel has a dashed full-size frame; the grid inside is a centred
  square of side (n / n_full) of that frame, so every tile has one size inside a resolution and the grid physically
  grows. It starts at 1/4 of the frame side at 2K (64 of 256) and 1/8 at 4K (64 of 512; dancer s7c-43 has 96 = 3/16 by
  step 13). Growth = uniform re-tiling of the whole grid (E11 v9 morph), never rows or columns at an edge. Tile gaps
  fade under 3 px (E11 v8 helpers), so the 4K grids read as a small image.
- Each run ends with the full grid filling the frame, a crossfade to the real final image and a 0.8 s hold before the
  speedups and the average appear.
- The final rejoin runs in phases, so the 2K speedups no longer show over the moving 4K tiles (v1, near 16.9 s).
- Runs 4.0 s (2K) and 4.4 s (4K) instead of 4.4 / 4.8 to stay under 20 s.
Engine: px_of from x_clips_m4_v7.py; grid_px, morph_px, canvas, sm from x_explainers_e11_v8.py (as M4 v9).
The text below is v1's, with the beat times of v2.

One job: show adaptivity at a glance. Each image picks its own growth timing. Images are compared with each other,
not with a baseline: no full-resolution row and no wall clock (that is M0_RaceWall in x_hero_v1.py).

Beats (1080p60, 18.9 s):
  0.0 - 1.0   poster: 2 x 4 mosaic of the 8 final images, 2K row over 4K row, each row sorted smooth (left) to
              detailed (right); row tags "2K" / "4K" only
  1.0 - 2.1   the 2K row moves into one 1 x 4 row of full-size panels, the 4K row leaves; each final image fades into
              its token grid at step 0 (32 x 32 tiles); progress bar "step 0 / 50", counts "1,024 of 16,384 tokens"
  2.1 - 6.5   2K run on ONE shared step clock (progress bar + "step N / 50"); each panel is the token grid over that
              run's real x0-hat; a grid re-tiles (uniform resample, content stays in place) only at that image's own
              growth steps; under each panel its token count and a mini staircase (grid side vs step) that draws live.
              Steps where every grid is equal go fast; steps where the grids differ go slow.
  6.5 - 8.5   grids fade into the final images; each measured speedup pops in purple; "2K: 4.73× average"
  8.5 - 9.5   the 2K row leaves up, the 4K row comes in at step 0 ("1,024 of 65,536 tokens")
  9.5 - 14.3  4K run, same design
 14.3 - 16.3  finals, per-image speedups, "4K: 6.75× average"
 16.3 - 18.9  both rows rejoin as the 2 x 4 mosaic, each speedup small under its tile, both averages beside their rows

The 8 images (of the 12 in M1G_Gallery, data/m1g/) and why: per resolution the 4 with the widest spread of growth
timing and 8 different subjects (honey drop and tomato bassist exist at both resolutions; each is used once).
Sort key = mean grid size over the 50 steps, mean_k (n_k / n_full)^2, i.e. the area under the token staircase that
the clip draws. Band power and first-growth step were checked and do not follow the grids here (s6c-37 has low band
power but grows first; s7c-6 grows last but reaches full size first), so the visible growth itself is the key.
  2K: c14 climber 0.187, s6c-31 shinkansen + Fuji 0.217, s6c-8 tomato bassist 0.233, s6c-37 red biplane 0.267
  4K: s7c-52 honey drop 0.148, s7c-48 whale 0.178, s7c-43 dancer 0.181, s7c-6 old man 0.206
The 2K set spans the full range of the 6 (0.187 to 0.267), the 4K set too (0.148 to 0.206).

Every number on screen and its source (WD = sfs_paths.WD):
- Grid side per step: data/m1g/meta.json sides (from the preview runs' xt_NN_n<side>.png, precompute_m1g.py, which
  checks the preview schedule against the timed run). Tiles per side m = n / 2; tokens = m^2; full res 2K n = 256
  (16,384 tokens), 4K n = 512 (65,536 tokens). The x0-hat file names give the same sides (asserted in build_cache).
- Staircase: x = step 0..50, y = tiles per side, linear from the start size (32, on the baseline) to full size (the
  dashed top line: 128 at 2K, 256 at 4K). No axis labels; it only shows when each grid grows.
- Tile colors: block means of the real x0-hat of each step (x0_NN_n<side>.png in the same preview dirs), cached at
  512 px in data/m1ga/<key>/x0_NN.jpg. Final image: data/m1g/<key>/final.jpg.
- Per-image speedup = total_s of the full-res timed run / total_s of our timed run (text encoder + 50 steps + VAE
  decode, same prompt and seed, one B200), all 8 measured:
    c14     WD/figure_prompts/cinematic/4klsdb/2k/{fullres,cont_mode}/14.json              70.50 / 13.24 = 5.33
    s6c-i   WD/figure_prompts/cinematic_v2/4klsdb/2k/{fullres,cont_mode_floor}/i.json      31: 70.03 / 14.37 = 4.87
                                                                                           8: 70.42 / 15.10 = 4.66
                                                                                           37: 70.42 / 16.66 = 4.23
    s7c-i   WD/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k/{fullres,cont_mode_floor}/i.json
                                    52: 703.01 / 85.46 = 8.23   48: 703.92 / 100.84 = 6.98
                                    43: 705.30 / 99.75 = 7.07   6: 703.24 / 122.41 = 5.74
  The 2K ones are the same files as x_hero_v1.py; the 4K ones are the files of E11 (data/res/meta.json spd, asserted).
- "2K: 4.73× average": paper Table 1, all prompts, read from data/dist_atv2/meta.json tails.all = 4.727.
- "4K: 6.75× average": data/res/meta.json res["4k"]["mean"] = 6.751, ratio of mean total_s over the 58 cinematic_v2
  prompts timed at 1K, 2K and 4K (precompute_res.py), same as E11_Resolution.

    ./render_clips.sh l x_clips_m1g_adaptive_v1.py M1G_AdaptiveGrid     (480p15)
    ./render_clips.sh h x_clips_m1g_adaptive_v1.py M1G_AdaptiveGrid     (1080p60, copied to clips/ with faststart)
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors, WD)
from x_clips_v6 import SOC, M1G     # noqa: E402,F811
from x_clips_m4_v7 import px_of                                                      # noqa: E402  (v7 engine)
from x_explainers_e11_v8 import grid_px, morph_px, canvas, sm                         # noqa: E402  (v8 to-scale helpers)

from PIL import Image                # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

# ------------------------------------------------------------------ data
CACHE = os.path.join(SOC, "data", "m1ga")
PX = 512
_FP, _SRC = f"{WD}/figure_prompts", f"{WD}/supp_website_src"
CAND = {"2K": (256, ["c14", "s6c-31", "s6c-8", "s6c-37"]),
        "4K": (512, ["s7c-52", "s7c-48", "s7c-43", "s7c-6"])}


def sources(key):
    """(x0-hat preview dir, our timed json, full-res timed json) of one gallery sample."""
    if key == "c14":
        return (f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews/cont_mode/14",
                f"{_FP}/cinematic/4klsdb/2k/cont_mode/14.json", f"{_FP}/cinematic/4klsdb/2k/fullres/14.json")
    i = int(key.split("-")[1])
    if key.startswith("s6c"):
        return (f"{_SRC}/s6_cinev2/4klsdb/2k/previews/cont_mode_floor/{i}",
                f"{_FP}/cinematic_v2/4klsdb/2k/cont_mode_floor/{i}.json", f"{_FP}/cinematic_v2/4klsdb/2k/fullres/{i}.json")
    r = f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k"
    return (f"{_SRC}/s7_cinev2/aesthetic_train_v2/4k/previews/cont_mode_floor/{i}",
            f"{r}/cont_mode_floor/{i}.json", f"{r}/fullres/{i}.json")


def build_cache():
    """512 px JPEGs of each step's x0-hat for the 8 samples, plus meta.json (sides, measured totals, speedups)."""
    done = os.path.join(CACHE, "meta.json")
    if os.path.exists(done):
        return json.load(open(done))
    g = json.load(open(os.path.join(M1G, "meta.json")))
    jobs, meta = [], {}
    for res, (nf, keys) in CAND.items():
        for key in keys:
            prev, tj, fj = sources(key)
            fs = {int(m.group(1)): (f, int(m.group(2))) for f in os.listdir(prev)
                  for m in [re.match(r"x0_(\d+)_n(\d+)\.png$", f)] if m}
            sides = [fs[k][1] for k in range(N)]
            assert sides == g[key]["sides"], f"{key}: x0-hat sides differ from data/m1g"
            to, tf = json.load(open(tj))["total_s"], json.load(open(fj))["total_s"]
            assert abs(to - g[key]["total_s"]) < 1e-6, key
            d = os.path.join(CACHE, key)
            os.makedirs(d, exist_ok=True)
            jobs += [(os.path.join(prev, fs[k][0]), os.path.join(d, f"x0_{k:02d}.jpg")) for k in range(N)]
            meta[key] = {"res": res, "full_side": nf, "sides": sides, "ours_s": to, "full_s": tf, "spd": tf / to}

    def one(j):
        src, dst = j
        if not os.path.exists(dst):
            Image.open(src).convert("RGB").resize((PX, PX), Image.LANCZOS).save(dst + ".tmp.jpg", quality=90)
            os.replace(dst + ".tmp.jpg", dst)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, jobs))
    json.dump(meta, open(done + ".tmp", "w"), indent=1)
    os.replace(done + ".tmp", done)
    return meta


META = build_cache()
RES = json.load(open(os.path.join(SOC, "data", "res", "meta.json")))
for _k, _v in META.items():           # the 4K speedups are E11's numbers
    if _v["res"] == "4K":
        assert abs(RES["res"]["4k"]["spd"][_k.split("-")[1]] - _v["spd"]) < 1e-9, _k
AVG = {"2K": json.load(open(os.path.join(SOC, "data", "dist_atv2", "meta.json")))["tails"]["all"],   # 4.727
       "4K": RES["res"]["4k"]["mean"]}                                                                # 6.751


def mean_size(key):
    s = np.asarray(META[key]["sides"], float)
    return float(((s / META[key]["full_side"]) ** 2).mean())


M1GM = json.load(open(os.path.join(M1G, "meta.json")))      # v2: x_t frames and sides of data/m1g
SETS = [(res, nf, sorted(keys, key=mean_size)) for res, (nf, keys) in CAND.items()]
assert all(keys == CAND[res][1] for res, _, keys in SETS)      # the listed order is the sorted order

# ------------------------------------------------------------------ layout (scene units, frame 14.22 x 8)
SR, GR, YR = 3.1, 0.36, 1.3              # run row: panel side, gap, centre y
XR = [(-1.5 + j) * (SR + GR) for j in range(4)]
SM, GM = 2.4, 0.2                        # mosaic: tile side, gap
XM = [(-1.5 + j) * (SM + GM) for j in range(4)]
YM = (1.85, -1.75)
TAGX, AVGX = -6.15, 6.02
BAR_Y, BAR_W, BAR_H = 3.45, 5.2, 0.12
HS = 1.1                                 # staircase height
Y_NUM, Y_OF = YR - SR / 2 - 0.3, YR - SR / 2 - 0.62
Y_ST0 = YR - SR / 2 - 0.92               # staircase top
Y_SPD = Y_ST0 - HS - 0.4
Y_AVG = -3.4


def smooth01(u):
    return sm(u)


class Sample:
    """one image: grid side per step, real decoded x_t frames, final photo, measured speedup."""
    MORPH = 0.75                         # fraction of a growth step spent re-tiling

    def __init__(self, key, P):
        m = META[key]
        self.key, self.P = key, P
        self.sides = np.asarray(m["sides"], int)
        assert list(self.sides) == M1GM[key]["sides"], key       # the x_t frames are the same run
        self.mt = self.sides // 2                        # tiles per side
        self.mfull = m["full_side"] // 2
        self.spd = m["spd"]
        self.xt = [os.path.join(M1G, key, f"xt_{k:02d}.jpg") for k in range(N)]
        ph = Image.open(os.path.join(M1G, key, "final.jpg")).convert("RGB").resize((P, P), Image.LANCZOS)
        self.photo = np.asarray(ph, np.float64) / 255.0
        self.grow = np.array([k > 0 and self.mt[k] != self.mt[k - 1] for k in range(N)])

    def step(self, s):
        k = int(min(np.floor(s), N - 1))
        return k, (s - k if s < N else 1.0)

    def m_at(self, s):
        k, g = self.step(s)
        return int(self.mt[k - 1] if self.grow[k] and g < self.MORPH / 2 else self.mt[k])

    def grid(self, s):
        """the to-scale token grid at step clock s (0..50) on a P x P black canvas: side m / m_full of the frame,
        tiles = block means of that step's x_t. At a growth step the grid re-tiles uniformly (as E11 v9: the old
        step's colors while the edges slide, the square grows in sync), then shows the new step's x_t."""
        P = self.P
        k, g = self.step(s)
        mf = self.mfull
        if self.grow[k] and g < self.MORPH and s < N:
            m1, m2 = int(self.mt[k - 1]), int(self.mt[k])
            u = sm(g / self.MORPH)
            return canvas(P, (m1 + (m2 - m1) * u) / mf, lambda p: morph_px(self.xt[k - 1], m1, m2, u, p))
        m = int(self.mt[k])
        return canvas(P, m / mf, lambda p: grid_px(self.xt[k], m, p))


def step_warp(samples, total):
    """video seconds per step: slow where the grids of the set differ or one of them grows, fast elsewhere."""
    w = np.empty(N)
    for k in range(N):
        sides = {int(sm.mt[k]) for sm in samples}
        grow = any(sm.grow[k] for sm in samples)
        w[k] = 1.6 if grow else 1.0 if len(sides) > 1 else 0.25
    w *= total / w.sum()
    return np.concatenate([[0.0], np.cumsum(w)])


def fmt(v):
    return f"{v:,}"


class M1G_AdaptiveGrid(Scene):
    def construct(self):
        P = px_of(SR)
        sets = [(res, nf, [Sample(k, P) for k in keys]) for res, nf, keys in SETS]
        for res, nf, ss in sets:
            print(res, [(s.key, round(mean_size(s.key), 3), round(s.spd, 2)) for s in ss], f"avg {AVG[res]:.3f}")

        # per set: layout (0 mosaic, 1 run row), vertical offset, alpha, photo weight, video clock of the run
        TR = {res: {n: ValueTracker(v) for n, v in (("a", 0.0), ("dy", 0.0), ("al", 1.0), ("ph", 1.0), ("V", 0.0))}
              for res, _, _ in sets}
        VT = {"2K": 4.0, "4K": 4.4}
        CUM = {res: step_warp(ss, VT[res]) for res, _, ss in sets}

        def st_of(res):
            return float(np.interp(TR[res]["V"].get_value(), CUM[res], np.arange(N + 1)))

        def panel(res, row, j, sm):
            tr = TR[res]
            cm = np.array([XM[j], YM[row], 0])
            cr = np.array([XR[j], YR, 0])
            im = ImageMobject(rgba(sm.photo))

            def upd(mob, dt):
                a, ph, al = tr["a"].get_value(), tr["ph"].get_value(), tr["al"].get_value()
                if ph >= 1:
                    pix = sm.photo
                else:
                    gr = sm.grid(st_of(res))
                    pix = gr if ph <= 0 else gr + (sm.photo - gr) * ph
                mob.pixel_array = rgba(pix, alpha=int(round(255 * np.clip(al, 0, 1))))
                h = SM + (SR - SM) * a
                exact = abs(a - 1) < 1e-6 and ph < 1
                mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest" if exact else "lanczos"])
                mob.height = h
                mob.move_to(cm + (cr - cm) * a + UP * tr["dy"].get_value())
            upd(im, 0)
            im.add_updater(upd)
            return im

        pans = {res: [panel(res, r, j, sm) for j, sm in enumerate(ss)] for r, (res, _, ss) in enumerate(sets)}

        # ---- run-row widgets: counts, staircases (live), speedups
        def count(res, j, sm, nf):
            def f():
                m = sm.m_at(st_of(res))
                return VGroup(tx(fmt(m * m), 32, OURS, bold=True).move_to([XR[j], Y_NUM, 0]),
                              tx(f"of {fmt(TOK(nf))} tokens", 22, GREY_B).move_to([XR[j], Y_OF, 0]))
            return always_redraw(f)

        def stair(res, j, sm):
            x0, y0 = XR[j] - SR / 2, Y_ST0 - HS
            frame = VGroup(Line([x0, y0, 0], [x0 + SR, y0, 0], stroke_width=1.5, color="#555555"),
                           DashedLine([x0, y0 + HS, 0], [x0 + SR, y0 + HS, 0], stroke_width=1.2, color="#444444",
                                      dash_length=0.06))
            xk = lambda k: x0 + k / N * SR                                  # noqa: E731
            yk = lambda m: y0 + (m - sm.mt[0]) / (sm.mfull - sm.mt[0]) * HS  # noqa: E731  start size on the baseline

            def f():
                s = st_of(res)
                if s <= 1e-6:
                    return VGroup(Dot([xk(0), yk(sm.mt[0]), 0], radius=0.035, color=OURS))
                kc = int(min(np.floor(s), N - 1))
                pts = []
                for k in range(kc + 1):
                    m = sm.m_at(min(s, k + 0.999)) if k == kc else sm.mt[k]
                    pts += [[xk(k), yk(m), 0], [xk(min(k + 1, s)), yk(m), 0]]
                area = Polygon([xk(0), y0, 0], *pts, [pts[-1][0], y0, 0], stroke_width=0, fill_color=OURS,
                               fill_opacity=0.22)
                line = VMobject(stroke_color=OURS, stroke_width=3).set_points_as_corners(pts)
                return VGroup(area, line, Dot(pts[-1], radius=0.035, color=OURS))
            return VGroup(frame, always_redraw(f))

        W = {}
        for r, (res, nf, ss) in enumerate(sets):
            W[res] = {"cnt": [count(res, j, sm_, nf) for j, sm_ in enumerate(ss)],
                      # v2: dashed full-size frame of each panel (M4 v9 / E11 v9 style)
                      "fr": [DashedVMobject(Square(SR, stroke_color=GREY_B, stroke_width=1.5).move_to([XR[j], YR, 0]),
                                            num_dashes=56, dashed_ratio=0.5).set_stroke(opacity=0.55) for j in range(4)],
                      "st": [stair(res, j, sm) for j, sm in enumerate(ss)],
                      "spd": [tx(f"{sm.spd:.1f}×", 40, SPD_C, bold=True).move_to([XR[j], Y_SPD, 0])
                              for j, sm in enumerate(ss)],
                      "spd_m": [tx(f"{sm.spd:.1f}×", 26, SPD_C, bold=True).move_to([XM[j], YM[r] - SM / 2 - 0.24, 0])
                                for j, sm in enumerate(ss)],
                      "avg": tx(f"{res}: {AVG[res]:.2f}× average", 50, SPD_C, bold=True).move_to([0, Y_AVG, 0]),
                      "avg_m": VGroup(tx(f"{AVG[res]:.2f}×", 40, SPD_C, bold=True), tx("average", 22, SPD_C))
                      .arrange(DOWN, buff=0.1).move_to([AVGX, YM[r], 0])}

        # ---- progress bar + "step N / 50"
        bar_src = {"f": lambda: 0.0}
        bx = -0.45
        bar_back = RoundedRectangle(width=BAR_W, height=BAR_H, corner_radius=BAR_H / 2, stroke_width=0,
                                    fill_color="#2A2A2A", fill_opacity=1).move_to([bx, BAR_Y, 0])

        def bar_fill():
            w = max(1e-3, BAR_W * min(bar_src["f"](), N) / N)
            return RoundedRectangle(width=w, height=BAR_H, corner_radius=min(BAR_H / 2, w / 2), stroke_width=0,
                                    fill_color=GREY_B, fill_opacity=1).move_to([bx - BAR_W / 2 + w / 2, BAR_Y, 0])

        def bar_lab():
            n = int(np.ceil(min(bar_src["f"](), N) - 1e-6))
            return tx(f"step {n} / {N}", 26, GREY_B).move_to([bx + BAR_W / 2 + 0.25, BAR_Y, 0], aligned_edge=LEFT)
        bar = VGroup(bar_back, always_redraw(bar_fill), always_redraw(bar_lab))

        def tag(res, mosaic):
            if mosaic:
                return tx(res, 44, WHITE, bold=True).move_to([TAGX, YM[0 if res == "2K" else 1], 0])
            return tx(res, 44, WHITE, bold=True).move_to([XR[0] - SR / 2, BAR_Y, 0], aligned_edge=LEFT)

        # =========================================================== 0. poster: the finished mosaic
        tm2, tm4 = tag("2K", True), tag("4K", True)
        self.add(*pans["2K"], *pans["4K"], tm2, tm4)
        self.wait(1.0)

        # =========================================================== 1. into the 2K row
        T2, T4 = TR["2K"], TR["4K"]
        bar_src["f"] = lambda: st_of("2K")
        self.play(T2["a"].animate.set_value(1.0), T4["dy"].animate.set_value(-0.8), T4["al"].animate.set_value(0.0),
                  FadeOut(tm4, shift=DOWN * 0.8), Transform(tm2, tag("2K", False)), run_time=0.6, rate_func=smooth)
        self.play(T2["ph"].animate.set_value(0.0), FadeIn(bar), *[FadeIn(m) for m in W["2K"]["cnt"] + W["2K"]["st"] + W["2K"]["fr"]],
                  run_time=0.35)
        self.wait(0.15)

        def run(res):
            T = TR[res]
            self.play(T["V"].animate.set_value(VT[res]), run_time=VT[res], rate_func=linear)
            self.play(T["ph"].animate.set_value(1.0), run_time=0.3)    # full grid -> the real final image
            self.wait(0.8)
            self.play(LaggedStart(*[FadeIn(m, scale=1.3) for m in W[res]["spd"]], lag_ratio=0.18), run_time=0.55)
            self.wait(0.2)
            self.play(FadeIn(W[res]["avg"], scale=1.1), run_time=0.35)
            self.wait(0.45)

        # =========================================================== 2. 2K run
        run("2K")

        # =========================================================== 3. 2K leaves, 4K comes in at step 0
        for m in W["2K"]["cnt"] + W["2K"]["st"]:
            m.suspend_updating()
        T4["a"].set_value(1.0)
        T4["ph"].set_value(0.0)
        T4["dy"].set_value(-0.8)
        rew = ValueTracker(N)
        bar_src["f"] = rew.get_value
        old2 = Group(*W["2K"]["cnt"], *W["2K"]["st"], *W["2K"]["fr"], *W["2K"]["spd"], W["2K"]["avg"])
        tg4 = tag("4K", False)
        # two phases so the rows never overlap: the 2K stage leaves (bar empties), then the 4K stage comes in
        self.play(FadeOut(old2, shift=UP * 0.6), FadeOut(tm2), T2["dy"].animate.set_value(0.6),
                  T2["al"].animate.set_value(0.0), rew.animate.set_value(0.0), run_time=0.4, rate_func=smooth)
        self.play(T4["dy"].animate.set_value(0.0), T4["al"].animate.set_value(1.0), FadeIn(tg4),
                  *[FadeIn(m, shift=UP * 0.6) for m in W["4K"]["cnt"] + W["4K"]["st"]],
                  *[FadeIn(m, shift=UP * 0.8) for m in W["4K"]["fr"]], run_time=0.4, rate_func=smooth)
        bar_src["f"] = lambda: st_of("4K")
        self.wait(0.2)

        # =========================================================== 4. 4K run
        run("4K")

        # =========================================================== 5. both rows rejoin as the mosaic
        for m in W["4K"]["cnt"] + W["4K"]["st"] + [bar]:
            m.suspend_updating()
        T2["a"].set_value(0.0)
        T2["dy"].set_value(0.6)
        # two phases: the run widgets leave, then the rows settle into the mosaic
        self.play(FadeOut(Group(*W["4K"]["cnt"], *W["4K"]["st"], *W["4K"]["fr"], bar, W["4K"]["avg"], tg4)), run_time=0.3)
        # v2: three phases, so no 2K label is drawn over the moving 4K tiles (v1 overlap near 16.9 s)
        self.play(T4["a"].animate.set_value(0.0), T2["dy"].animate.set_value(0.0), T2["al"].animate.set_value(1.0),
                  *[Transform(a, b) for a, b in zip(W["4K"]["spd"], W["4K"]["spd_m"])], run_time=0.6, rate_func=smooth)
        self.play(FadeIn(tag("2K", True)), FadeIn(tag("4K", True)), FadeIn(W["4K"]["avg_m"]),
                  *[FadeIn(m) for m in W["2K"]["spd_m"] + [W["2K"]["avg_m"]]], run_time=0.3)
        self.wait(1.3)
