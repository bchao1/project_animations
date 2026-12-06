"""Spectral Tracing X launch, hero clip M0_RaceWall (v1, 2026-12-06): the first video of the main thread.

Idea: the M1G gallery look, but every column is an M1 race. Six real 2K FLUX.2 [klein] images, one per column. Top row:
full resolution. Bottom row: Spectral Tracing (amber), its x_t drawn to scale, so each latent grows inside its slot.

Beats (video time):
  0.0  poster: the finished wall, both rows done, each tile with its measured time, the shared clock at the last finish
  0.5  fast rewind to noise (each run plays backwards at its own pace, the clock and the times count down)
  2.1  race on one shared wall clock (clock 0 s): 3x real time while every latent is at 64 (clock 0 to 1.5 s), 1.8x while
       our latents grow to full size (1.5 to 7 s), 3.5x until our last run is done (16.7 s)
  7.4  our runs finish one by one (13.0 s to 16.7 s on the clock, amber flash, amber time); full-res tiles still noise,
       their bars at about a quarter
  8.4  15x real time until the full-res runs finish (70.0 to 70.5 s, white flash)
 12.5  the purple speedup, "4.7x faster on average", only after the full-res runs finish
 15.6  end (about 15.6 s)

Samples (all 2K, 2048 x 2048, real per-step x_t previews of BOTH arms on disk; supp website preview runs, made with
experiments/cont_mode_benchmark/run.py --previews): left to right
  c14       climber            cinematic 14 (paper Fig. 1)  previews figure_prompts_previews_xt/cinematic/4klsdb/2k
  s6c-8     tomato bassist     cinematic_v2 8  (supp S6)    previews supp_website_src/s6_cinev2/4klsdb/2k
  s6c-31    shinkansen, Fuji   cinematic_v2 31 (supp S6)
  s6c-52    honey drop         cinematic_v2 52 (supp S6)
  s5-94251  German shepherd    Aesthetic-Train-V2 94251 (supp S5)  previews supp_website_src/s5_atv2/aesthetic_train_v2/2k
  s6c-37    red biplane        cinematic_v2 37 (supp S6)

Every number on screen and its source (all under WD = sfs_paths.WD):
- Per-tile times = total_s (text encode + 50 steps + VAE decode) of the plain timed runs, the same runs as the supp
  website race videos (wavelet-diffusion figure_scripts/supp_website_videos.py, SETS): both arms of a prompt back to back
  in one process on one B200.
    c14:      figure_prompts/cinematic/4klsdb/2k/{fullres,cont_mode}/14.json                      70.5 s / 13.2 s
    s6c-i:    figure_prompts/cinematic_v2/4klsdb/2k/{fullres,cont_mode_floor}/i.json            8: 70.4 / 15.1
              31: 70.0 / 14.4   52: 70.4 / 13.0   37: 70.4 / 16.7
    s5-94251: figure_prompts/supp_qual_atv2/random/{fullres,cont_mode_f6}/94251.json            70.4 s / 13.3 s
  The script asserts that each timed run of ours took the same schedule (K, sizes) as its preview run.
- The clock = the same wall time (max total_s, 70.5 s). Within a run, each step's duration follows the FLOP model
  F(n) = aT + bT^2, T = (n/2)^2 + 512 (x_clips_v6._flop_fit, fit to flops_per_step.json), scaled so the steps sum to the
  measured wall_s; text_s runs before step 1 and decode_s after step 50.
- "4.7x faster on average" = the paper's 2K mean speedup over full resolution, Table 1 "All prompts", 4.73x
  (adaptive-speed-cvpr2027 sec/4_experiments.tex), read here from data/dist_atv2/meta.json tails.all (4.727: ratio of
  mean total_s of full res and ours over the 1000-prompt random set of that run). The six tiles are not that set, so the
  number is labelled as the mean. The wall's own ratio of mean totals is 4.93x (printed at render time, not shown).

Frames: all real. x_t of every step for both arms comes from the preview runs (xt_NN_n<side>.png); the final image is
the preview run's final png (c14: the timed run's png, as M1). Between step 50 and the end of the decode the tile
cross-fades from x_t[49] to the final image (as M1). Nothing is drawn from a formula. The rewind plays the same frames
backwards. Cache (320 px JPEGs): data/hero/, built on the first render.

    ./render_clips.sh l x_hero_v1.py M0_RaceWall     (480p15 check)
    ./render_clips.sh h x_hero_v1.py M0_RaceWall     (1080p60 final, copied to clips/ with faststart)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, data, colors)
from x_clips_v6 import SOC, Arm, _flop_fit   # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

import re                            # noqa: E402
from concurrent.futures import ThreadPoolExecutor   # noqa: E402

from PIL import Image                # noqa: E402

# ------------------------------------------------------------------ data
_FP, _SRC = f"{WD}/figure_prompts", f"{WD}/supp_website_src"
_C14P = f"{WD}/figure_prompts_previews_xt/cinematic/4klsdb/2k/previews"
# key -> {arm: (preview x_t dir, final png, timed json)}; arm "full" / "ours"
HERO = {
    "c14": {"full": (f"{_C14P}/fullres/14", f"{_FP}/cinematic/4klsdb/2k/fullres/14.png",
                     f"{_FP}/cinematic/4klsdb/2k/fullres/14.json"),
            "ours": (f"{_C14P}/cont_mode/14", f"{_FP}/cinematic/4klsdb/2k/cont_mode/14.png",
                     f"{_FP}/cinematic/4klsdb/2k/cont_mode/14.json")},
}
for _i in (8, 31, 52, 37):
    _r = f"{_SRC}/s6_cinev2/4klsdb/2k"
    HERO[f"s6c-{_i}"] = {"full": (f"{_r}/previews/fullres/{_i}", f"{_r}/fullres/{_i}.png",
                                  f"{_FP}/cinematic_v2/4klsdb/2k/fullres/{_i}.json"),
                         "ours": (f"{_r}/previews/cont_mode_floor/{_i}", f"{_r}/cont_mode_floor/{_i}.png",
                                  f"{_FP}/cinematic_v2/4klsdb/2k/cont_mode_floor/{_i}.json")}
_r = f"{_SRC}/s5_atv2/aesthetic_train_v2/2k"
HERO["s5-94251"] = {"full": (f"{_r}/previews/fullres/94251", f"{_r}/fullres/94251.png",
                             f"{_FP}/supp_qual_atv2/random/fullres/94251.json"),
                    "ours": (f"{_r}/previews/cont_mode_floor/94251", f"{_r}/cont_mode_floor/94251.png",
                             f"{_FP}/supp_qual_atv2/random/cont_mode_f6/94251.json")}
ORDER = ["c14", "s6c-8", "s6c-31", "s6c-52", "s5-94251", "s6c-37"]
PAPER_MEAN = json.load(open(os.path.join(SOC, "data", "dist_atv2", "meta.json")))["tails"]["all"]   # 4.727 (Table 1)
CACHE = os.path.join(SOC, "data", "hero")
PX = 320


def _xt_files(d):
    return {int(f[3:5]): f for f in os.listdir(d) if f.startswith("xt_")}


def build_cache():
    """320 px JPEGs of every x_t and the final of both arms, plus meta.json (sides, measured times). Atomic, done flag."""
    done = os.path.join(CACHE, "meta.json")
    if os.path.exists(done):
        return json.load(open(done))
    jobs, meta = [], {}
    for key, arms in HERO.items():
        meta[key] = {}
        for arm, (prev, fin, tj) in arms.items():
            d = os.path.join(CACHE, key, arm)
            os.makedirs(d, exist_ok=True)
            xt = _xt_files(prev)
            sides = [int(re.search(r"_n(\d+)\.png", xt[i]).group(1)) for i in range(N)]
            t = json.load(open(tj))
            pj = os.path.join(os.path.dirname(fin), os.path.basename(fin)[:-4] + ".json")
            if arm == "ours" and os.path.exists(pj) and pj != tj:
                p = json.load(open(pj))
                assert (t["K"], t["sizes"]) == (p["K"], p["sizes"]), f"{key}: timed run took another schedule"
            if arm == "ours" and "sizes" in t:
                assert sides[-1] == t["sizes"][-1] and sorted(set(sides) - {sides[0]}) == sorted(t["sizes"]), key
            jobs += [(os.path.join(prev, xt[i]), os.path.join(d, f"xt_{i:02d}.jpg")) for i in range(N)]
            jobs.append((fin, os.path.join(d, "final.jpg")))
            meta[key][arm] = {"sides": sides, "text_s": t["text_s"], "wall_s": t["wall_s"], "total_s": t["total_s"]}

    def one(j):
        src, dst = j
        if not os.path.exists(dst):
            Image.open(src).convert("RGB").resize((PX, PX), Image.LANCZOS).save(dst + ".tmp.jpg", quality=92)
            os.replace(dst + ".tmp.jpg", dst)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, jobs))
    json.dump(meta, open(done + ".tmp", "w"), indent=1)
    os.replace(done + ".tmp", done)
    return meta


class HArm(Arm):
    """one run of one sample: real x_t per step, step times from the FLOP model scaled to the measured wall time."""

    def __init__(self, key, arm, meta, fl):
        m = meta[key][arm]
        self.sides = np.asarray(m["sides"], int)
        d = fl(self.sides).astype(float)
        d *= m["wall_s"] / d.sum()
        self.ends = m["text_s"] + np.cumsum(d)
        self.total = m["total_s"]
        self.fr = [to_rgba(np.asarray(Image.open(f"{CACHE}/{key}/{arm}/xt_{i:02d}.jpg"))) for i in range(N)]
        self.fin = to_rgba(np.asarray(Image.open(f"{CACHE}/{key}/{arm}/final.jpg")))


# ================================================================== M0 race wall
class M0_RaceWall(Scene):
    """Six 2K races on one wall clock: full resolution (top row) vs Spectral Tracing (bottom row, drawn to scale)."""
    # clock: (wall-clock second where the phase ends, real seconds per video second). Our latents grow between about
    # 1.5 s and 7 s (steps at small sides are cheap; the last full-size steps take most of the time), so that part is slowest.
    CLOCK = [(1.5, 3.0), (7.0, 1.8), (None, 3.5)]     # the last phase ends at our last finish
    FAST = 15.0                                        # then until full res is done
    HOLD0, REWIND = 0.5, 1.3         # poster hold, rewind length (video s)

    def construct(self):
        meta = build_cache()
        fl = _flop_fit()
        full = [HArm(k, "full", meta, fl) for k in ORDER]
        ours = [HArm(k, "ours", meta, fl) for k in ORDER]
        END = max(a.total for a in full)
        OEND = max(a.total for a in ours)
        own = sum(a.total for a in full) / sum(a.total for a in ours)
        print(f"wall: own mean speedup (ratio of mean totals) {own:.2f}x; shown: paper mean {PAPER_MEAN:.3f}x")

        S, GAP = 2.16, 0.12
        XS = [(-2.5 + j) * (S + GAP) for j in range(6)]
        Y1, Y2 = 1.82, -1.5
        LX = XS[0] - S / 2
        U = ValueTracker(1.0)        # rewind: each run at U * its own total
        T = ValueTracker(END)        # race: one wall clock
        ph = {"rewind": True}

        def now(arm):
            return U.get_value() * arm.total if ph["rewind"] else T.get_value()

        def clock_t():
            return U.get_value() * END if ph["rewind"] else T.get_value()

        fin_at = {}                   # id(arm) -> video time the run finished (for the finish flash)

        def tile(arm, x, y, scale, c):
            slot = Square(S, stroke_width=0, fill_color="#161616", fill_opacity=1).move_to([x, y, 0])
            im = ImageMobject(arm.fin)
            im.height = S
            im.move_to([x, y, 0])

            def upd(m, dt):
                a, n, _ = arm.state(now(arm))
                m.pixel_array = a
                m.height = S * (n / NF if scale else 1)
                m.move_to([x, y, 0])
            im.add_updater(upd)

            def flash():
                t = now(arm)
                if not ph["rewind"] and t >= arm.total and id(arm) not in fin_at:
                    fin_at[id(arm)] = self.time
                k = 0.0 if id(arm) not in fin_at else max(0.0, 1 - (self.time - fin_at[id(arm)]) / 0.6)
                return Square(S + 0.06 * k, stroke_color=c, stroke_width=1 + 9 * k, stroke_opacity=k).move_to([x, y, 0])

            BH, by = 0.06, y - S / 2 - 0.13
            back = RoundedRectangle(width=S, height=BH, corner_radius=BH / 2, stroke_width=0, fill_color="#2A2A2A",
                                    fill_opacity=1).move_to([x, by, 0])

            def fill():
                w = max(1e-3, S * min(1.0, now(arm) / arm.total))
                return RoundedRectangle(width=w, height=BH, corner_radius=min(BH / 2, w / 2), stroke_width=0,
                                        fill_color=c, fill_opacity=1).move_to([x - S / 2 + w / 2, by, 0])

            def lab():
                t = now(arm)
                fin = t >= arm.total - 1e-6
                return tx(f"{min(t, arm.total):.1f} s", 26, c if fin else WHITE, bold=fin).move_to([x, by - 0.27, 0])
            return [slot, im, always_redraw(flash), back, always_redraw(fill), always_redraw(lab)]

        mobs = []
        for j in range(6):
            mobs += tile(full[j], XS[j], Y1, False, WHITE)
            mobs += tile(ours[j], XS[j], Y2, True, OURS)
        la = tx("full resolution", 30).move_to([LX, Y1 + S / 2 + 0.3, 0], aligned_edge=LEFT)
        lb = tx("Spectral Tracing", 30, OURS, bold=True).move_to([LX, Y2 + S / 2 + 0.3, 0], aligned_edge=LEFT)
        clock = always_redraw(lambda: tx(f"{clock_t():.1f} s", 44, WHITE, bold=True).move_to([0, 3.5, 0]))
        self.add(*mobs, la, lb, clock)

        # poster, then the rewind: every run plays backwards to noise at its own pace
        self.wait(self.HOLD0)
        self.play(U.animate.set_value(0.0), run_time=self.REWIND, rate_func=rush_into)
        T.set_value(0.0)
        ph["rewind"] = False
        self.wait(0.3)
        # the race: slowest while our latents grow, then to our last finish, then 15x until full res is done
        for t1, v in self.CLOCK:
            t1 = OEND if t1 is None else t1
            self.play(T.animate.set_value(t1), run_time=(t1 - T.get_value()) / v, rate_func=linear)
        self.play(T.animate.set_value(END), run_time=(END - OEND) / self.FAST, rate_func=linear)
        self.wait(0.5)
        sp = tx(f"{PAPER_MEAN:.1f}× faster on average", 50, SPD_C, bold=True).move_to([0, -3.55, 0])
        self.play(FadeIn(sp, scale=1.15), run_time=0.35)
        self.wait(2.7)
