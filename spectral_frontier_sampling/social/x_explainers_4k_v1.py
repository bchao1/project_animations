"""Spectral Tracing 4K explainer clip, v1 (2026-12-06): E15_Zoom4K, the first clip of the 4K-extrapolation follow-up thread.

E15_Zoom4K    the same layout, zoom and timing as E9_Text4K (x_explainers_v6.py), with ordinary 4K images instead of signs.
              Full res (left) and ours (right) at 4096²; the zoom runs in sync and lands on the region where full res
              breaks (left) and the matching region of ours (right). A short phrase of the prompt sits on top; a badge
              names the failure; the measured speedup of that image appears after the zoom.

Data: FLUX.2 [klein] at 4096², the 58-prompt cinematic_v2 4K run (klein_4k_cont, arms fullres and cont_mode_floor, same
prompt and seed per pair). The images are copied to data/e15/<idx>_{fullres,ours}_4k.jpg (native 4096 px, q93, git-ignored;
prepare() writes them if they are missing). Speedups are total_s full res / total_s ours from each image's run JSON.

    ./render_clips.sh l x_explainers_4k_v1.py E15_Zoom4K   (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers: tx, col, badge, on_corner, to_rgba, OURS, SPD_C, RED)
from x_clips_v6 import SOC          # noqa: E402,F811
from sfs_paths import WD            # noqa: E402

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)
GREEN = "#69F0AE"

E15 = os.path.join(SOC, "data", "e15")
K4C = f"{WD}/klein_4k_cont/cinematic_v2/aesthetic_train_v2/4k"
ARM = {"fullres": "fullres", "ours": "cont_mode_floor"}
# idx: the prompt's index in cinematic_v2 (seed 7500000 + idx). ask: words copied from the prompt. bad: what breaks in
# the full-res window. win: [left, top, side] in native 4096 px, one window per arm (as E9). corner: where the badges sit.
PICKS = [
    dict(idx=46, ask="a modern red container ship", bad="two ships",                       # woodblock wave
         win={"fullres": [1280, 1320, 2320], "ours": [1560, 1400, 2320]}, corner=DL),
    dict(idx=31, ask="bullet train with a rounded nose", bad="no nose, smeared blossoms",  # shinkansen and Fuji
         win={"fullres": [960, 1040, 1920], "ours": [960, 1040, 1920]}, corner=DL),
    dict(idx=26, ask="a tall white rocket", bad="second rocket",                            # test pilot, cornfield
         win={"fullres": [600, 2240, 1856], "ours": [600, 2240, 1856]}, corner=DL),
    dict(idx=6, ask="a sad old man", bad="second head",                                     # oil portrait
         win={"fullres": [620, 2000, 2096], "ours": [1360, 1880, 2096]}, corner=DR),
]


def prepare():
    from PIL import Image
    os.makedirs(E15, exist_ok=True)
    for m in PICKS:
        for k, a in ARM.items():
            dst = f"{E15}/{m['idx']}_{k}_4k.jpg"
            if not os.path.exists(dst):
                Image.open(f"{K4C}/{a}/{m['idx']}.png").convert("RGB").save(dst, quality=93)


def speedup(idx):
    t = {k: json.load(open(f"{K4C}/{a}/{idx}.json"))["total_s"] for k, a in ARM.items()}
    return t["fullres"] / t["ours"]


# ================================================================== E15: 4K images, synced zoom (E9's layout)
class E15_Zoom4K(Scene):
    """Full res (left) and ours (right) at 4096²; the zoom runs in sync (same timing, same zoom) and lands on the region
    where full res breaks (duplicated objects, smeared texture) and the matching region of ours, which stays intact."""

    PX = 900

    def construct(self):
        from PIL import Image
        prepare()
        S, XS, Y0 = 6.3, (-3.35, 3.35), -0.3
        old = None
        for m in PICKS:
            ims = {a: Image.open(f"{E15}/{m['idx']}_{a}_4k.jpg") for a in ("fullres", "ours")}
            for im_ in ims.values():
                im_.load()
            z = ValueTracker(0.0)

            def view(a, m=m, ims=ims, z=z):
                x0, y0, s = m["win"][a]
                t = smooth(float(np.clip(z.get_value(), 0, 1)))
                L, T_, W = (1 - t) * 0 + t * x0, (1 - t) * 0 + t * y0, (1 - t) * 4096 + t * s
                box = [L, T_, L + W, T_ + W]                                       # native 4096 px
                return to_rgba(np.asarray(ims[a].resize((self.PX, self.PX), Image.BICUBIC, box=box, reducing_gap=2.0), np.uint8))
            pans = Group()
            for a, x in zip(("fullres", "ours"), XS):
                im = ImageMobject(view(a))
                im.height = S
                im.move_to([x, Y0, 0])
                im.add_updater(lambda mob, dt, a=a, x=x: (setattr(mob, "pixel_array", view(a)), mob.set_height(S), mob.move_to([x, Y0, 0])))
                pans.add(im)
            ask = VGroup(tx("the prompt asks for", 24, GREY_B), tx(f"“{m['ask']}”", 34, WHITE, bold=True)) \
                .arrange(RIGHT, buff=0.25).move_to([0, 3.35, 0])
            # ours label as E9 ("name · N× faster", centred); the speedup glyphs stay hidden until after the zoom
            name = "Spectral Tracing (ours)"
            ol = tx(name + col(f" · {speedup(m['idx']):.1f}× faster", SPD_C), 26, OURS).move_to([XS[1], Y0 - S / 2 - 0.32, 0])
            nn = len(name.replace(" ", ""))
            ol[nn:].set_opacity(0)
            labs = VGroup(tx("full resolution", 26).move_to([XS[0], Y0 - S / 2 - 0.32, 0]), ol)
            new = Group(pans, ask, labs)
            if old is None:
                self.add(new)
                self.wait(0.8)
            else:
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
                self.add(cover)
                self.play(FadeIn(cover), run_time=0.3)
                self.remove(*old.get_family())
                self.add(new)
                self.bring_to_front(cover)
                self.play(FadeOut(cover), run_time=0.3)
                self.remove(cover)
                self.wait(0.5)
            self.play(z.animate.set_value(1.0), run_time=1.4, rate_func=linear)
            bad = badge(f"✗  {m['bad']}", 26, RED)
            good = badge("✓  intact", 26, GREEN)
            on_corner(bad, pans[0], m["corner"], buff=0.12)
            on_corner(good, pans[1], m["corner"], buff=0.12)
            self.play(FadeIn(bad), FadeIn(good), run_time=0.3)
            ol[nn:].set_opacity(1)                                     # speedup: instantly, after the zoom earned it
            self.wait(1.6)
            for p in pans:
                p.clear_updaters()
            old = Group(new, bad, good)
        self.wait(0.4)
