"""Spectral Tracing 8K clip on Ideogram 4.6 dev, v1 (2026-12-09): E17_Ideogram8K, for the 4K follow-up thread (post brian2-07).

E17_Ideogram8K  E15_Zoom4K's layout, zoom and timing on a second model past its native size: Ideogram 4.6 dev (native up to
                4096^2 pixels) at 8192^2. Full res (left) makes no scene; Spectral Tracing (right) keeps one. The zoom runs in
                sync; a badge names the failure; the end-to-end speedup of that image appears after the zoom.

Data: the Ideogram 4.6 ComfyUI bench (wavelet-diffusion experiments/comfyui_bench, tasks_ideo46.json, cell 8k): the official
template unchanged, arms full and ours_ext (the 8K preset extrapolated from the measured 4K calibration), same prompt and
seed per pair. Images are copied to data/e17/<idx>_{fullres,ours}_8k.jpg (native 8192 px, q93, git-ignored; prepare()
writes them if they are missing). Speedups are e2e_s full / e2e_s ours from each image's run JSON (sampler + VAE decode).

    ./render_clips.sh l x_explainers_ideo8k_v1.py E17_Ideogram8K   (480p15)   or h (1080p60, copied to clips/)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers: tx, col, badge, on_corner, to_rgba, OURS, SPD_C, RED)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)
GREEN = "#69F0AE"

E17 = os.path.join(SOC, "data", "e17")
SRC = "/home/bchao/bulk/jobs/out/comfyui_ideo46/main/ideogram46/8k"
ARM = {"fullres": "full", "ours": "ours_ext"}
N = 8192
# idx: prompt_index in random_1000.csv. ask: words copied from the prompt. bad: what full res made instead.
# win: [left, top, side] in native 8192 px, one window per arm (full res stays whole on 67006, so all three faces show). corner: where the badges sit.
PICKS = [
    dict(idx=67006, ask="a person lies on a surface, wearing a red top", bad="the face three times",
         win={"fullres": [0, 0, 8192], "ours": [4500, 1500, 3000]}, corner=DL),
    dict(idx=99285, ask="a large golden statue of Buddha", bad="only stripes",
         win={"fullres": [2900, 100, 3200], "ours": [2900, 100, 3200]}, corner=DL),
    dict(idx=42984, ask="pours hot water from a white teapot", bad="no scene",
         win={"fullres": [700, 1500, 4600], "ours": [700, 1500, 4600]}, corner=DR),
]


def prepare():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    os.makedirs(E17, exist_ok=True)
    for m in PICKS:
        for k, a in ARM.items():
            dst = f"{E17}/{m['idx']}_{k}_8k.jpg"
            if not os.path.exists(dst):
                Image.open(f"{SRC}/{a}/{m['idx']}.png").convert("RGB").save(dst, quality=93)


def speedup(idx):
    t = {k: json.load(open(f"{SRC}/{a}/{idx}.json"))["e2e_s"] for k, a in ARM.items()}
    return t["fullres"] / t["ours"]


# ================================================================== E17: Ideogram 4.6 at 8K, synced zoom (E15's layout)
class E17_Ideogram8K(Scene):
    """Full res (left) and ours (right) at 8192^2 on Ideogram 4.6 dev (native 4096^2); the zoom runs in sync and lands on
    the subject of the prompt in ours and the same region of full res, which has no scene."""

    PX = 900

    def construct(self):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        prepare()
        S, XS, Y0 = 6.3, (-3.35, 3.35), -0.3
        title = VGroup(tx("Ideogram 4.6 dev", 26, WHITE, bold=True), tx("at 8192²  ·  4× its native pixels", 24, GREY_B)) \
            .arrange(RIGHT, buff=0.3).move_to([0, 3.72, 0])
        self.add(title)
        old = None
        for m in PICKS:
            ims = {a: Image.open(f"{E17}/{m['idx']}_{a}_8k.jpg") for a in ("fullres", "ours")}
            for im_ in ims.values():
                im_.load()
            z = ValueTracker(0.0)

            def view(a, m=m, ims=ims, z=z):
                x0, y0, s = m["win"][a]
                t = smooth(float(np.clip(z.get_value(), 0, 1)))
                L, T_, W = t * x0, t * y0, (1 - t) * N + t * s
                box = [L, T_, L + W, T_ + W]                                       # native 8192 px
                return to_rgba(np.asarray(ims[a].resize((self.PX, self.PX), Image.BICUBIC, box=box, reducing_gap=2.0), np.uint8))
            pans = Group()
            for a, x in zip(("fullres", "ours"), XS):
                im = ImageMobject(view(a))
                im.height = S
                im.move_to([x, Y0, 0])
                im.add_updater(lambda mob, dt, a=a, x=x: (setattr(mob, "pixel_array", view(a)), mob.set_height(S), mob.move_to([x, Y0, 0])))
                pans.add(im)
            ask = VGroup(tx("the prompt asks for", 24, GREY_B), tx(f"“{m['ask']}”", 32, WHITE, bold=True)) \
                .arrange(RIGHT, buff=0.25).move_to([0, 3.2, 0])
            if ask.width > 13.2:
                ask.scale_to_fit_width(13.2)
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
                self.bring_to_front(cover, title)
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
