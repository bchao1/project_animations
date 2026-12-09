"""Spectral Tracing X clip M8_Video, v7 (2026-12-09): Gordon's post 7/9, video results, full res vs ours.

v7 changes from x_clips_v6.py M8_Video (a co-author's editor comment on master-07, 2026-12-07: "put in the clip how much
[speedup] for each clip? also I think the videos might have been compressed"):
- Lossless frames. The Self-Forcing mp4s were written at about 1 Mbit/s (torchvision write_video defaults), and v6 also
  read JPEG q75 copies. v7 reads PNG frames: Self-Forcing decoded again from the saved final latents
  (../scratch/decode_sf_m8.py, GPU job m8-sfdec), Wan2.2 taken from its 33 Mbit/s mp4s. Each frame is resized once
  with Lanczos to its exact on-screen pixel size.
- Higher encode quality: manim's partial movie files use crf 12 instead of 23 (patched below).
- Per-clip speedups: each "ours" label shows that clip's speedup. The paper mean stays as a small grey line.

Per-clip speedups (wall_s full / ours, same runs as the paper means):
- Wan2.2 #64: 111.4 / 74.2 s = 1.50x. Run $WD_BULK/wan22_5b_benchmark/moviegen/720/runs.jsonl (198 prompts, mean 1.46x).
- Self-Forcing 720p: $WD_BULK/sf_chunk_benchmark/speed2_p200/720/s*/results.jsonl (200 prompts, mean 1.42x, job pods).
  Not fig6_picks_720.csv: its 1.21-1.25x come from the launcher run with shared CPU (findings/2026-10-23_sf-chunk-schedule.md).

    ./render_clips.sh l x_clips_m8_v7.py M8_Video    (480p15)
    ./render_clips.sh h x_clips_m8_v7.py M8_Video    (1080p60, copied to clips/M8_Video.mp4)
"""
import inspect
import os
import sys
import textwrap

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (house helpers, colors)
from x_clips_v6 import SOC, _title  # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

# manim 0.19 hard-codes crf 23 for every partial movie file; the clip is mostly moving video, so use crf 12.
import manim.scene.scene_file_writer as _sfw   # noqa: E402
_src = textwrap.dedent(inspect.getsource(_sfw.SceneFileWriter.open_partial_movie_stream))
assert '"crf": "23"' in _src
_ns = {}
exec("from __future__ import annotations\n" + _src.replace('"crf": "23"', '"crf": "12"'), _sfw.__dict__, _ns)
_sfw.SceneFileWriter.open_partial_movie_stream = _ns["open_partial_movie_stream"]

BULK = os.environ.get("WD_BULK", "/home/bchao/bulk/wd")
WAN_PNG = f"{BULK}/wan22_5b_benchmark/moviegen/720/png_m8"           # <arm>/001.png .. 121.png, 1280x704
SF_PNG = f"{BULK}/sf_chunk_benchmark/fig6_picks_720/png"              # p<idx>_{full,chunk0.01}/001.png .. 081.png
WAN = ("full", "cont30_jump_hybk0b50_fast", 24, 1.50, 1.46)          # arms, fps, this clip, paper mean (Table 3)
SF_MEAN = 1.42
SF_SPEED = {39: 1.47, 3: 1.42, 6: 1.48, 1: 1.39, 58: 1.44, 89: 1.42}  # per clip, 720p job-pod run
SF_ROUNDS = [(39, 3, 6), (1, 58, 89)]                                 # Fig. 6 left (39) + Brian's 720p picks
GREY = "#9E9E9E"


def _frames(d, w_units):
    """all PNG frames of a folder, resized with Lanczos to the on-screen pixel width of a w_units-wide mobject."""
    from PIL import Image
    px = round(config.pixel_width * w_units / config.frame_width)
    out = []
    for f in sorted(os.listdir(d)):
        im = Image.open(os.path.join(d, f)).convert("RGB")
        out.append(to_rgba(np.asarray(im.resize((px, round(px * im.height / im.width)), Image.LANCZOS))))
    return out


def _speed_badge(s, size=18):
    return badge(f"ours  {col(f'{s:.2f}× faster', SPD_C)}", size, OURS)


class M8_Video(Scene):
    """Video results, full res vs ours, same prompt and seed, played in sync: the bidirectional Wan2.2-TI2V-5B, then
    the autoregressive Self-Forcing (distilled from Wan2.1-T2V-1.3B), six clips, three at a time. Each "ours" video
    carries its own speedup; the paper mean is the grey line under the videos."""

    def player(self, frames, w, pos):
        t = ValueTracker(0)
        ms = []
        n = min(len(f) for f in frames)
        for F, p in zip(frames, pos):
            m = ImageMobject(F[0])
            m.width = w
            m.move_to(p)
            m.add_updater(lambda m, dt, F=F: setattr(m, "pixel_array", F[min(n - 1, int(t.get_value()))]))
            ms.append(m)
        return t, n, Group(*ms)

    def construct(self):
        # Wan2.2: one large pair, labels above, this clip's speedup and the paper mean below; block centred
        W_, XL, XR = 6.6, -3.45, 3.45
        h = W_ * 704 / 1280
        Y = -0.2
        a, b, fps, s, mean = WAN
        hdr = _title("Wan2.2-TI2V-5B", "bidirectional").move_to([0, Y + h / 2 + 1.05, 0])
        lab = VGroup(tx("full resolution", 28).move_to([XL, Y + h / 2 + 0.35, 0]),
                     tx("Spectral Tracing (ours)", 28, OURS).move_to([XR, Y + h / 2 + 0.35, 0]))
        t, n, g = self.player([_frames(os.path.join(WAN_PNG, a), W_), _frames(os.path.join(WAN_PNG, b), W_)], W_,
                              [[XL, Y, 0], [XR, Y, 0]])
        sp_ = tx(f"{s:.2f}× faster", 32, SPD_C, bold=True).move_to([XR, Y - h / 2 - 0.42, 0])
        avg = tx(f"{mean:.2f}× faster on average over all prompts", 22, GREY).move_to([0, Y - h / 2 - 1.0, 0])
        self.add(hdr, lab, g, sp_, avg)
        self.wait(0.3)
        self.play(t.animate.set_value(n - 1), run_time=(n - 1) / fps, rate_func=linear)
        self.wait(0.5)
        # Self-Forcing: three pairs at a time, full res on top, ours below, labels as corner badges
        w = 4.5
        h = w * 720 / 1248
        XS, gap = (-4.65, 0.0, 4.65), 0.22
        YT, YB = 0.05 + (h + gap) / 2, 0.05 - (h + gap) / 2
        hdr2 = _title("Self-Forcing", "autoregressive, distilled from Wan2.1-T2V-1.3B").move_to([0, YT + h / 2 + 0.5, 0])
        avg2 = tx(f"{SF_MEAN:.2f}× faster on average over all prompts", 22, GREY).move_to([0, YB - h / 2 - 0.45, 0])
        old = Group(hdr, lab, g, sp_, avg)
        for k, picks in enumerate(SF_ROUNDS):
            fr = [_frames(os.path.join(SF_PNG, f"p{p:04d}_full"), w) for p in picks] + \
                 [_frames(os.path.join(SF_PNG, f"p{p:04d}_chunk0.01"), w) for p in picks]
            t, n, g = self.player(fr, w, [[x, YT, 0] for x in XS] + [[x, YB, 0] for x in XS])
            tags = VGroup(*[on_corner(badge("full resolution", 18, WHITE), m, UL, buff=0.07) for m in g[:3]],
                          *[on_corner(_speed_badge(SF_SPEED[p]), m, UL, buff=0.07) for p, m in zip(picks, g[3:])])
            grp = Group(g, tags)
            # dip to black (v6): the video ImageMobjects reset their pixel_array every frame, so FadeOut on them does
            # nothing. A black cover fades in over the old clips, the clips are swapped under it, and it fades out.
            if k == 0:
                cover = Rectangle(width=config.frame_width + 1, height=config.frame_height + 1, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1)
            else:      # only the video grid; the title and the mean stay
                cover = Rectangle(width=3 * w + 2 * (XS[1] - XS[0] - w) + 0.3, height=2 * h + gap + 0.3, stroke_width=0,
                                  fill_color=BLACK, fill_opacity=1).move_to([0, (YT + YB) / 2, 0])
            for m in old:
                m.clear_updaters()
            self.play(FadeIn(cover), run_time=0.35)
            self.remove(*old.get_family())
            if k == 0:
                self.add(hdr2, avg2)
            self.add(grp)
            self.bring_to_front(cover)
            self.play(FadeOut(cover), run_time=0.35)
            self.remove(cover)
            self.play(t.animate.set_value(n - 1), run_time=(n - 1) / 16, rate_func=linear)
            self.wait(0.4)
            old = grp
        self.wait(0.6)
