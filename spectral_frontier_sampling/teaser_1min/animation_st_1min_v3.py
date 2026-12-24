"""Spectral Tracing: 1-minute teaser, v3 (2026-12-23). Manim part.

v3: c9 caption shortened to one line (v2's two lines touched the "2K (2048 × 2048)" label).
v2: end card authors on their own line (24) with "Stanford University" under it; v1's single line was 1900 px wide.

The 1-min cut reuses the picked X launch clips (../social/clips/, rendered by ../social/x_clips_*.py). This script
renders only what the clips lack, in the house style (CMU Serif, Pango markup, black, SPEED v8 sizes):
  T0_Title    title card
  T9_End      end card (numbers from the arXiv paper 2612.12113 and the final X thread)
  CaptionPNGs one transparent 1920x1080 PNG per caption (house caption: size 28, y = -3.5, width <= 13.2)
build_1min_v3.py trims, speeds and places the clips, overlays the captions and concatenates everything.

    ./render.sh            (renders these scenes at 1080p60, then runs build_1min_v3.py)
"""
from manim import *
import json
import os
import re

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "animation_st_1min_v3"
CAPS_JSON = os.path.join(HERE, "captions_v3.json")
CAP_DIR = os.path.join(HERE, "media", "captions_v3")

config.background_color = BLACK
config.disable_caching = True
config.text_dir = os.path.join(HERE, "media", "texts", str(os.getpid()))
# parallel renders race on manim's mkdir calls (network disk): make the media dirs once at import
for _d in (("videos", NAME, "1080p60", "partial_movie_files"), ("images", NAME)):
    os.makedirs(os.path.join(HERE, "media", *_d), exist_ok=True)

# ------------------------------------------------------------------ style (SPEED v8 / SFS v13)
FONT = "CMU Serif"
MATHFONT = "Latin Modern Math"
FRONT = "#FFCA28"      # ours
DIM = "#8A8A8A"
CAPTION_Y = -3.5
CAPTION_W = 13.2
MATHCH = set("×→≈∼−∈≤≥·≲⋯")


def mathify(s):
    return "".join(f'<span font_family="{MATHFONT}">{c}</span>' if c in MATHCH else c for c in s)


def tx(s, size=30, color=WHITE, bold=False, italic=False):
    if bold:
        s = f"<b>{s}</b>"
    if italic:
        s = f"<i>{s}</i>"
    return MarkupText(mathify(s), font=FONT, font_size=size, color=color)


def split2(s):
    """split a caption into two lines at the space closest to the middle."""
    sp = [k for k, c in enumerate(s) if c == " "]
    k = min(sp, key=lambda i: abs(i - len(s) / 2))
    return [s[:k], s[k + 1:]]


def caption_mob(s, size=28):
    s = re.sub(r"(\d) × (\d)", "\\1\u00a0×\u00a0\\2", s)
    c = tx(s, size)
    if c.width > CAPTION_W:
        c = VGroup(*[tx(p, size - 2) for p in split2(s)]).arrange(DOWN, buff=0.12)
        if c.width > CAPTION_W:
            c.scale_to_fit_width(CAPTION_W)
    c.move_to([0, CAPTION_Y, 0])
    if c.get_bottom()[1] < -3.85:
        c.shift(UP * (-3.85 - c.get_bottom()[1]))
    return c


TITLE = "Spectral Tracing for Fast Diffusion"


class T0_Title(Scene):
    def construct(self):
        t = tx(TITLE, 56, bold=True).move_to([0, 0.45, 0])
        u = tx("A training-free sampler that grows each latent along its spectral frontier", 28, GREY_B
               ).move_to([0, -0.35, 0])
        self.add(t, u)
        self.wait(3.0)
        self.play(FadeOut(t), FadeOut(u), run_time=0.5)


class T9_End(Scene):
    def construct(self):
        t = tx(TITLE, 56, bold=True).move_to([0, 1.25, 0])
        h = tx("4.7× faster at 2K  ·  6.75× at 4K  ·  works on video  ·  training-free", 30, FRONT
               ).move_to([0, 0.35, 0])
        u = tx("arXiv 2612.12113  ·  bchao1.github.io/spectral-tracing", 28, DIM).move_to([0, -0.5, 0])
        v = tx("Ting-Hsun Chi*, Brian Chao*, Lior Yariv, Howard Xiao, Gordon Wetzstein", 24, DIM).move_to([0, -1.2, 0])
        w = tx("Stanford University", 24, DIM).move_to([0, -1.65, 0])
        self.play(FadeIn(Group(t, h, u, v, w)), run_time=0.4)
        self.wait(5.2)


class CaptionPNGs(Scene):
    """Writes media/captions_v3/<id>.png (RGBA, transparent background) for every caption in captions_v3.json."""

    def construct(self):
        os.makedirs(CAP_DIR, exist_ok=True)
        caps = json.load(open(CAPS_JSON))
        self.camera.background_opacity = 0.0
        for cid, s in caps.items():
            c = caption_mob(s)
            self.add(c)
            self.renderer.update_frame(self)
            a = np.array(self.renderer.get_frame())
            Image.fromarray(a, "RGBA").save(os.path.join(CAP_DIR, f"{cid}.png"))
            self.remove(c)
        self.wait(0.1)
