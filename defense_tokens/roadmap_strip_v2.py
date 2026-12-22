"""Roadmap token strip v2 (2026-12-22): manim version of the defense deck's roadmap strip (js/anims.js, roadmap).

v2 change (pilot): drawn with the raster engine tokfield_v2.py in the Spectral Tracing look. Every frame is a tiling of
opaque rounded squares (block-mean colours, black gaps, no outlines). Quadtree changes (merge, freq after merge, fov,
lot) close the gaps between siblings and grow each child into its cell instead of sliding stacked, see-through copies;
uniform -> uniform changes use the SFS edge-sliding re-tiling. Token counts per cell are the v1 counts (Brian,
2026-12-22): 64 atoms per side, uniform 32 x 32, merge 16 / 32, freq 8 / 16 / 32, fov 16 / 32, LoT its real 1,546-token
layout. Noise is one fixed field (unit variance per token at every size), not per-token colours.
One constant gap for every token size: 0.4 atoms (2 px at 2840 x 320, 1 px on the slide), the gap of the uniform 32 x 32
tokens (Brian: the coarse gaps were far too big). LoT's 1-atom tokens get 0.2 of their width (as before).

Eight denoising steps from noise (left, t = 1) to image (right, t = 0), each a token grid of the LoT
girl-and-corgi image. Each clip starts on the plain uniform strip and morphs into one mode, the way the JS strip
changes when a roadmap row lights up:
  uniform  plain baseline (every step, all tokens)       steps  fewer steps: every other step fades (distillation)
  cheap    cheaper tokens: the grids dim                 merge  token merging: alike neighbours (sky, grass) merge
  freq     SPEED: coarse grids early, full grid late     sfs    Spectral Tracing: this image stays coarse longer
  fov      Foveated: fine tokens at the fovea only       lot    LoT: the real 1,546-token layout
  all      every method together: steps fade, coarse first step, LoT layout after
Chain clips for the factors slide (one click per clip): merge_to_freq, freq_to_fov start where the previous clip ends.

Render at the strip's display aspect (1420 x 160 px on the slide, 2x pixels):
  manim -qh -r 2840,320 --media_dir media/R_<Mode>_v2 roadmap_strip_v2.py R_<Mode>
"""
import json
import os

from house import *
import tokfield_v2 as tf2
from tokfield_v2 import QuadMorph, ease, layout_from_list, seg, uniform_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
config.frame_width = config.frame_height * config.pixel_width / config.pixel_height   # 8 units high
NF, SIZE, GAP = 8, 8.0, 1.0                       # 8 fields of 8 units (160 px), 1 unit (20 px) apart
TOKGAP = 0.4                                      # constant token gap in atoms, every token size
N = 64                                            # atoms per side (as v1)

SRC = tf2.Source(os.path.join(DATA, "girl_corgi.jpg"), size=512, noise_res=512, seed=3)
IMG_N = np.asarray(Image.open(os.path.join(DATA, "girl_corgi.jpg")).convert("RGB").resize((N, N), Image.BOX), float) / 255.0
LOT = layout_from_list(64, [tuple(x) for x in json.load(open(os.path.join(DATA, "corgi_layout.json")))["layout"]])


def similar(coarse=4, fine=2, tol=18):
    """Token merging by redundancy (as the JS TokenStates.similar): a coarse block is one token when its cells
    look alike (max colour distance to the block mean <= tol on a 0..255 scale), else fine tokens."""
    C = IMG_N * 255
    leaves = []
    for r in range(0, N, coarse):
        for c in range(0, N, coarse):
            blk = C[r:r + coarse, c:c + coarse].reshape(-1, 3)
            if np.abs(blk - blk.mean(0)).sum(1).max() <= tol:
                leaves.append((r, c, coarse))
            else:
                leaves += [(i, j, fine) for i in range(r, r + coarse, fine) for j in range(c, c + coarse, fine)]
    return layout_from_list(N, leaves)


def fovea(fr=22, fc=30, rad=13, fine=2, coarse=4):
    leaves = []
    for r in range(0, N, coarse):
        for c in range(0, N, coarse):
            if (r + coarse / 2 - fr) ** 2 + (c + coarse / 2 - fc) ** 2 <= rad * rad:
                leaves += [(i, j, fine) for i in range(r, r + coarse, fine) for j in range(c, c + coarse, fine)]
            else:
                leaves.append((r, c, coarse))
    return layout_from_list(N, leaves)


UNI = {s: uniform_layout(N, s) for s in (8, 4, 2)}
UNI_OF = {id(v): k for k, v in UNI.items()}
MERGE, FOV = similar(), fovea()


def mode_frame(mode, i):
    """(layout, finest cell size, alpha) of step i (0 = noise ... 7 = image) in a mode, as js/anims.js apply()."""
    t = 1 - i / (NF - 1)
    dim = mode in ("steps", "all") and i % 2 == 1
    alpha = 0.1 if dim else 0.45 if mode == "cheap" else 1.0
    if mode == "merge":
        return MERGE, 2, alpha
    if mode == "freq":
        return UNI[8 if t > 0.8 else 4 if t > 0.45 else 2], 2, alpha
    if mode == "sfs":
        return UNI[8 if t > 0.6 else 4 if t > 0.25 else 2], 2, alpha
    if mode == "fov":
        return FOV, 2, alpha
    if mode == "lot":
        return LOT, 1, alpha
    if mode == "all":
        return (UNI[8], 2, alpha) if t > 0.8 else (LOT, 1, alpha)
    return UNI[2], 2, alpha


def noise_of(i):
    return min(0.92, 0.95 * (1 - i / (NF - 1)))


class Strip(Scene):
    FROM, TO = "uniform", "uniform"
    MORPH, HOLD = 1.2, 0.3
    LAG = 0.25                                    # gentle stagger of quadtree blocks from the centre (v1: 0.4)

    def construct(self):
        W, H = config.pixel_width, config.pixel_height
        self.pf = int(round(SIZE * H / config.frame_height))           # field side in px (320 at 2840 x 320)
        self.pitch = (SIZE + GAP) * H / config.frame_height
        self.W, self.H = W, H
        self.morphs = {}
        arr = np.zeros((H, W, 4), np.uint8)
        arr[..., 3] = 255
        self.im = ImageMobject(arr)
        self.im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.im.height = config.frame_height
        self.im.move_to(ORIGIN)
        self.add(self.im)
        tr = ValueTracker(0.0)
        self.im.add_updater(lambda m: self.frame(tr.get_value()))
        self.frame(0.0)
        if self.FROM == self.TO:
            self.play(tr.animate.set_value(0.5), run_time=0.5, rate_func=linear)
        else:
            d = self.MORPH + self.HOLD
            self.play(tr.animate.set_value(d), run_time=d, rate_func=linear)

    def field(self, i, p):
        LA, fa, aa = mode_frame(self.FROM, i)
        LB, fb, ab = mode_frame(self.TO, i)
        nz = noise_of(i)
        colour = lambda x0, y0, x1, y1: tf2.mix_noise(SRC, nz, x0, y0, x1, y1)
        P = self.pf
        if id(LA) in UNI_OF and id(LB) in UNI_OF and LA is not LB and p > 0:
            # uniform -> uniform: SFS edge-sliding re-tiling (no stagger)
            img = tf2.uniform_frame(colour, N // UNI_OF[id(LA)], N // UNI_OF[id(LB)], float(ease(p)), P, ss=3,
                                    gap_px=TOKGAP * P / N)
        else:
            key = (id(LA), id(LB))
            if key not in self.morphs:
                self.morphs[key] = QuadMorph(N, LA, LB)
            img = self.morphs[key].frame(p, P, colour, focus=(N / 2, N / 2), lag=self.LAG, ss=3, gap_const=TOKGAP)
        return img * (aa + (ab - aa) * float(ease(p)))

    def frame(self, t):
        p = seg(t, 0.0, self.MORPH) if self.FROM != self.TO else 0.0
        if getattr(self, "_p", None) == p:
            return
        self._p = p
        out = np.zeros((self.H, self.W, 3))
        for i in range(NF):
            x0 = int(round(i * self.pitch))
            out[:, x0:x0 + self.pf] = self.field(i, p)
        self.im.pixel_array = tf2.rgba(out)
        self.im.height = config.frame_height
        self.im.move_to(ORIGIN)


def _mk(name, a, b):
    return type(name, (Strip,), {"FROM": a, "TO": b})


R_Uniform = _mk("R_Uniform", "uniform", "uniform")
R_Steps = _mk("R_Steps", "uniform", "steps")
R_Cheap = _mk("R_Cheap", "uniform", "cheap")
R_Merge = _mk("R_Merge", "uniform", "merge")
R_Freq = _mk("R_Freq", "uniform", "freq")
R_Sfs = _mk("R_Sfs", "uniform", "sfs")
R_Fov = _mk("R_Fov", "uniform", "fov")
R_Lot = _mk("R_Lot", "uniform", "lot")
R_All = _mk("R_All", "uniform", "all")
R_MergeToFreq = _mk("R_MergeToFreq", "merge", "freq")
R_FreqToFov = _mk("R_FreqToFov", "freq", "fov")
