"""Roadmap token strip v1 (2026-12-22): manim version of the defense deck's roadmap strip (js/anims.js, roadmap).

Eight denoising steps from noise (left, t = 1) to image (right, t = 0), each a 64 x 64-cell token grid of the LoT
girl-and-corgi image. Each clip starts on the plain uniform strip and morphs into one mode, the way the JS strip
changes when a roadmap row lights up:
  uniform  plain baseline (every step, all tokens)       steps  fewer steps: every other step fades (distillation)
  cheap    cheaper tokens: the grids dim                 merge  token merging: alike neighbours (sky, grass) merge
  freq     SPEED: coarse grids early, full grid late     sfs    Spectral Tracing: this image stays coarse longer
  fov      Foveated: fine tokens at the fovea only       lot    LoT: the real 1,546-token layout
  all      every method together: steps fade, coarse first step, LoT layout after
Chain clips for the factors slide (one click per clip): merge_to_freq, freq_to_fov start where the previous clip ends.

Render at the strip's display aspect (1420 x 160 px on the slide, 2x pixels):
  manim -qh -r 2840,320 --media_dir media/R_<Mode> roadmap_strip_v1.py R_<Mode>
"""
import json
import os

from house import *
from tokfield import Atoms, Field, ease, lerp_state, morph_weights, seg, smooth

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
config.frame_width = config.frame_height * config.pixel_width / config.pixel_height   # 8 units high
NF, SIZE, GAP = 8, 8.0, 1.0                       # 8 fields of 8 units (160 px), 1 unit (20 px) apart
N = 64


def centers():
    w = NF * SIZE + (NF - 1) * GAP
    return [(-w / 2 + SIZE / 2 + k * (SIZE + GAP), 0.0) for k in range(NF)]


AT = Atoms(os.path.join(DATA, "girl_corgi.jpg"), N, seed=3)
LOT = AT.from_list([tuple(x) for x in json.load(open(os.path.join(DATA, "corgi_layout.json")))["layout"]])


def similar(coarse=4, fine=2, tol=18):
    """Token merging by redundancy (as the JS TokenStates.similar): a coarse block is one token when its cells
    look alike (max colour distance to the block mean <= tol on a 0..255 scale), else fine tokens."""
    C = AT.img * 255
    leaves = []
    for r in range(0, N, coarse):
        for c in range(0, N, coarse):
            blk = C[r:r + coarse, c:c + coarse].reshape(-1, 3)
            if np.abs(blk - blk.mean(0)).sum(1).max() <= tol:
                leaves.append((r, c, coarse))
            else:
                leaves += [(i, j, fine) for i in range(r, r + coarse, fine) for j in range(c, c + coarse, fine)]
    return AT.from_list(leaves)


def fovea(fr=22, fc=30, rad=13, fine=2, coarse=4):
    leaves = []
    for r in range(0, N, coarse):
        for c in range(0, N, coarse):
            if (r + coarse / 2 - fr) ** 2 + (c + coarse / 2 - fc) ** 2 <= rad * rad:
                leaves += [(i, j, fine) for i in range(r, r + coarse, fine) for j in range(c, c + coarse, fine)]
            else:
                leaves.append((r, c, coarse))
    return AT.from_list(leaves)


UNI = {s: AT.uniform(s) for s in (8, 4, 2)}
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

    def construct(self):
        self.fields = [Field(N, SIZE, c, pool=4096) for c in centers()]
        root = Group(*self.fields)
        self.add(root)
        tr = ValueTracker(0.0)
        root.add_updater(lambda m: self.frame(tr.get_value()))
        self.frame(0.0)
        if self.FROM == self.TO:
            self.play(tr.animate.set_value(0.5), run_time=0.5, rate_func=linear)
        else:
            d = self.MORPH + self.HOLD
            self.play(tr.animate.set_value(d), run_time=d, rate_func=linear)

    def frame(self, t):
        p = seg(t, 0.0, self.MORPH) if self.FROM != self.TO else 0.0
        for i, f in enumerate(self.fields):
            LA, fa, aa = mode_frame(self.FROM, i)
            LB, fb, ab = mode_frame(self.TO, i)
            nz = noise_of(i)
            A, B = AT.geom(LA, nz), AT.geom(LB, nz)
            st = lerp_state(A, B, morph_weights(AT, LA, LB, p, (32, 32), lag=0.4)) if p > 0 else A
            e = ease(p)
            gap = 0.2 * (fa + (fb - fa) * e)               # one gap = 0.2 of the finest token on screen
            ref = fa + (fb - fa) * e
            f.draw(st, gap_cells=gap, level_ref=ref, alpha=aa + (ab - aa) * e)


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
