"""Defense intro clips v2 (2026-12-22): the title loop and the three "structure" panels of the PhD defense deck.

v2 change: drawn with the raster engine tokfield_v2.py (copied from ../defense_tokens) in the Spectral Tracing look
instead of v1's lerped vector tokens. In v1 a 4 -> 1 merge slid and scaled four children into the parent, so for about
1 s the tokens overlapped and looked soft, stacked and see-through. In v2 every frame is a tiling of opaque rounded
squares on black, coloured by the mean of the image under each tile at that frame, with no outlines:
- uniform grid changes (16 -> 64 -> 256 -> 1,024 tokens and back) use the SFS edge-sliding re-tiling;
- quadtree changes (fovea, LoT layout, merge back) close the gaps between siblings and grow each child into its cell,
  block by block, staggered by distance (QuadMorph);
- the moving fovea merges or splits each block on its own as the gaze passes (per-block progress from gaze distance).
Same scenes, beats, timing, framing and baked labels as v1. Noise comes from one fixed field (unit variance per token at
every size) instead of v1's per-token hashed colours.
Gap (Brian, 2026-12-22): one constant gap in px at every token size (0.4 cells in T01 and P01, as the 32 x 32 grid;
0.2 cells in the 1-cell layouts), not 0.2 of each tile, so the 16 coarse start tokens no longer have wide black gaps. In
an edge slide a tile's gap is min(constant gap, 0.2 x its width), so new tiles grow in from zero width cleanly.
Corners (Brian, 2026-12-22): every token's corner radius is capped at 0.4 x the clip's constant gap (the radius of its
fine tokens), as the defense_tokens clips, so coarse tokens have the same small corners as fine tokens and no black
diamonds show where four tokens meet. (A 4 px cap, as v1, was tried first: with 3 px gaps it still showed diamonds.)

Scenes (render with render.sh, which passes the resolution):
  T01_TitleLoop      1920 x 1080, 16 s loop. Token grid + project label baked in (exact sync).
  P01_CoarseToFine    960 x 1080,  8 s loop. SPEED corgi: few large noisy tokens -> more, smaller, cleaner tokens.
  P02_Fovea           960 x 1080, 10 s loop. Camel and pyramid: fine tokens where the gaze is, coarse elsewhere; gaze moves.
  P03_Control         960 x 1080,  9 s loop. Girl riding a corgi: painted mask -> real LoT layout (1,546 of 4,096).
"""
import json
import os

from house import *
import tokfield_v2 as tf2
from tokfield_v2 import QuadMorph, ease, layout_from_list, seg, smooth, uniform_layout

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# panel clips are portrait: keep 8 units of height and match the width to the pixel aspect
config.frame_width = config.frame_height * config.pixel_width / config.pixel_height
PXU = config.pixel_height / config.frame_height     # pixels per unit (135 at 1080p)
N = 64


def lot_layout():
    return layout_from_list(N, [tuple(x) for x in json.load(open(os.path.join(DATA, "corgi_layout.json")))["layout"]])


NZ = (0.6, 0.4, 0.2)    # noise mix of the 16-, 8- and 4-cell stages (0 = clean mean colour)


def colour_fn(src, nz):
    return lambda x0, y0, x1, y1: tf2.mix_noise(src, nz, x0, y0, x1, y1)


class Loop(Scene):
    T = 8.0

    def build(self):
        raise NotImplementedError

    def frame(self, t):
        raise NotImplementedError

    def construct(self):
        self.root = Group()
        self.build()
        self.add(self.root)
        tr = ValueTracker(0.0)
        self.root.add_updater(lambda m: self.frame(tr.get_value()))
        self.frame(0.0)
        self.play(tr.animate.set_value(self.T), run_time=self.T, rate_func=linear)

    def begin_animations(self):
        # Hand the Cairo renderer the root alone: the camera extracts root's current family on every frame.
        super().begin_animations()
        self.moving_mobjects = [self.root]
        self.static_mobjects = []

    def raster(self, size_units, top_px, gap_cells, cx=0.0):
        """an ImageMobject of the field's on-screen pixel size; its top edge snapped to a whole pixel. gap_cells: the
        clip's constant gap; every corner radius is capped at 0.4 x that gap in px (the fine-token radius)."""
        self.P = int(round(size_units * PXU))
        tf2.RMAX_PX = 0.4 * gap_cells * self.P / N
        top = round(top_px * PXU / 135.0)
        self.r_center = np.array([cx, config.frame_height / 2 - (top + self.P / 2) / PXU, 0])
        arr = np.zeros((self.P, self.P, 4), np.uint8)
        arr[..., 3] = 255
        self.im = ImageMobject(arr)
        self.im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.im.height = self.P / PXU
        self.im.move_to(self.r_center)
        self.im_pts = self.im.points.copy()
        self.root.add(self.im)

    def show(self, img):
        # restore the exact corner points every frame: re-applying height/move_to drifts in float, and with nearest
        # sampling on a whole-pixel edge that drift once shifted the grid by 1 px (seen as a seam in v2's first render)
        self.im.pixel_array = tf2.rgba(img)
        self.im.points = self.im_pts.copy()

    def to_pt(self, rc):
        s = self.P / PXU
        return self.r_center + np.array([(rc[1] / N - 0.5) * s, (0.5 - rc[0] / N) * s, 0])

    def text(self, key, make):
        if not hasattr(self, "_txt"):
            self._txt = {}
        if key not in self._txt:
            self._txt[key] = make()
        return self._txt[key]

    def show_count(self, label, y, size):
        m = self.text(("count", label), lambda: tx(label, size, AMBER).move_to([0, y, 0]))
        if getattr(self, "_count", None) is not m:
            if getattr(self, "_count", None) is not None:
                self.root.remove(self._count)
            self._count = m
            self.root.add(m)


def gaze_marker(rad_units):
    dot = Dot(ORIGIN, radius=0.075, color=RED)
    ring = DashedVMobject(Circle(radius=rad_units, color=WHITE, stroke_width=2.5), num_dashes=36)
    return dot, ring


def catmull(P, x, closed=False):
    n = len(P) if closed else len(P) - 1
    x = (x % 1.0) * n if closed else float(np.clip(x, 0, 1)) * n
    k = int(x) % n if closed else min(int(x), n - 1)
    f = x - int(x) if closed else x - k
    if closed:
        p0, p1, p2, p3 = P[(k - 1) % n], P[k], P[(k + 1) % n], P[(k + 2) % n]
    else:
        p0, p1, p2, p3 = P[max(k - 1, 0)], P[k], P[k + 1], P[min(k + 2, n)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)


def fovea_u(qm, gaze, rad, width):
    """per-leaf merge progress of a two-level fovea: 0 (fine) inside rad, 1 (merged) outside, ramp of `width` atoms."""
    return smooth((qm.block_dist(gaze) - rad) / width + 0.5)


# ------------------------------------------------------------------ title loop
TITLE_PROJECTS = ["Spectral Progressive Diffusion · Spectral Tracing", "Foveated Diffusion", "Level-of-Token Diffusion"]


class T01_TitleLoop(Loop):
    """Coarse to fine over time (SPEED, Spectral Tracing) -> a moving fovea (Foveated Diffusion) -> tokens of many
    sizes (Level-of-Token Diffusion) -> back to the noisy coarse start. Grid and label sit where the slide had
    them (grid 500 px at top 330 px, label centred at 887 px); title and author stay HTML on the slide."""
    T = 16.0
    SIZE = 500 / 135
    LABEL_Y = 4 - 887 / 135
    LABEL_SIZE = 24
    PATH = np.array([[21, 27], [27, 37], [35, 46], [41, 37], [40, 28]], float)   # gaze (row, col) on 64 grid
    RAD = 13
    W_MOVE, W0, W1 = 6.0, 0.5, 1.9     # fovea ramp (atoms) while gliding; narrow at both ends so the layout is crisp
    GAP = 0.4                          # constant gap (atoms = cells) of every uniform grid, 3.1 px at 1080p

    def build(self):
        self.src = tf2.Source(os.path.join(DATA, "girl_corgi.jpg"), size=512, noise_res=512, seed=3)
        self.raster(self.SIZE, 330, self.GAP)
        self.gpx = self.GAP * self.P / N
        self.U2, self.U8, self.U16 = (uniform_layout(N, s) for s in (2, 8, 16))
        self.LOT = lot_layout()
        self.qf = QuadMorph(N, self.U2, self.U8)                       # the fovea: 2-cell tokens <-> 8-cell tokens
        g1 = self.gaze(1)
        u1 = fovea_u(self.qf, g1, self.RAD, self.W1)
        assert np.all((u1 == 0) | (u1 == 1)), "fovea at the end of the glide must be crisp"
        merged = u1.reshape(-1) > 0.5
        leaves = [(int(R), int(C), 8) for R, C in set(zip(self.qf.R[merged], self.qf.C[merged]))]
        leaves += [(int(r), int(c), 2) for r, c in zip(self.qf.r[~merged], self.qf.c[~merged])]
        self.FOV1 = layout_from_list(N, leaves)
        self.qc = QuadMorph(N, self.FOV1, self.LOT)                    # C: fovea -> LoT layout
        self.qd = QuadMorph(N, self.LOT, self.U16)                     # D: LoT -> 16 coarse tokens
        self.labels = [fit_width(tx(s, self.LABEL_SIZE, HR), 13).move_to([0, self.LABEL_Y, 0]) for s in TITLE_PROJECTS]
        for l in self.labels:
            l.set_opacity(0)
            self.root.add(l)
        self.dot, self.ring = gaze_marker(self.RAD * self.SIZE / N)
        self.root.add(self.ring, self.dot)

    def gaze(self, u):
        return catmull(self.PATH, u)

    def grid(self, t):
        """the token raster at time t, and the gaze position."""
        src, P = self.src, self.P
        g0, g1 = self.gaze(0), self.gaze(1)
        if t < 5.8:                                                   # A: coarse to fine while the noise clears
            m, nz = 4, NZ[0]
            for a, b, m1, n0, n1 in [(0.8, 1.9, 4, NZ[0], NZ[1]), (2.3, 3.4, 8, NZ[1], NZ[2]), (3.8, 4.9, 16, NZ[2], 0.0)]:
                if t >= a:
                    u = float(ease(seg(t, a, b)))
                    nz = n0 + (n1 - n0) * u
                    if t < b:
                        return tf2.uniform_frame(colour_fn(src, nz), m1, 2 * m1, u, P, gap_px=self.gpx), g0
                    m = 2 * m1
            return tf2.uniform_frame(colour_fn(src, nz), m, m, 1.0, P, gap_px=self.gpx), g0
        clean = colour_fn(src, 0.0)
        if t < 10.6:                                                  # B: the fovea
            if t < 7.1:                                               # periphery merges, far blocks first
                w = self.qf.weights(seg(t, 5.8, 7.1), focus=g0, lag=0.45, reverse=True)
                u = fovea_u(self.qf, g0, self.RAD, self.W0) * w
                return self.qf.frame(1.0, P, clean, u=u, gap=0.4), g0
            g = self.gaze(ease(seg(t, 7.1, 10.6)))
            wid = self.W0 + (self.W_MOVE - self.W0) * smooth(seg(t, 7.1, 7.7))
            wid = wid + (self.W1 - wid) * smooth(seg(t, 10.0, 10.6))
            return self.qf.frame(1.0, P, clean, u=fovea_u(self.qf, g, self.RAD, wid), gap=0.4), g
        if t < 14.1:                                                  # C: tokens of many sizes (real LoT layout)
            p = seg(t, 10.6, 12.1)
            return self.qc.frame(p, P, clean, focus=(26, 34), lag=0.45), g1
        # D: back to the noisy coarse start. The merge keeps the LoT gap (0.2 cells) so small tokens never shrink;
        # once all 16 blocks are whole, the gap eases to the constant uniform gap (0.4 cells, the look of frame 0).
        p = seg(t, 14.1, 15.2)
        g = 0.2 + (self.GAP - 0.2) * float(ease(seg(t, 15.1, 15.6)))
        if t >= 15.6:
            return tf2.uniform_frame(colour_fn(src, NZ[0]), 4, 4, 1.0, P, gap_px=self.gpx), g0
        return self.qd.frame(p, P, colour_fn(src, NZ[0] * float(ease(p))), focus=(32, 32), lag=0.3, reverse=True,
                             gap=g), g0

    def frame(self, t):
        img, gpos = self.grid(t)
        self.show(img)
        gaze_a = smooth(seg(t, 5.9, 6.3)) * (1 - smooth(seg(t, 10.5, 10.9)))
        self.dot.move_to(self.to_pt(gpos)).set_opacity(gaze_a)
        self.ring.move_to(self.to_pt(gpos)).set_stroke(opacity=0.85 * gaze_a)
        ops = [
            max(1 - smooth(seg(t, 5.5, 5.8)), smooth(seg(t, 15.3, 15.6))),
            smooth(seg(t, 5.8, 6.1)) * (1 - smooth(seg(t, 10.3, 10.6))),
            smooth(seg(t, 10.6, 10.9)) * (1 - smooth(seg(t, 13.9, 14.2))),
        ]
        for l, o in zip(self.labels, ops):
            l.set_opacity(o)


# ------------------------------------------------------------------ the three structure panels
PANEL_SIZE = 6.6
PANEL_TOP = 0.22 * 135          # px at 1080p (v1: grid top at 0.22 units)
COUNT_Y = -3.42
COUNT_SIZE = 34


class P01_CoarseToFine(Loop):
    """Diffusion resolves low frequencies first: 16 large noisy tokens -> 64 -> 256 -> 1,024 small clean tokens,
    then the next sample starts (the blocks merge back to 16 while the noise returns)."""
    T = 8.0
    GAP = 0.4               # constant gap (cells) of every grid, 5.6 px at 1080p

    def build(self):
        self.src = tf2.Source(os.path.join(DATA, "corgi.png"), size=512, noise_res=512, seed=1)
        self.raster(PANEL_SIZE, PANEL_TOP, self.GAP)
        self.qm = QuadMorph(N, uniform_layout(N, 2), uniform_layout(N, 16))     # merge back: 1,024 -> 16 tokens

    def frame(self, t):
        src, P = self.src, self.P
        if t >= 6.9 and t < 7.7:
            # merge back (quadtree: siblings close their gaps, no tile shrinks to a sliver), constant gap 0.4 cells
            p = seg(t, 6.9, 7.7)
            u = self.qm.progress(p, focus=(32, 32), lag=0.3, reverse=True)
            self.show(self.qm.frame(p, P, colour_fn(src, NZ[0] * float(ease(p))), u=u, gap=self.GAP))
            self.show_count(f"{self.qm.count(u):,} of 1,024 tokens", COUNT_Y, COUNT_SIZE)
            return
        m1, m2, u, nz = 4, 4, 0.0, NZ[0]
        if t < 6.9:
            for a, b, s, n0, n1 in [(0.8, 1.8, 4, NZ[0], NZ[1]), (2.3, 3.3, 8, NZ[1], NZ[2]), (3.8, 4.8, 16, NZ[2], 0.0)]:
                if t >= a:
                    m1, m2, u = s, 2 * s, float(ease(seg(t, a, b)))
                    nz = n0 + (n1 - n0) * u
        if u >= 1:
            m1 = m2
        self.show(tf2.uniform_frame(colour_fn(src, nz), m1, m2, u, P, gap_px=self.GAP * P / N))
        m = m1 if u < 0.5 else m2
        self.show_count(f"{m * m:,} of 1,024 tokens", COUNT_Y, COUNT_SIZE)


class P02_Fovea(Loop):
    """Vision is sharp only where we look: fine 1-cell tokens inside the fovea, merged 4x4 tokens outside.
    The gaze glides around a closed loop (pyramid -> camel head -> saddle); each block splits or merges on its own as
    the fovea edge passes it, so the token count stays at about 600."""
    T = 10.0
    RAD = 11
    WIDTH = 4.0
    LOOP = np.array([[21, 20], [15, 33], [30, 45], [41, 34], [38, 22]], float)   # gaze (row, col) on the 64 grid

    def build(self):
        self.src = tf2.Source(os.path.join(DATA, "camel.jpg"), size=512, noise_res=0)
        self.raster(PANEL_SIZE, PANEL_TOP, 0.2)
        self.qf = QuadMorph(N, uniform_layout(N, 1), uniform_layout(N, 4))
        self.dot, self.ring = gaze_marker(self.RAD * PANEL_SIZE / N)
        self.root.add(self.ring, self.dot)
        self.clean = colour_fn(self.src, 0.0)

    def gaze(self, t):
        return catmull(self.LOOP, t / self.T, closed=True)

    def frame(self, t):
        g = self.gaze(t)
        u = fovea_u(self.qf, g, self.RAD, self.WIDTH)
        self.show(self.qf.frame(1.0, self.P, self.clean, u=u, gap=0.2))
        p = self.to_pt(g)
        self.dot.move_to(p)
        self.ring.move_to(p).set_stroke(opacity=0.85)
        self.show_count("about 600 of 4,096 tokens", COUNT_Y, COUNT_SIZE)


class P03_Control(Loop):
    """A control signal marks which regions matter: the painted detail map of the LoT demo appears over the full
    grid, the grid merges into its real Level-of-Token layout (4,096 -> 1,546 tokens, far tokens first), the map
    fades, the layout holds, then the grid splits back."""
    T = 9.0
    MAP_ALPHA = 0.42

    def build(self):
        self.src = tf2.Source(os.path.join(DATA, "girl_corgi.jpg"), size=512, noise_res=0)
        self.raster(PANEL_SIZE, PANEL_TOP, 0.2)
        self.q = QuadMorph(N, uniform_layout(N, 1), lot_layout())
        self.clean = colour_fn(self.src, 0.0)
        m = np.asarray(Image.open(os.path.join(DATA, "girl_corgi_map.png")).convert("RGB"))
        a = np.where(m.sum(-1) > 0, 255, 0).astype(np.uint8)
        self.map_rgba = np.dstack([m, a]).astype(float)
        self.map = ImageMobject(self.map_rgba.astype(np.uint8))
        self.map.set(height=self.P / PXU).move_to(self.r_center)
        self.root.add(self.map)

    def frame(self, t):
        q = self.q
        if t < 7.2:                                                   # merge: far blocks first
            u = q.progress(seg(t, 2.2, 3.9), focus=(30, 32), lag=0.5, reverse=True)
        else:                                                         # split back: near blocks first
            u = np.where(q.sign > 0, 1 - q.weights(seg(t, 7.2, 8.4), focus=(30, 32), lag=0.4), 0.0)
        self.show(q.frame(1.0, self.P, self.clean, u=u, gap=0.2))
        o = smooth(seg(t, 1.0, 1.6)) * (1 - smooth(seg(t, 4.1, 4.7))) * self.MAP_ALPHA
        px = self.map_rgba.copy()
        px[:, :, 3] *= o
        self.map.pixel_array = px.astype(np.uint8)
        self.show_count(f"{q.count(u):,} of 4,096 tokens", COUNT_Y, COUNT_SIZE)
