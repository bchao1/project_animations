"""Defense intro clips v1 (2026-12-22): the title loop and the three "structure" panels of the PhD defense deck.

Replaces two JS token-grid animations of ~/slides (title: hero-proj loop; structure: three TokenFields) with manim
clips in the house token look. Every frame is a pure function of time (tokfield.py), and each clip's state at
t = T equals its state at t = 0, so the clips loop without a seam.

Scenes (render with render.sh, which passes the resolution):
  T01_TitleLoop      1920 x 1080, 16 s loop. Token grid + project label baked in (exact sync).
  P01_CoarseToFine    960 x 1080,  8 s loop. SPEED corgi: few large noisy tokens -> more, smaller, cleaner tokens.
  P02_Fovea           960 x 1080, 10 s loop. Camel and pyramid: fine tokens where the gaze is, coarse elsewhere; gaze moves.
  P03_Control         960 x 1080,  9 s loop. Girl riding a corgi: painted mask -> real LoT layout (1,546 of 4,096).
"""
import json
import os

from house import *
from tokfield import (Atoms, Field, count_tokens, ease, fovea_state, lerp_state, morph_weights, seg, smooth)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# panel clips are portrait: keep 8 units of height and match the width to the pixel aspect
config.frame_width = config.frame_height * config.pixel_width / config.pixel_height
PXU = config.pixel_height / config.frame_height     # pixels per unit (135 at 1080p)


def lot_layout():
    return [tuple(x) for x in json.load(open(os.path.join(DATA, "corgi_layout.json")))["layout"]]


NZ = (0.6, 0.4, 0.2)    # noise mix of the 16-, 8- and 4-cell stages (0 = clean mean colour)


class Loop(Scene):
    T = 8.0

    def build(self):
        raise NotImplementedError

    def frame(self, t):
        raise NotImplementedError

    def construct(self):
        # Everything lives in one Group with an updater, so manim treats it as moving and redraws it every
        # frame (a scene-level updater leaves the mobjects in the frozen static background).
        self.root = Group()
        self.build()
        self.add(self.root)
        tr = ValueTracker(0.0)
        self.root.add_updater(lambda m: self.frame(tr.get_value()))
        self.frame(0.0)
        self.play(tr.animate.set_value(self.T), run_time=self.T, rate_func=linear)

    def begin_animations(self):
        # The Cairo renderer flattens the moving families once per play() and keeps drawing that list, so
        # tokens and counts swapped in later would go missing or stay stale. Hand it the root alone: the
        # camera extracts root's current family on every frame.
        super().begin_animations()
        self.moving_mobjects = [self.root]
        self.static_mobjects = []

    # cached text: counts and labels change instantly
    def text(self, key, make):
        if not hasattr(self, "_txt"):
            self._txt = {}
        if key not in self._txt:
            self._txt[key] = make()
        return self._txt[key]

    def show_count(self, n, total, y, size):
        m = self.text(("count", n), lambda: tx(f"{n:,} of {total:,} tokens", size, AMBER).move_to([0, y, 0]))
        if getattr(self, "_count", None) is not m:
            if getattr(self, "_count", None) is not None:
                self.root.remove(self._count)
            self._count = m
            self.root.add(m)


def gaze_marker(rad_units):
    dot = Dot(ORIGIN, radius=0.075, color=RED)
    ring = DashedVMobject(Circle(radius=rad_units, color=WHITE, stroke_width=2.5), num_dashes=36)
    return dot, ring


# ------------------------------------------------------------------ title loop
TITLE_PROJECTS = ["Spectral Progressive Diffusion · Spectral Tracing", "Foveated Diffusion", "Level-of-Token Diffusion"]


class T01_TitleLoop(Loop):
    """Coarse to fine over time (SPEED, Spectral Tracing) -> a moving fovea (Foveated Diffusion) -> tokens of many
    sizes (Level-of-Token Diffusion) -> back to the noisy coarse start. Grid and label sit where the slide had
    them (grid 500 px at top 330 px, label centred at 887 px); title and author stay HTML on the slide."""
    T = 16.0
    SIZE = 500 / 135
    CY = 4 - 580 / 135
    LABEL_Y = 4 - 887 / 135
    LABEL_SIZE = 24
    PATH = np.array([[21, 27], [27, 37], [35, 46], [41, 37], [40, 28]], float)   # gaze (row, col) on 64 grid
    RAD = 13

    def build(self):
        self.at = Atoms(os.path.join(DATA, "girl_corgi.jpg"), 64, seed=3)
        at = self.at
        self.field = Field(64, self.SIZE, (0, self.CY), pool=4096)
        self.root.add(self.field)
        self.U = {s: at.uniform(s) for s in (16, 8, 4, 2)}
        self.LOT = at.from_list(lot_layout())
        self.labels = [fit_width(tx(s, self.LABEL_SIZE, HR), 13).move_to([0, self.LABEL_Y, 0]) for s in TITLE_PROJECTS]
        for l in self.labels:
            l.set_opacity(0)
            self.root.add(l)
        self.dot, self.ring = gaze_marker(self.RAD * self.SIZE / 64)
        self.root.add(self.ring, self.dot)

    def gaze(self, u):
        """Catmull-Rom spline through PATH, u in [0, 1]."""
        P = self.PATH
        n = len(P) - 1
        x = np.clip(u, 0, 1) * n
        k = min(int(x), n - 1)
        f = x - k
        p0, p1, p2, p3 = P[max(k - 1, 0)], P[k], P[k + 1], P[min(k + 2, n)]
        return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)

    def to_pt(self, rc):
        return np.array([(rc[1] / 64 - 0.5) * self.SIZE, self.CY + (0.5 - rc[0] / 64) * self.SIZE, 0])

    def frame(self, t):
        at, U = self.at, self.U
        g0, g1 = self.gaze(0), self.gaze(1)
        gap, ref, gaze_a, gpos = 0.4, 2.0, 0.0, g0
        splits = [(0.8, 1.9, 16, 8, NZ[0], NZ[1]), (2.3, 3.4, 8, 4, NZ[1], NZ[2]), (3.8, 4.9, 4, 2, NZ[2], 0.0)]
        if t < 5.8:                                                   # A: coarse to fine while the noise clears
            st = at.geom(U[16], NZ[0])
            for a, b, s0, s1, n0, n1 in splits:
                if t >= a:
                    p = seg(t, a, b)
                    A, B = at.geom(U[s0], n0), at.geom(U[s1], n1)
                    st = lerp_state(A, B, morph_weights(at, U[s0], U[s1], p, (32, 32), lag=0.4))
        elif t < 10.6:                                                # B: the fovea
            if t < 7.1:
                p = seg(t, 5.8, 7.1)
                A = at.geom(U[2])
                B = fovea_state(at, g0, self.RAD, 2, 8)
                st = lerp_state(A, B, morph_weights(at, U[8], U[8], p, g0, lag=0.45, reverse=True))
            else:
                gpos = self.gaze(ease(seg(t, 7.1, 10.6)))
                st = fovea_state(at, gpos, self.RAD, 2, 8)
            gaze_a = smooth(seg(t, 5.9, 6.3)) * (1 - smooth(seg(t, 10.5, 10.9)))
        elif t < 14.1:                                                # C: tokens of many sizes (real LoT layout)
            p = seg(t, 10.6, 12.1)
            A = fovea_state(at, g1, self.RAD, 2, 8)
            B = at.geom(self.LOT)
            st = lerp_state(A, B, morph_weights(at, U[8], U[8], p, (26, 34), lag=0.45))
            gpos = g1
            gaze_a = 1 - smooth(seg(t, 10.5, 10.9))
            e = ease(p)
            gap, ref = 0.4 + (0.25 - 0.4) * e, 2.0 - e
        else:                                                         # D: back to the noisy coarse start
            p = seg(t, 14.1, 15.4)
            A = at.geom(self.LOT)
            B = at.geom(U[16], NZ[0])
            st = lerp_state(A, B, morph_weights(at, U[16], U[16], p, (32, 32), lag=0.3, reverse=True))
            e = ease(p)
            gap, ref = 0.25 + 0.15 * e, 1.0 + e
        self.field.draw(st, gap_cells=gap, level_ref=ref)
        # gaze marker
        self.dot.move_to(self.to_pt(gpos)).set_opacity(gaze_a)
        self.ring.move_to(self.to_pt(gpos)).set_stroke(opacity=0.85 * gaze_a)
        # labels: one per phase, switched right before the phase's first morph
        ops = [
            max(1 - smooth(seg(t, 5.5, 5.8)), smooth(seg(t, 15.3, 15.6))),
            smooth(seg(t, 5.8, 6.1)) * (1 - smooth(seg(t, 10.3, 10.6))),
            smooth(seg(t, 10.6, 10.9)) * (1 - smooth(seg(t, 13.9, 14.2))),
        ]
        for l, o in zip(self.labels, ops):
            l.set_opacity(o)


# ------------------------------------------------------------------ the three structure panels
PANEL_SIZE = 6.6
PANEL_CY = 4 - 0.22 - PANEL_SIZE / 2
COUNT_Y = -3.42
COUNT_SIZE = 34


class P01_CoarseToFine(Loop):
    """Diffusion resolves low frequencies first: 16 large noisy tokens -> 64 -> 256 -> 1,024 small clean tokens,
    then the next sample starts (merge back while the noise returns)."""
    T = 8.0

    def build(self):
        self.at = Atoms(os.path.join(DATA, "corgi.png"), 64, seed=1)
        self.U = {s: self.at.uniform(s) for s in (16, 8, 4, 2)}
        self.field = Field(64, PANEL_SIZE, (0, PANEL_CY), pool=1024)
        self.root.add(self.field)

    def frame(self, t):
        at, U = self.at, self.U
        splits = [(0.8, 1.8, 16, 8, NZ[0], NZ[1]), (2.3, 3.3, 8, 4, NZ[1], NZ[2]), (3.8, 4.8, 4, 2, NZ[2], 0.0)]
        if t < 6.9:
            st = at.geom(U[16], NZ[0])
            for a, b, s0, s1, n0, n1 in splits:
                if t >= a:
                    p = seg(t, a, b)
                    st = lerp_state(at.geom(U[s0], n0), at.geom(U[s1], n1),
                                    morph_weights(at, U[s0], U[s1], p, (32, 32), lag=0.4))
        else:
            p = seg(t, 6.9, 7.7)
            st = lerp_state(at.geom(U[2]), at.geom(U[16], NZ[0]),
                            morph_weights(at, U[16], U[16], p, (32, 32), lag=0.3, reverse=True))
        self.field.draw(st, gap_cells=0.4, level_ref=2.0)
        self.show_count(count_tokens(st), 1024, COUNT_Y, COUNT_SIZE)


class P02_Fovea(Loop):
    """Vision is sharp only where we look: fine 1-cell tokens inside the fovea, merged 4x4 tokens outside.
    The gaze glides around a closed loop (pyramid -> camel head -> saddle), so the clip loops without a seam."""
    T = 10.0
    RAD = 11
    LOOP = np.array([[21, 20], [15, 33], [30, 45], [41, 34], [38, 22]], float)   # gaze (row, col) on the 64 grid

    def build(self):
        self.at = Atoms(os.path.join(DATA, "camel.jpg"), 64, seed=2)
        self.field = Field(64, PANEL_SIZE, (0, PANEL_CY), gap_cells=0.2, pool=4096)
        self.root.add(self.field)
        self.dot, self.ring = gaze_marker(self.RAD * PANEL_SIZE / 64)
        self.root.add(self.ring, self.dot)

    def gaze(self, t):
        """Closed Catmull-Rom loop through LOOP, one lap per T."""
        P, n = self.LOOP, len(self.LOOP)
        x = (t / self.T % 1.0) * n
        k = int(x) % n
        f = x - int(x)
        p0, p1, p2, p3 = P[(k - 1) % n], P[k], P[(k + 1) % n], P[(k + 2) % n]
        return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)

    def frame(self, t):
        g = self.gaze(t)
        st = fovea_state(self.at, g, self.RAD, 1, 4)
        self.field.draw(st, gap_cells=0.2, level_ref=1.0)
        p = np.array([(g[1] / 64 - 0.5) * PANEL_SIZE, PANEL_CY + (0.5 - g[0] / 64) * PANEL_SIZE, 0])
        self.dot.move_to(p)
        self.ring.move_to(p).set_stroke(opacity=0.85)
        self.show_count(count_tokens(st), 4096, COUNT_Y, COUNT_SIZE)


class P03_Control(Loop):
    """A control signal marks which regions matter: the painted detail map of the LoT demo appears over the full
    grid, the grid merges into its real Level-of-Token layout (4,096 -> 1,546 tokens, far tokens first), the map
    fades, the layout holds, then the grid splits back."""
    T = 9.0
    MAP_ALPHA = 0.42

    def build(self):
        self.at = Atoms(os.path.join(DATA, "girl_corgi.jpg"), 64, seed=4)
        self.U1 = self.at.uniform(1)
        self.LOT = self.at.from_list(lot_layout())
        self.field = Field(64, PANEL_SIZE, (0, PANEL_CY), gap_cells=0.2, pool=4096)
        self.root.add(self.field)
        m = np.asarray(Image.open(os.path.join(DATA, "girl_corgi_map.png")).convert("RGB"))
        a = np.where(m.sum(-1) > 0, 255, 0).astype(np.uint8)
        self.map_rgba = np.dstack([m, a]).astype(float)
        self.map = ImageMobject(self.map_rgba.astype(np.uint8))
        self.map.set(height=PANEL_SIZE).move_to([0, PANEL_CY, 0])
        self.root.add(self.map)

    def frame(self, t):
        at = self.at
        A, B = at.geom(self.U1), at.geom(self.LOT)
        if t < 7.2:
            p = seg(t, 2.2, 3.9)
            st = lerp_state(A, B, morph_weights(at, self.U1, self.LOT, p, (30, 32), lag=0.5, reverse=True))
        else:
            p = seg(t, 7.2, 8.4)
            st = lerp_state(B, A, morph_weights(at, self.LOT, self.U1, p, (30, 32), lag=0.4))
        self.field.draw(st, gap_cells=0.2, level_ref=1.0)
        o = smooth(seg(t, 1.0, 1.6)) * (1 - smooth(seg(t, 4.1, 4.7))) * self.MAP_ALPHA
        px = self.map_rgba.copy()
        px[:, :, 3] *= o
        self.map.pixel_array = px.astype(np.uint8)
        self.show_count(count_tokens(st), 4096, COUNT_Y, COUNT_SIZE)
