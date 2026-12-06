"""Spectral Tracing concept clips C1 and C7 (storyboard: social/concepts_storyboard.md), v1 (2026-12-06).

Both clips draw an image's radial power spectrum as a mountain range: frequency ring w = 1..128 left to right (on a
square-root axis, so the slow low rings and the fast high rings both get room), ln P(w) up. Noise is a sea. Land is
where the power is above the sea level; the shoreline (amber) is the spectral frontier. Same colors, axes, water,
land and token grid in both clips, so they read as a pair.

C1_SeaLevel (14.6 s): two real images side by side, the mountain lake (prompt 50, smooth) and the Kyoto torii (prompt
12, detailed). Thumbnail (final image) and token grid on top, mountain below. The sea level falls with the real
noise schedule, land rises from the left, the amber shoreline moves right. The token grid (each token in the mean
color of its pixels in that step's clean estimate, drawn to scale in the dashed full-size frame) follows the real
per-prompt schedule, with "N of 16,384 tokens". It holds at step 40 (lake 112², torii 166²), runs to step 47, and
ends on each image's measured speedup over full resolution (purple).
  Data: data/sfs_v3.npz P_50 / P_12 (final latent ring power; ring 128 -> ring 127 as in the paper figures),
  ours_50 / ours_12 (grid side per step); data/sigmas_2k_shared.json (the paper's shared 2K schedule);
  sea level = ln(delta sigma_k^2 / (1 - sigma_k)^2), delta = 0.01 (sfs_v3.json), i.e. SNR = delta;
  frontier = last ring of the run of rings above the sea, counted up from ring 1;
  data/capture_v3/<idx>/x0_<k>_n<n>.png (clean estimates, token colors), final.png (thumbnails);
  data/sfs_v3.json prompts.<idx>.speedup (t_full / t_ours: lake 5.64, torii 3.80).

C7_Fog (14 s): the climber (prompt 14) at step 38 (0-based 37), where the rule grows the grid from 92 to 102. The
rings it can measure (white dots) stand clear on the left; the rest of the spectrum is under fog (it is not known
while sampling). An amber ruler (the rule's estimate) extends the visible slope into the fog. The sea falls to the
next step's level; where the ruler meets it, the new edge (ring 51) drops in and the grid grows to 102² (2,601 of
16,384 tokens). Layout: image and token grid in a column on the left (the same pieces as C1), one tall mountain
panel on the right (more room for the slope near the sea). Then the fog lifts: the final spectrum lies on the ruler (rms gap 0.09 in ln power over rings 17..61;
the final spectrum meets the next-step sea level at ring 52, the ruler at 51).
  Data: social/data/e12_rule.json step 37 (used, mapped = dots; tt, line = ruler; floor = next-step sea level;
  n / next = 92 / 102) and step 36's floor (this step's sea level, -0.65); data/sfs_v3.npz P_14 (final spectrum,
  revealed at the end); data/capture_v3/14/x0_37_n92.png, x0_38_n102.png, final.png.
  Note: the rule's floor (log_pstar) is not the same formula as C1's SNR = delta sea level; they agree to ~0.2 at
  these late steps. Each clip uses its own source as instructed.

    ./render_clips.sh l x_concepts_a_v1.py C1_SeaLevel C7_Fog     (480p15)
    ./render_clips.sh h x_concepts_a_v1.py C1_SeaLevel C7_Fog     (1080p60, copied to clips/ with faststart)
"""
import os
import sys

SOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC)
from x_clips_v6 import *            # noqa: E402,F401,F403  (helpers, data, colors)
from x_clips_v6 import SOC          # noqa: E402,F811

NAME = os.path.splitext(os.path.basename(__file__))[0]
os.makedirs(os.path.join(SOC, "media", "images", NAME), exist_ok=True)
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(SOC, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)

from PIL import Image                # noqa: E402

# ------------------------------------------------------------------ shared look
LAND_LO, LAND_HI = "#7A3B1C", "#EFAE6A"      # warm silhouette, dark foot to lit ridge
RIDGE_C = "#FFE3BF"
SEA_LO, SEA_HI = "#04203A", "#1F78B8"         # deep water to the lighter top
SEA_OP = 0.8
SURF_C = "#A6DCFF"                            # the brighter surface line
FOG_C = np.array([0.80, 0.82, 0.85])
DIMT = "#8A8A8A"
SQ128 = np.sqrt(NF // 2)
FULL_TOK = TOK(NF)                            # 16,384


def lnP_of(idx):
    """ln of the final latent ring power, rings 0..128 (ring 128 -> ring 127, as P_of)."""
    return np.log(P_of(idx))


SEA = np.full(N, np.inf)
with np.errstate(divide="ignore"):
    SEA[1:] = np.log(DELTA * SIGMA[1:] ** 2 / (1 - SIGMA[1:]) ** 2)      # SNR = delta, natural log


def sea_at(kv):
    """sea level at a fractional step (linear between steps, steps >= 1)."""
    kv = float(np.clip(kv, 1, N - 1))
    i = int(np.floor(kv))
    if i >= N - 1:
        return float(SEA[N - 1])
    return float(SEA[i] + (SEA[i + 1] - SEA[i]) * (kv - i))


def front_cross(lnP, s):
    """frontier for sea level s: f = last ring of the run above s counted from ring 1, and the fractional ring where the
    ridge meets the water between f and f + 1 (None if no land or all land)."""
    f = 0
    while f < NF // 2 and lnP[f + 1] >= s:
        f += 1
    if f == 0 or f >= NF // 2:
        return f, None
    t = (lnP[f] - s) / max(lnP[f] - lnP[f + 1], 1e-9)
    return f, f + t


class Range:
    """one mountain panel: bottom-left corner o, size W x H, ln-power range [yl, yh], square-root ring axis."""

    def __init__(self, o, W, H, yl, yh):
        self.o, self.W, self.H, self.yl, self.yh = np.array(o, float), W, H, yl, yh
        self.left, self.bottom = self.o[0], self.o[1]
        self.right, self.top = self.o[0] + W, self.o[1] + H

    def x(self, w):
        return self.left + self.W * (np.sqrt(max(w, 1.0)) - 1) / (SQ128 - 1)

    def y(self, v):
        return self.bottom + (np.clip(v, self.yl, self.yh) - self.yl) / (self.yh - self.yl) * self.H

    def axes(self, size=20):
        o, W, H = self.o, self.W, self.H
        g = VGroup(Line(o, o + RIGHT * W, stroke_width=2, color=GREY_B), Line(o, o + UP * H, stroke_width=2, color=GREY_B))
        g.add(tx("frequency →", size, GREY_B).next_to(o + RIGHT * W / 2, DOWN, buff=0.14))
        g.add(tx("coarse", size - 2, DIMT).next_to(o, DOWN, buff=0.14, aligned_edge=LEFT))
        g.add(tx("fine", size - 2, DIMT).next_to(o + RIGHT * W, DOWN, buff=0.14, aligned_edge=RIGHT))
        g.add(tx("power →", size, GREY_B).rotate(PI / 2).next_to(o + UP * H / 2, LEFT, buff=0.14))
        return g

    def land(self, ws, vs, opacity=1.0):
        """filled silhouette over rings ws with ln powers vs, down to the ground; plus its ridge line."""
        pts = [[self.x(w), self.y(v), 0] for w, v in zip(ws, vs)]
        poly = Polygon([pts[0][0], self.bottom, 0], *pts, [pts[-1][0], self.bottom, 0], stroke_width=0)
        poly.set_fill(color=[LAND_LO, LAND_HI], opacity=opacity)
        poly.set_sheen_direction(UP)
        ridge = VMobject(stroke_color=RIDGE_C, stroke_width=2, stroke_opacity=opacity).set_points_as_corners(pts)
        return VGroup(poly, ridge)

    def water(self, s, phase, amp=0.022, lam=0.9):
        """translucent sea from the ground to level s, with a gently moving surface; VGroup() when dry."""
        ys = self.y(s) if np.isfinite(s) else self.top
        if s <= self.yl + 1e-6:
            return VGroup()
        full = s >= self.yh
        xs = np.linspace(self.left, self.right, 90)
        if full:
            top = [[x, self.top, 0] for x in xs]
        else:
            a = amp * min(1.0, (ys - self.bottom) / 0.25)
            top = [[x, min(self.top, ys + a * np.sin(2 * PI * (x - self.left) / lam + phase)
                           + 0.5 * a * np.sin(2 * PI * (x - self.left) / (0.37 * lam) - 1.7 * phase)), 0] for x in xs]
        body = Polygon([self.left, self.bottom, 0], *top, [self.right, self.bottom, 0], stroke_width=0)
        body.set_fill(color=[SEA_LO, SEA_HI], opacity=SEA_OP)
        body.set_sheen_direction(UP)
        g = VGroup(body)
        if not full:
            g.add(VMobject(stroke_color=SURF_C, stroke_width=2.5).set_points_smoothly(top))
            # a few glints drifting along the surface
            for j in range(7):
                u = ((j * 0.137 + 0.03 * phase) % 1.0)
                xg = self.left + 0.06 * self.W + u * 0.88 * self.W
                yg = ys - 0.07 - 0.05 * ((j * 3) % 4)
                if yg < self.bottom + 0.05:
                    continue
                op = 0.35 + 0.3 * np.sin(phase * 1.3 + j * 1.9)
                g.add(Line([xg - 0.07, yg, 0], [xg + 0.07, yg, 0], stroke_color=SURF_C, stroke_width=1.6,
                           stroke_opacity=max(0.0, op)))
        return g


def mosaic(idx, i):
    """the step-i clean estimate as tokens: one pixel per token (n/2 per side), the mean color of its pixels."""
    p = xhat(idx, i)
    n = grid_of(idx, i)
    im = Image.open(p).convert("RGB").resize((n // 2, n // 2), Image.BOX)
    return to_rgba(np.asarray(im, np.uint8))


class TokenGrid:
    """the latent's tokens to scale inside a dashed full-size frame, with "N of 16,384 tokens" under it."""

    def __init__(self, center, G, idx, i, size=22):
        self.c, self.G, self.idx = np.array(center, float), G, idx
        self.frame = DashedVMobject(Square(G, stroke_color=GREY_B, stroke_width=1.5).move_to(self.c), num_dashes=56,
                                    dashed_ratio=0.5).set_stroke(opacity=0.6)
        self.cache = {}
        self.im = ImageMobject(self.px(i))
        self.im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.set(i, grid_of(idx, i))
        self.size = size
        self.n = grid_of(idx, i)

    def px(self, i):
        if i not in self.cache:
            self.cache[i] = mosaic(self.idx, i)
        return self.cache[i]

    def set(self, i, side_n):
        self.im.pixel_array = self.px(i)
        self.im.height = self.G * side_n / NF
        self.im.width = self.G * side_n / NF
        self.im.move_to(self.c)

    def count(self, n):
        return tx(f"{TOK(n):,} of {FULL_TOK:,} tokens", self.size, AMB).next_to(self.frame, DOWN, buff=0.16)


def thumb(path, side):
    m = ImageMobject(to_rgba(load_px(path, 720)))
    m.height = side
    return m


def shore_marker(rg, wc, s, label=True, size=20, lnP=None):
    x, y = rg.x(wc), rg.y(s)
    g = VGroup(DashedLine([x, rg.bottom, 0], [x, y, 0], color=AMB, stroke_width=3, dash_length=0.07),
               Dot([x, y, 0], radius=0.07, color=AMB).set_stroke(BLACK, 1.5, background=True))
    if label:
        lab = tx("frontier", size, AMB, bold=True).set_stroke(BLACK, 4, background=True)
        right = x + 0.12 + lab.width < rg.right - 0.05
        lab.next_to([x, y, 0], UR if right else UL, buff=0.1)
        if lnP is not None:            # keep the label clear of the ridge under it
            ws = np.arange(1, NF // 2 + 1)
            xr = np.array([rg.x(w) for w in ws])
            sel = (xr >= lab.get_left()[0] - 0.05) & (xr <= lab.get_right()[0] + 0.05)
            if sel.any():
                ridge = max(rg.y(v) for v in lnP[1:][sel])
                if lab.get_bottom()[1] < ridge + 0.08:
                    lab.shift(UP * (ridge + 0.08 - lab.get_bottom()[1]))
        if lab.get_top()[1] > rg.top - 0.02:
            lab.shift(DOWN * (lab.get_top()[1] - rg.top + 0.02))
        g.add(lab)
    return g


def noise_label(rg, s, size=20, left=False):
    if not np.isfinite(s):
        s = rg.yh
    ys = min(rg.y(s), rg.top)
    if ys - rg.bottom < 0.5:
        return VGroup()
    if left:
        return tx("noise", size, SURF_C).next_to([rg.left + 0.15, ys - 0.12, 0], DOWN + RIGHT, buff=0.0)
    return tx("noise", size, SURF_C).next_to([rg.right - 0.15, ys - 0.12, 0], DOWN + LEFT, buff=0.0)


# ================================================================== C1 sea level
C1_IDX = (50, 12)
C1_K0, C1_KMID, C1_KEND = 16, 39, 46          # 0-based steps (shown on no axis): start, hold, end


class C1_SeaLevel(Scene):
    """Two real images' spectra as mountain ranges under a falling sea of noise; shoreline = frontier; token grids grow
    with the real schedules; ends on each image's speedup."""

    def construct(self):
        CX = (-3.55, 3.55)
        TS = 2.2                                   # thumbnail and grid frame side
        TY = 2.33
        PW, PH, PB = 5.85, 3.3, -2.75             # panel width, height, bottom
        clock = {"t": 0.0}
        kv = ValueTracker(float(C1_K0))
        tick = Mobject()
        tick.add_updater(lambda m, dt: clock.__setitem__("t", clock["t"] + dt))
        self.add(tick)

        for cx, idx in zip(CX, C1_IDX):
            lnP = lnP_of(idx)
            sides = np.asarray(Z[f"ours_{idx}"], int)
            rg = Range([cx - 2.75, PB, 0], PW, PH, -3.0, 7.6)
            im = thumb(os.path.join(CAP, str(idx), "final.png"), TS).move_to([cx - TS / 2 - 0.16, TY, 0])
            tg = TokenGrid([cx + TS / 2 + 0.16, TY, 0], TS, idx, C1_K0)

            def drawn(kv_, sides=sides):
                i = int(np.clip(np.floor(kv_), 0, N - 1))
                if i == 0:
                    return i, float(sides[0])
                u = float(np.clip((kv_ - i) / 0.45, 0, 1))
                u = u * u * (3 - 2 * u)
                return i, sides[i - 1] + (sides[i] - sides[i - 1]) * u

            def ugrid(m, dt, tg=tg, drawn=drawn):
                i, sn = drawn(kv.get_value())
                tg.set(i, sn)
            tg.im.add_updater(ugrid)
            cnt = always_redraw(lambda tg=tg, sides=sides: tg.count(int(sides[int(np.clip(np.floor(kv.get_value()), 0, N - 1))])))

            ws = np.arange(1, NF // 2 + 1)
            land = rg.land(ws, lnP[1:])
            water = always_redraw(lambda rg=rg: rg.water(sea_at(kv.get_value()), 2.2 * clock["t"]))

            def mark(rg=rg, lnP=lnP):
                s = sea_at(kv.get_value())
                f, wc = front_cross(lnP, s)
                return shore_marker(rg, wc, s, lnP=lnP) if wc is not None else VGroup()
            mk = always_redraw(mark)
            nl = always_redraw(lambda rg=rg: noise_label(rg, sea_at(kv.get_value())))
            self.add(im, tg.frame, tg.im, cnt, land, water, rg.axes(), mk, nl)
            setattr(self, f"rg_{idx}", rg)

        self.wait(1.6)
        self.play(kv.animate.set_value(C1_KMID), run_time=5.2, rate_func=smooth)
        self.wait(1.8)
        self.play(kv.animate.set_value(C1_KEND), run_time=2.0, rate_func=smooth)
        self.wait(0.4)
        for idx in C1_IDX:
            rg = getattr(self, f"rg_{idx}")
            sp = PM[idx]["speedup"]
            g = VGroup(tx(f"{sp:.1f}× faster", 40, SPD_C, bold=True), tx("than full resolution", 20, DIMT)) \
                .arrange(DOWN, buff=0.1).move_to([rg.left + 0.66 * rg.W, rg.top - 0.62, 0])
            self.add(g)
        self.wait(3.6)


# ================================================================== C7 fog
C7_I = 37
E12 = {s["i"]: s for s in json.load(open(os.path.join(SOC, "data", "e12_rule.json")))["steps"]}


class C7_Fog(Scene):
    """The climber at one step: measured rings clear, the rest under fog; a ruler extends the slope into the fog; where
    it meets the next step's sea level the new edge drops in and the grid grows; the fog lifts on the final spectrum.
    Layout: image and tokens in a column on the left (same pieces as C1), one tall mountain panel on the right."""

    def construct(self):
        s = E12[C7_I]
        s0 = E12[C7_I - 1]["floor"]                   # this step's sea level (= step 36's next-step floor)
        s1 = s["floor"]                               # next step's sea level
        n0, n1 = s["n"], s["next"]
        wc0, wc1 = n0 / 2, n1 / 2
        used, mapped = np.array(s["used"]), np.array(s["mapped"])
        tt, line = np.array(s["tt"], float), np.array(s["line"])
        lnP = lnP_of(RUN)
        assert n0 == 92 and n1 == 102 and grid_of(RUN, C7_I) == n0 and grid_of(RUN, C7_I + 1) == n1
        assert int(round(wc1)) == int(tt[np.where((tt > wc0) & (line < s1))[0][0]])     # the rule's new Nyquist

        TS, LX = 2.1, -5.45
        rg = Range([-3.25, -2.7, 0], 9.95, 5.6, -2.3, 7.4)
        clock = {"t": 0.0}
        tick = Mobject()
        tick.add_updater(lambda m, dt: clock.__setitem__("t", clock["t"] + dt))
        self.add(tick)

        # ---- left column: the clean estimate at this step and its tokens
        im = thumb(xhat(RUN, C7_I), TS).move_to([LX, 1.5, 0])
        tg = TokenGrid([LX, -0.9, 0], TS, RUN, C7_I)
        gside = ValueTracker(float(n0))
        gstep = {"i": C7_I}
        tg.im.add_updater(lambda m, dt: tg.set(gstep["i"], gside.get_value()))
        cnt_n = {"n": n0}
        cnt = always_redraw(lambda: tg.count(cnt_n["n"]))

        # ---- the mountain: what the rule can see (dots, the land through them), the rest under fog
        fx0 = rg.x(used.max() + 0.6)
        keep = (tt > used.max()) & (np.array([rg.x(w) for w in tt]) <= fx0 + 0.4)   # ends under the opaque fog
        land = rg.land(np.concatenate([used, tt[keep]]), np.concatenate([mapped, line[keep]]))
        dots = VGroup(*[Dot([rg.x(w), rg.y(v), 0], radius=0.055, color=WHITE) for w, v in zip(used, mapped)])
        dots.set_stroke(BLACK, 1.5, background=True)
        sea = ValueTracker(s0)
        water = always_redraw(lambda: rg.water(sea.get_value(), 2.2 * clock["t"]))

        # fog: a soft drifting grey band from just past the measured rings to the right end, ground to top
        FW, FH = 640, 320
        fogw, fogh = rg.right - fx0 + 0.25, rg.H
        rng = np.random.default_rng(14)

        def field(h, w, scale):
            a = rng.standard_normal((h // scale + 3, w // scale + 3))
            a = ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)
            return np.asarray(Image.fromarray(a).resize((w + 6 * scale, h + 6 * scale), Image.BICUBIC), float)[:h, :w] / 255
        tex = 0.55 * field(FH, 2 * FW, 48) + 0.3 * field(FH, 2 * FW, 18) + 0.15 * field(FH, 2 * FW, 7)
        xs = np.linspace(-0.25, fogw - 0.25, FW)
        ramp = np.clip((xs + 0.25) / 0.5, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        fog_alpha = {"a": 1.0}

        def fog_px(t):
            off = int(t * 26) % FW
            t_ = np.roll(tex, -off, axis=1)[:, :FW]
            a = (0.93 + 0.07 * (t_ - 0.5)) * ramp[None, :] * fog_alpha["a"]
            rgb = FOG_C[None, None, :] * (0.72 + 0.34 * t_[..., None])
            out = np.empty((FH, FW, 4), np.uint8)
            out[..., :3] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            out[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
            return out
        fog = ImageMobject(fog_px(0))
        fog.stretch_to_fit_width(fogw)
        fog.stretch_to_fit_height(fogh)
        fog.move_to([fx0 - 0.25 + fogw / 2, rg.bottom + rg.H / 2, 0])
        fog.add_updater(lambda m, dt: setattr(m, "pixel_array", fog_px(clock["t"])))

        # the sea surface stays visible through the fog
        surf_fog = always_redraw(lambda: Line([fx0, rg.y(sea.get_value()), 0], [rg.right, rg.y(sea.get_value()), 0],
                                              stroke_color=SURF_C, stroke_width=2.5, stroke_opacity=0.9))

        # labels
        lab_meas = tx("measured", 22, WHITE).set_stroke(BLACK, 4, background=True)
        lab_meas.next_to(dots[len(dots) // 2], UR, buff=0.14)
        lab_unk = tx("unknown", 26, "#4A5058", bold=True).move_to([rg.x(96), rg.top - 0.55, 0])
        nl = always_redraw(lambda: noise_label(rg, sea.get_value(), 22, left=True))
        gx = ValueTracker(wc0)

        def gedge():
            x = rg.x(gx.get_value())
            return VGroup(DashedLine([x, rg.bottom, 0], [x, rg.top, 0], color=WHITE, stroke_width=2.5, dash_length=0.09),
                          tx("grid edge", 20, WHITE).next_to([x, rg.top, 0], UP + LEFT, buff=0.08))
        ge = always_redraw(gedge)

        axes = rg.axes()
        self.add(im, tg.frame, tg.im, cnt, land, water, axes, fog, surf_fog, lab_unk, ge, dots, lab_meas, nl)
        self.wait(1.8)

        # ---- the ruler: the estimate extends the visible slope into the fog
        rpts = [[rg.x(w), rg.y(v), 0] for w, v in zip(tt, line)]
        ruler = DashedVMobject(VMobject().set_points_as_corners(rpts).set_stroke(AMB, 4), num_dashes=40, dashed_ratio=0.62)
        self.play(Create(ruler), run_time=1.5, rate_func=smooth)
        self.wait(0.6)

        # ---- the ruler meets this step's sea at the grid edge; the sea falls one step and the meeting point slides out
        def meet():
            v = sea.get_value()
            j = np.where(line < v)[0][0]
            t = (line[j - 1] - v) / (line[j - 1] - line[j])
            w = tt[j - 1] + t * (tt[j] - tt[j - 1])
            return Dot([rg.x(w), rg.y(v), 0], radius=0.09, color=AMB).set_stroke(BLACK, 1.5, background=True)
        md = always_redraw(meet)
        self.add(md)
        self.wait(0.9)
        self.play(sea.animate.set_value(s1), run_time=1.2, rate_func=smooth)
        md.clear_updaters()
        xn = rg.x(wc1)
        new_edge = Line([xn, rg.top, 0], [xn, rg.bottom, 0], color=AMB, stroke_width=4)
        lab_new = tx("new edge", 20, AMB, bold=True).next_to([xn, rg.top, 0], UP + RIGHT, buff=0.08)
        self.play(Create(new_edge), run_time=0.5, rate_func=rush_into)
        self.add(lab_new)
        self.wait(0.9)

        # ---- the grid grows to the new edge
        cnt_n["n"] = n1
        gstep["i"] = C7_I + 1
        self.play(gside.animate.set_value(float(n1)), gx.animate.set_value(wc1), run_time=0.9, rate_func=smooth)
        self.remove(new_edge, lab_new)
        self.wait(1.2)

        # ---- the fog lifts: the final spectrum lies on the ruler
        ws = np.arange(1, NF // 2 + 1)
        true = rg.land(ws, lnP[1:], opacity=0.0)
        fin = thumb(os.path.join(CAP, str(RUN), "final.png"), TS).move_to(im)
        lab_fin = tx("final spectrum", 22, RIDGE_C).set_stroke(BLACK, 4, background=True)
        lab_fin.next_to([rg.x(36), rg.y(float(lnP[30:43].max())), 0], UP, buff=0.42)
        lab_fin.shift(LEFT * max(0.0, lab_fin.get_right()[0] - (rg.x(wc1) - 0.2)))     # clear of the grid edge
        fa = ValueTracker(1.0)
        fog.add_updater(lambda m, dt: fog_alpha.__setitem__("a", fa.get_value()))
        self.remove(lab_unk)
        # draw order: final land under this step's land, both under the water and the rest
        self.mobjects.insert(self.mobjects.index(land), true)
        self.play(fa.animate.set_value(0.0), true[0].animate.set_fill(opacity=1), true[1].animate.set_stroke(opacity=1),
                  land.animate.set_opacity(0), FadeIn(fin), run_time=1.6, rate_func=smooth)
        self.remove(fog, surf_fog, land)
        self.add(lab_fin)
        self.wait(2.6)
