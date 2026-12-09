"""NB3 optics X-thread clips, v8 (2026-12-09).

v8 changes from v7: D_Geometry tags at 24 pt (v7's 28 pt tags were 5.2 and 4.0 units wide, so neither fit when the
divider was mid-panel).
\n(v7 notes follow.)\nNB3 optics X-thread clips, v7 (2026-12-09).

v7 changes from v6: D_Geometry's tags ride the divider (left tag ends just left of it, right tag starts just right
of it, both at the top) and hide only near the frame edge (v6 hid both when the divider was mid-frame).
\n(v6 notes follow.)\nNB3 optics X-thread clips, v6 (2026-12-09).

v6 changes from v5: D_Geometry's tags hide while the divider covers their corner (v5's top-left tag sat over the
predicted map whenever the divider moved left of it).
\n(v5 notes follow.)\nNB3 optics X-thread clips, v5 (2026-12-09).

v5 changes from v4: D_Geometry's "predicted normal map" tag sits at the bottom right (v4: both tags at the top overlapped).
\n(v4 notes follow.)\nNB3 optics X-thread clips, v4 (2026-12-09).

v4 changes from v3: D_Geometry labels are tags on the image corners ("normals from depth gradient" top left,
"predicted normal map" top right, dark rounded boxes); in v3 the two labels above the panel ran into each other.
\n(v3 notes follow.)\nNB3 optics X-thread clips, v3 (2026-12-09).

v3 changes from v2 (Claude's review of the v2 480p sheets):
- T_Teaser: full frame 4:3 (1440x1080 at -qh, Brian: "full frame"); the photo fills the frame; labels sit on the image
  in dark rounded boxes (house rule for full-frame clips); a label shows only when its region fits it with margin.
- C_Focus: legend moved to the count row under the plot (it crossed the thin-lens curve at 1.5 m); plot shortened.
- E_Refocus: data fix in precompute.py (the 48-layer render had its sensor width and focus swapped).

(v2 notes follow.)
NB3 optics X-thread clips, v2 (2026-12-09). Ground truth: storyboard.md. Data: precompute.py (not in git).

v2 changes from v1 (Claude's review of the v1 480p sheets):
- Labels above and counts below panels align by their top edge (descenders made v1's labels sit at different heights).
- A_Lens: per lens the call with the most SIFT inliers (v1's 35 mm s0 had 8 inliers and a skewed frame); the drawn
  frame is an upright box (centre and zoom from the similarity fit), clipped to the photo.
- B_Aperture: text switches instantly; only the images crossfade (v1 ghosted two labels).
- C_Focus: axes drawn at the bottom and left edges (v1's x-axis sat at 1 px); legend inside the plot; ticks 24.
- E_Refocus: 4 larger layer cards on dark cards (v1: 6 small sparse ones), focus 3.2 m at f/2.8 on the two people,
  every card removed after the stack (v1 left the sharp cards behind).

Scenes (one per thread post): T_Teaser (post 1), A_Lens (2), B_Aperture (3), C_Focus (4), D_Geometry (5),
E_Refocus (6). Black 3b1b house style (house.py from the project-animations kit): CMU Serif, labels above panels,
amber = what the prompt asked or the thin-lens law, purple = what the model drew or what we measured. No captions, no
model names, no provenance text. Every number comes from precompute.py's meta.json files (the NB3 optics study).

    ./render_clips.sh l [Scene ...]     480p15 check
    ./render_clips.sh h [Scene ...]     1080p60 final, copied to clips/ with faststart
"""
import json
import os

import numpy as np

from house import *  # noqa: F401,F403

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "x_clips_v8"
config.disable_caching = True                                       # parallel renders on the network disk
config.text_dir = os.path.join(HERE, "media", "texts", str(os.getpid()))
for _q in ("480p15", "1080p60"):
    os.makedirs(os.path.join(HERE, "media", "videos", NAME, _q, "partial_movie_files"), exist_ok=True)
os.makedirs(os.path.join(HERE, "media", "images", NAME), exist_ok=True)

DATA = "/home/bchao/bulk/wd/nb3_optics/anim/data"
LABEL, COUNT = 30, 30
PW, PH, PX = 6.4, 4.8, 3.45            # two 4:3 panels, centres at x = ±3.45
BIGH = 6.5                             # single 4:3 panel height (8.67 wide)


def meta(c):
    return json.load(open(f"{DATA}/{c}/meta.json"))


def rgba(a):
    a = np.asarray(a)
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]) if a.shape[2] == 3 else a


def im(a, h=None, w=None):
    m = ImageMobject(rgba(a))
    if h is not None:
        m.set(height=h)
    if w is not None:
        m.set(width=w)
    return m


def num(x):
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


CAP_H = None


def _cap():
    global CAP_H
    if CAP_H is None:
        CAP_H = tx("Ag", LABEL).height             # one line with ascender and descender
    return CAP_H


def label_above(mob, s, size=LABEL):
    t = tx(s, size)
    t.move_to([mob.get_x(), 0, 0])
    t.shift(UP * ((mob.get_top()[1] + 0.2 + _cap()) - t.get_top()[1]))           # top edge on one line
    return t


def below(mob, s, size=COUNT):
    t = tx(s, size)
    t.move_to([mob.get_x(), 0, 0])
    t.shift(UP * ((mob.get_bottom()[1] - 0.22) - t.get_top()[1]))                # top edge on one line
    return t


# ================================================================== T: teaser (post 1)
class T_Teaser(Base):
    """One photo -> its normal map -> its depth map -> refocused with that depth, then a focus pull at f/1.7.
    Full frame 4:3: this scene sets a 4:3 camera (each scene renders in its own process, see render_clips.sh)."""

    def __init__(self, **kw):
        config.pixel_width = int(round(config.pixel_height * 4 / 3))
        config.frame_width = config.frame_height * 4 / 3
        super().__init__(**kw)

    def construct(self):
        b = np.load(f"{DATA}/T/base.npz")
        L = [b["img"], b["nrm"], b["dep"]]
        zfs = b["zfs"]
        stack = np.load(f"{DATA}/T/focus.npy", mmap_mode="r")
        H, W = L[0].shape[:2]
        T_END = 10.5

        def ease(u):
            u = np.clip(u, 0, 1)
            return u * u * (3 - 2 * u)

        def zf_at(t):
            l15, l40, l4 = np.log(1.5), np.log(40.0), np.log(4.0)
            if t < 7.9:
                return float(np.exp(l15 + (l40 - l15) * ease((t - 5.4) / 2.2)))
            return float(np.exp(l40 + (l4 - l40) * ease((t - 7.9) / 1.7)))

        def ref(t):
            return stack[int(np.argmin(np.abs(np.log(zfs) - np.log(zf_at(t)))))]

        def lerp(t, t0, t1, a, c):
            return a + (c - a) * ease((t - t0) / (t1 - t0))

        def divs(t):                                   # fractions of the width; right of divider k shows layer k+1
            return [lerp(t, 0.0, 2.2, 0.62, 0.0), lerp(t, 1.8, 3.6, 1.0, 0.0), lerp(t, 3.4, 5.0, 1.0, 0.0)]

        def frame(t):
            out = L[0].copy()
            layers = L[1:] + [ref(t)]
            for k, x in enumerate(divs(t)):
                xi = int(round(x * W))
                if xi < W:
                    out[:, xi:] = layers[k][:, xi:]
            return rgba(out)

        tt = ValueTracker(0.0)
        pic = ImageMobject(frame(0.0)).set(height=config.frame_height)
        x0, x1 = pic.get_left()[0], pic.get_right()[0]
        top, bot = pic.get_top()[1], pic.get_bottom()[1]
        pic.add_updater(lambda m, dt: setattr(m, "pixel_array", frame(tt.get_value())))
        lines = VGroup(*[Line([x0, bot, 0], [x0, top, 0], stroke_width=4, color=WHITE) for _ in range(3)])

        def upd_lines(g):
            for ln, x in zip(g, divs(tt.get_value())):
                X = x0 + x * (x1 - x0)
                ln.put_start_and_end_on([X, bot, 0], [X, top, 0])
                ln.set_opacity(1.0 if 0.002 < x < 0.998 else 0.0)
        lines.add_updater(upd_lines)

        def tag(s):                                    # text on the image in a dark rounded box
            t = tx(s, 34)
            box = RoundedRectangle(width=t.width + 0.36, height=t.height + 0.26, corner_radius=0.1,
                                   fill_color=BLACK, fill_opacity=0.68, stroke_width=0)
            return VGroup(box, t.move_to(box))

        def ref_tag(t):
            return tag(f"refocused · focus {col(num(zf_at(t)) + ' m', AMBER)} · f/1.7")
        tags = [tag("photo"), tag("normal map"), tag("depth map"), ref_tag(0.0)]
        state = {"s": num(zf_at(0.0))}
        y_tag = top - 0.22

        def upd_tags(_):
            t = tt.get_value()
            d = divs(t)
            s = num(zf_at(t))
            if s != state["s"]:
                state["s"] = s
                tags[3].become(ref_tag(t))
            for k, g in enumerate(tags):
                a = 0.0 if k == 0 else d[k - 1]
                c = min([1.0] + d[k:])
                wid = (c - a) * (x1 - x0)
                g.move_to([x0 + a * (x1 - x0) + 0.2 + g.width / 2, y_tag - g.height / 2, 0])
                g.set_opacity(1.0 if wid > g.width + 0.6 else 0.0)
                g[0].set_fill(opacity=0.68 if wid > g.width + 0.6 else 0.0)
        holder = VGroup(*tags)
        holder.add_updater(upd_tags)
        self.add(pic, lines, holder)
        upd_lines(lines); upd_tags(None)
        self.play(tt.animate.set_value(T_END), run_time=T_END, rate_func=linear)


# ================================================================== A: lens (post 2)
class A_Lens(Base):
    def construct(self):
        m = meta("A")
        A = np.load(f"{DATA}/A/imgs.npz")
        left = im(A["f23"], h=PH).move_to(LEFT * PX)
        lw, lh = left.width, left.height
        L0, T0 = left.get_left()[0], left.get_top()[1]

        def asked_rect(f):
            z = f / 23.0
            return Rectangle(width=lw / z, height=lh / z, stroke_color=AMBER, stroke_width=5).move_to(left)

        def drawn_rect(f):
            (u, v), z = m["center"][str(f)], m["zoom"][str(f)]
            cx, cy, w, h = L0 + u * lw, T0 - v * lh, lw / z, lh / z
            xa, xb = max(cx - w / 2, L0), min(cx + w / 2, L0 + lw)          # clipped to the photo
            ya, yb = max(cy - h / 2, T0 - lh), min(cy + h / 2, T0)
            return Rectangle(width=xb - xa - 0.05, height=yb - ya - 0.05, stroke_color=PURPLE,
                             stroke_width=5).move_to([(xa + xb) / 2, (ya + yb) / 2, 0])

        seq = [35, 55, 80, 150]
        f = seq[0]
        right = im(A[f"f{f}"], h=PH).move_to(RIGHT * PX)
        r_asked, r_drawn = asked_rect(f), drawn_rect(f)
        lab_l = label_above(left, "23 mm photo")

        def texts(f):
            z = m["zoom"][str(f)]
            return (label_above(right, f"drawn at {f} mm"),
                    below(left, f"asked: {f} mm = {col('%.1f× zoom' % (f / 23), AMBER)}"),
                    below(right, f"drawn: {col('%.2f× zoom' % z, PURPLE)}"))
        lab_r, cnt_l, cnt_r = texts(f)
        self.add(left, right, r_asked, r_drawn, lab_l, lab_r, cnt_l, cnt_r)
        self.wait(2.2)
        for f in seq[1:]:
            new_right = im(A[f"f{f}"], h=PH).move_to(RIGHT * PX)
            self.remove(lab_r, cnt_l, cnt_r)
            lab_r, cnt_l, cnt_r = texts(f)
            self.add(lab_r, cnt_l, cnt_r)
            self.play(Transform(r_asked, asked_rect(f)), Transform(r_drawn, drawn_rect(f)), FadeIn(new_right), run_time=1.0)
            self.remove(right); right = new_right
            self.wait(2.0 if f != 150 else 3.2)


# ================================================================== B: aperture (post 3)
class B_Aperture(Base):
    def construct(self):
        m = meta("B")
        B = np.load(f"{DATA}/B/imgs.npz")
        imgs, txt = None, None
        for i, s in enumerate(m["settings"]):
            N = s["N"]
            L = im(B[f"left_{N:g}"], h=PH).move_to(LEFT * PX)
            R = im(B[f"right_{N:g}"], h=PH).move_to(RIGHT * PX)
            t = VGroup(label_above(L, f"drawn at {col(f'f/{N:g}', AMBER)}, focus 4 m"),
                       label_above(R, f"thin lens at {col(f'f/{N:g}', AMBER)}, focus 4 m"),
                       below(L, f"blur {s['z_m']:.0f} m away: {col('%.1f px' % s['drawn_px'], PURPLE)}"),
                       below(R, f"blur {s['z_m']:.0f} m away: {col('%.1f px' % s['thin_lens_px'], AMBER)}"))
            g = Group(L, R)
            if imgs is None:
                self.add(g, t)
            else:
                self.remove(txt); self.add(t)                       # text switches instantly
                self.play(FadeIn(g), run_time=0.8)
                self.remove(imgs)
            imgs, txt = g, t
            self.wait(2.6 if i < 2 else 3.4)


# ================================================================== C: focus distance (post 4)
class C_Focus(Base):
    def construct(self):
        m = meta("C")
        C = np.load(f"{DATA}/C/imgs.npz")
        X0, X1, Y0, Y1 = 0.0, np.log10(32), np.log10(0.3), np.log10(60)
        ax = Axes(x_range=[X0, X1, 1], y_range=[Y0, Y1, 1], x_length=PW - 1.0, y_length=PH - 1.35, tips=False,
                  axis_config=dict(stroke_opacity=0, include_ticks=False))
        ax.move_to(RIGHT * (PX + 0.4) + UP * 0.55)
        P = lambda z, s: ax.c2p(np.log10(z), np.log10(np.clip(s, 0.3, 60)))
        frame = VGroup(Line(ax.c2p(X0, Y0), ax.c2p(X1, Y0)), Line(ax.c2p(X0, Y0), ax.c2p(X0, Y1))).set_stroke(DIM, 2)
        ticks = VGroup()
        for z in [1, 2, 4, 8, 16, 32]:
            ticks.add(tx(f"{z}", 24, DIM).next_to(ax.c2p(np.log10(z), Y0), DOWN, buff=0.12))
        for v in [0.5, 1, 5, 10, 50]:
            ticks.add(tx(f"{v:g}", 24, DIM).next_to(ax.c2p(X0, np.log10(v)), LEFT, buff=0.12))
        xl = tx("depth, from its own depth map (m)", 24, DIM).next_to(ticks[0], DOWN, buff=0.12).set_x(ax.get_x())
        yl = tx("edge blur (px)", 24, DIM).rotate(PI / 2).next_to(ticks[-1], LEFT, buff=0.15).set_y(ax.get_y())
        leg = VGroup(VGroup(DashedLine(ORIGIN, RIGHT * 0.45, color=AMBER, stroke_width=4), tx("thin lens", 24)).arrange(RIGHT, buff=0.12),
                     VGroup(Line(ORIGIN, RIGHT * 0.45, color=PURPLE, stroke_width=5), tx("drawn", 24)).arrange(RIGHT, buff=0.12)
                     ).arrange(RIGHT, buff=0.5)

        def curves(s):
            zs = np.geomspace(1.0, 32, 200)
            f, N, zf, sw, W = 80.0, 1.7, s["zf"], 43.8, 2336
            pred = (f / 1000) ** 2 / (N * (zf - f / 1000)) * np.abs(zs - zf) / zs * 1000 / sw * W / (2 * np.sqrt(2))
            lens = DashedVMobject(VMobject(stroke_color=AMBER, stroke_width=4).set_points_smoothly([P(z, p) for z, p in zip(zs, pred)]), num_dashes=60)
            drawn = VMobject(stroke_color=PURPLE, stroke_width=5).set_points_as_corners([P(z, d) for z, d in zip(s["z"], s["drawn"])])
            dots = VGroup(*[Dot(P(z, d), radius=0.05, color=PURPLE) for z, d in zip(s["z"], s["drawn"])])
            vline = DashedLine(ax.c2p(np.log10(zf), Y0), ax.c2p(np.log10(zf), Y1 - 0.35), color=AMBER, stroke_width=3)
            k = int(np.argmin(s["drawn"]))
            ring = Circle(radius=0.13, color=PURPLE, stroke_width=4).move_to(P(s["z"][k], s["drawn"][k]))
            return VGroup(lens, vline, drawn, dots, ring)

        L0 = im(C["z1.5"], h=PH).move_to(LEFT * PX)
        top_r = tx("blur vs depth", LABEL)
        top_r.shift([PX - top_r.get_x(), (L0.get_top()[1] + 0.2) - top_r.get_bottom()[1], 0])
        leg.shift([PX - leg.get_x(), (L0.get_bottom()[1] - 0.22) - leg.get_top()[1], 0])   # count row
        self.add(frame, ticks, xl, yl, leg, top_r)
        cur_img, cur_c, cur_t = None, None, None
        for i, s in enumerate(m["settings"]):
            L = im(C[f"z{s['zf']:g}"], h=PH).move_to(LEFT * PX)
            c = curves(s)
            t = VGroup(label_above(L, f"asked: focus at {col(num(s['zf']) + ' m', AMBER)}, f/1.7"),
                       below(L, f"sharpest drawn depth: {col(num(s['sharpest_z']) + ' m', PURPLE)}"))
            if cur_img is None:
                self.add(L, c, t)
            else:
                self.remove(cur_t); self.add(t)
                self.play(FadeIn(L), Transform(cur_c, c), run_time=1.0)
                self.remove(cur_img); c = cur_c
            cur_img, cur_c, cur_t = L, c, t
            self.wait(2.8 if i < 2 else 3.6)


# ================================================================== D: geometry (post 5)
class D_Geometry(Base):
    def construct(self):
        m = meta("D")
        G = np.load(f"{DATA}/D/imgs.npz")
        A, Bn = G["ndr"], G["nrm"]
        H, W = A.shape[:2]
        h = 6.1
        tt = ValueTracker(0.0)

        def dv(t):                                     # divider sweeps 0.85 -> 0.15 -> 0.55
            return 0.5 + 0.35 * np.cos(np.pi * t / 3.2)

        def frame(t):
            out = Bn.copy(); xi = int(round(dv(t) * W)); out[:, :xi] = A[:, :xi]
            return rgba(out)
        pic = ImageMobject(frame(0)).set(height=h).move_to(DOWN * 0.1)
        x0, x1, top, bot = pic.get_left()[0], pic.get_right()[0], pic.get_top()[1], pic.get_bottom()[1]
        pic.add_updater(lambda mob, dt: setattr(mob, "pixel_array", frame(tt.get_value())))
        ln = Line([x0, bot, 0], [x0, top, 0], stroke_width=3, color=WHITE)
        ln.add_updater(lambda l: l.put_start_and_end_on([x0 + dv(tt.get_value()) * (x1 - x0), bot, 0],
                                                        [x0 + dv(tt.get_value()) * (x1 - x0), top, 0]))
        def tag(s):
            t = tx(s, 24)
            box = RoundedRectangle(width=t.width + 0.3, height=t.height + 0.22, corner_radius=0.08,
                                   fill_color=BLACK, fill_opacity=0.7, stroke_width=0)
            return VGroup(box, t.move_to(box))
        la, lb = tag("normals from depth gradient"), tag("predicted normal map")
        def vis(tg, ok):
            tg[1].set_opacity(1.0 if ok else 0.0); tg[0].set_fill(opacity=0.7 if ok else 0.0)
        yt = top - la.height / 2 - 0.15

        def ride(g, side):
            X = x0 + dv(tt.get_value()) * (x1 - x0)
            if side < 0:
                g.move_to([X - 0.15 - g.width / 2, yt, 0]); vis(g, g.get_left()[0] > x0 + 0.1)
            else:
                g.move_to([X + 0.15 + g.width / 2, yt, 0]); vis(g, g.get_right()[0] < x1 - 0.1)
        la.add_updater(lambda g: ride(g, -1)); lb.add_updater(lambda g: ride(g, +1))
        ride(la, -1); ride(lb, +1)
        cnt = tx(f"median angle between them: {col('%.0f°' % m['angle_median'], PURPLE)}", COUNT).next_to(pic, DOWN, buff=0.22)
        self.add(pic, ln, la, lb, cnt)
        self.play(tt.animate.set_value(7.2), run_time=7.2, rate_func=linear)
        # phase 2: the depth map as a point cloud, orbiting
        orbit = np.load(f"{DATA}/D/orbit.npy", mmap_mode="r")
        n, fps = m["orbit_n"], m["orbit_fps"]
        ot = ValueTracker(0.0)
        pc = ImageMobject(rgba(orbit[0])).set(height=h).move_to(pic)
        pc.add_updater(lambda mob, dt: setattr(mob, "pixel_array", rgba(orbit[int(ot.get_value() * fps) % n])))
        lab2 = tx("its depth map as a point cloud", LABEL).next_to(pc, UP, buff=0.22)
        cnt2 = tx(f"best-fitting lens: {col('%.1f mm' % m['f_mm_implied'], PURPLE)}   (asked {col('%.0f mm' % m['f_mm_prompt'], AMBER)})",
                  COUNT).next_to(pc, DOWN, buff=0.22)
        pic.clear_updaters(); ln.clear_updaters(); la.clear_updaters(); lb.clear_updaters()
        self.play(FadeOut(pic), FadeOut(ln), FadeOut(la), FadeOut(lb), FadeOut(cnt), run_time=0.5)
        self.add(pc, lab2, cnt2)
        self.play(ot.animate.set_value(n / fps), run_time=n / fps, rate_func=linear)


# ================================================================== E: how the refocus works (post 6)
class E_Refocus(Base):
    def construct(self):
        m = meta("E")
        E = np.load(f"{DATA}/E/imgs.npz")
        zf, N = m["zf"], m["N"]
        L = im(E["img"], h=PH).move_to(LEFT * PX)
        R = im(E["dep"], h=PH).move_to(RIGHT * PX)
        t1 = VGroup(label_above(L, "photo"), label_above(R, "its depth map"))
        self.add(L, R, t1)
        self.wait(2.2)
        layers = m["layers"]
        n = len(layers)
        cw, gap = 3.2, 0.3
        xs = [(-(n - 1) / 2 + k) * (cw + gap) for k in range(n)]
        Y = 0.45
        bgs = VGroup(*[RoundedRectangle(width=cw, height=cw * 0.75, corner_radius=0.06, fill_color=BOX, fill_opacity=1,
                                        stroke_width=0).move_to([xs[k], Y, 0]) for k in range(n)])
        cards = [im(E[f"sharp{k}"], w=cw).move_to([xs[k], Y, 0]) for k in range(n)]
        blurs = [im(E[f"blur{k}"], w=cw).move_to([xs[k], Y, 0]) for k in range(n)]

        def zr(l):
            lo, hi = l["z_lo"], l["z_hi"]
            return f"nearer than {hi:g} m" if lo < 1 else (f"beyond {lo:g} m" if hi > 100 else f"{lo:g} to {hi:g} m")
        tops = VGroup(*[tx(zr(l), 26).next_to(bgs[k], UP, buff=0.2) for k, l in enumerate(layers)])
        cmax = max(l["coc_px"] for l in layers)
        disks = VGroup(*[Circle(radius=max(0.04, 0.5 * l["coc_px"] / cmax), color=AMBER, stroke_width=0,
                                fill_opacity=0.95).move_to([xs[k], -2.0, 0]) for k, l in enumerate(layers)])
        dl = VGroup(*[tx(("sharp" if l["coc_px"] < 3 else "blur disk") + f" {l['coc_px']:.0f} px", 26, AMBER)
                      .move_to([xs[k], -2.85, 0]) for k, l in enumerate(layers)])
        head = tx(f"cut into layers by distance · focus {col(num(zf) + ' m', AMBER)}, {col(f'f/{N:g}', AMBER)}", LABEL).move_to(UP * 3.35)
        self.play(FadeOut(L), FadeOut(R), FadeOut(t1), run_time=0.5)
        self.add(head)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(bgs[k]), FadeIn(cards[k])) for k in range(n)], lag_ratio=0.15), run_time=1.2)
        self.add(tops)
        self.wait(1.4)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in disks], lag_ratio=0.12), run_time=1.0)
        self.add(dl)
        self.wait(1.0)
        self.play(*[FadeIn(b) for b in blurs], run_time=1.2)
        self.remove(*cards)
        self.wait(1.8)
        big = im(E["ref"], h=BIGH - 0.5).move_to(DOWN * 0.2)
        self.play(FadeOut(tops), FadeOut(disks), FadeOut(dl), FadeOut(head), FadeOut(bgs), run_time=0.4)
        order = sorted(range(n), key=lambda k: -layers[k]["z_med"])    # far first
        for k in order:
            self.bring_to_front(blurs[k])
        self.play(LaggedStart(*[blurs[k].animate.move_to(big).set(width=big.width) for k in order], lag_ratio=0.2), run_time=2.0)
        lab = label_above(big, f"stacked back to front: focus {col(num(zf) + ' m', AMBER)}, {col(f'f/{N:g}', AMBER)}")
        self.add(lab)
        self.play(FadeIn(big), run_time=0.6)
        self.remove(*blurs)
        self.wait(3.0)
