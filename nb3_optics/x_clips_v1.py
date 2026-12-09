"""NB3 optics X-thread clips, v1 (2026-12-09). Ground truth: storyboard.md. Data: precompute.py (not in git).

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
NAME = "x_clips_v1"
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


def label_above(mob, s, size=LABEL):
    return tx(s, size).next_to(mob, UP, buff=0.22)


def below(mob, s, size=COUNT):
    return tx(s, size).next_to(mob, DOWN, buff=0.24)


# ================================================================== T: teaser (post 1)
class T_Teaser(Base):
    """One photo -> its normal map -> its depth map -> refocused with that depth, then a focus pull at f/1.7."""

    def construct(self):
        b = np.load(f"{DATA}/T/base.npz")
        L = [b["img"], b["nrm"], b["dep"]]
        zfs = b["zfs"]
        stack = np.load(f"{DATA}/T/focus.npy", mmap_mode="r")
        H, W = L[0].shape[:2]
        T_END = 10.5

        def zf_at(t):
            l15, l40, l4 = np.log(1.5), np.log(40.0), np.log(4.0)
            e = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
            if t < 7.9:
                return float(np.exp(l15 + (l40 - l15) * e((t - 5.4) / 2.2)))
            return float(np.exp(l40 + (l4 - l40) * e((t - 7.9) / 1.7)))

        def ref(t):
            return stack[int(np.argmin(np.abs(np.log(zfs) - np.log(zf_at(t)))))]

        def lerp(t, t0, t1, a, c):
            u = np.clip((t - t0) / (t1 - t0), 0, 1)
            return a + (c - a) * u * u * (3 - 2 * u)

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
        pic = ImageMobject(frame(0.0)).set(height=BIGH).move_to(DOWN * 0.18)
        x0, x1 = pic.get_left()[0], pic.get_right()[0]
        top, bot = pic.get_top()[1], pic.get_bottom()[1]
        pic.add_updater(lambda m, dt: setattr(m, "pixel_array", frame(tt.get_value())))
        lines = VGroup(*[Line([x0, bot, 0], [x0, top, 0], stroke_width=3, color=WHITE) for _ in range(3)])

        def upd_lines(g):
            for ln, x in zip(g, divs(tt.get_value())):
                X = x0 + x * (x1 - x0)
                ln.put_start_and_end_on([X, bot, 0], [X, top, 0])
                ln.set_opacity(1.0 if 0.002 < x < 0.998 else 0.0)
        lines.add_updater(upd_lines)

        names = ["photo", "normal map", "depth map"]
        labs = [tx(n, LABEL) for n in names]

        def ref_label(t):
            return tx(f"refocused · focus {col(num(zf_at(t)) + ' m', AMBER)} · f/1.7", LABEL)
        state = {"s": None}
        labs.append(ref_label(0.0))
        y_lab = top + 0.36

        def upd_labels(_):
            t = tt.get_value()
            d = divs(t)
            s = num(zf_at(t))
            if s != state["s"]:
                state["s"] = s
                new = ref_label(t)
                labs[3].become(new)
            for k, lab in enumerate(labs):
                a = 0.0 if k == 0 else d[k - 1]
                c = min([1.0] + d[k:])
                wid = (c - a) * (x1 - x0)
                lab.move_to([x0 + a * (x1 - x0) + 0.12 + lab.width / 2, y_lab, 0])
                lab.set_opacity(1.0 if wid > lab.width + 0.3 else 0.0)
        holder = VGroup(*labs)
        holder.add_updater(upd_labels)
        self.add(pic, lines, holder)
        upd_lines(lines); upd_labels(None)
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

        def drawn_poly(f):
            c = m["frames"][str(f)]
            pts = [[L0 + u * lw, T0 - v * lh, 0] for u, v in c]
            return Polygon(*pts, stroke_color=PURPLE, stroke_width=5)

        seq = [35, 55, 80, 150]
        f = seq[0]
        right = im(A[f"f{f}"], h=PH).move_to(RIGHT * PX)
        r_asked, r_drawn = asked_rect(f), drawn_poly(f)
        lab_l = label_above(left, "23 mm photo")

        def texts(f):
            return (label_above(right, f"drawn at {f} mm"),
                    tx(f"asked: {f} mm = {col(f'{f / 23:.1f}× zoom', AMBER)}", COUNT).next_to(left, DOWN, buff=0.24),
                    tx(f"drawn: {col('%.2f× zoom' % m['zoom'][str(f)], PURPLE)}", COUNT).next_to(right, DOWN, buff=0.24))
        lab_r, cnt_l, cnt_r = texts(f)
        self.add(left, right, r_asked, r_drawn, lab_l, lab_r, cnt_l, cnt_r)
        self.wait(2.2)
        for f in seq[1:]:
            new_right = im(A[f"f{f}"], h=PH).move_to(RIGHT * PX)
            nl, nc_l, nc_r = texts(f)
            self.remove(lab_r, cnt_l, cnt_r)
            lab_r, cnt_l, cnt_r = nl, nc_l, nc_r
            self.add(lab_r, cnt_l, cnt_r)
            self.play(Transform(r_asked, asked_rect(f)), Transform(r_drawn, drawn_poly(f)),
                      FadeIn(new_right), run_time=1.0)
            self.remove(right); right = new_right
            self.wait(2.0 if f != 150 else 3.2)


# ================================================================== B: aperture (post 3)
class B_Aperture(Base):
    def construct(self):
        m = meta("B")
        B = np.load(f"{DATA}/B/imgs.npz")
        cur = None
        for i, s in enumerate(m["settings"]):
            N = s["N"]
            L = im(B[f"left_{N:g}"], h=PH).move_to(LEFT * PX)
            R = im(B[f"right_{N:g}"], h=PH).move_to(RIGHT * PX)
            g = Group(L, R,
                      label_above(L, f"drawn at {col(f'f/{N:g}', AMBER)}, focus 4 m"),
                      label_above(R, f"thin lens at {col(f'f/{N:g}', AMBER)}, focus 4 m"),
                      tx(f"blur {s['z_m']:.0f} m away: {col('%.1f px' % s['drawn_px'], PURPLE)}", COUNT).next_to(L, DOWN, buff=0.24),
                      tx(f"blur {s['z_m']:.0f} m away: {col('%.1f px' % s['thin_lens_px'], AMBER)}", COUNT).next_to(R, DOWN, buff=0.24))
            if cur is None:
                self.add(g)
            else:
                self.play(FadeIn(g), run_time=0.8)
                self.remove(cur)
            cur = g
            self.wait(2.6 if i < 2 else 3.4)


# ================================================================== C: focus distance (post 4)
class C_Focus(Base):
    def construct(self):
        m = meta("C")
        C = np.load(f"{DATA}/C/imgs.npz")
        # right panel: edge blur (px) vs depth (m), log-log
        ax = Axes(x_range=[0, np.log10(32), 1], y_range=[np.log10(0.3), np.log10(60), 1], x_length=PW - 0.9,
                  y_length=PH - 0.7, tips=False, axis_config=dict(color=DIM, stroke_width=2, include_ticks=False))
        ax.move_to(RIGHT * (PX + 0.35) + UP * 0.2)
        P = lambda z, s: ax.c2p(np.log10(z), np.log10(np.clip(s, 0.3, 60)))
        ticks = VGroup()
        for z in [1, 2, 4, 8, 16, 32]:
            ticks.add(tx(f"{z}", 22, DIM).next_to(ax.c2p(np.log10(z), np.log10(0.3)), DOWN, buff=0.12))
        for s in [0.5, 1, 5, 10, 50]:
            ticks.add(tx(f"{s:g}", 22, DIM).next_to(ax.c2p(0, np.log10(s)), LEFT, buff=0.12))
        xl = tx("depth from its own depth map (m)", 22, DIM).next_to(ax, DOWN, buff=0.5)
        yl = tx("edge blur (px)", 22, DIM).rotate(PI / 2).next_to(ax, LEFT, buff=0.55)

        def curves(s):
            zs = np.geomspace(1.0, 32, 200)
            f, N, zf, sw, W = 80.0, 1.7, s["zf"], 43.8, 2336
            pred = (f / 1000) ** 2 / (N * (zf - f / 1000)) * np.abs(zs - zf) / zs * 1000 / sw * W / (2 * np.sqrt(2))
            lens = VMobject(stroke_color=AMBER, stroke_width=4).set_points_smoothly([P(z, p) for z, p in zip(zs, pred)])
            lens = DashedVMobject(lens, num_dashes=60)
            drawn = VMobject(stroke_color=PURPLE, stroke_width=5).set_points_as_corners([P(z, d) for z, d in zip(s["z"], s["drawn"])])
            dots = VGroup(*[Dot(P(z, d), radius=0.05, color=PURPLE) for z, d in zip(s["z"], s["drawn"])])
            vline = DashedLine(ax.c2p(np.log10(zf), np.log10(0.3)), ax.c2p(np.log10(zf), np.log10(60)), color=AMBER, stroke_width=3)
            k = int(np.argmin(s["drawn"]))
            ring = Circle(radius=0.13, color=PURPLE, stroke_width=4).move_to(P(s["z"][k], s["drawn"][k]))
            return VGroup(lens, vline, drawn, dots, ring)

        def texts(s, L):
            return Group(label_above(L, f"asked: focus at {col(num(s['zf']) + ' m', AMBER)}, f/1.7"),
                         tx(f"thin lens {col('- -', AMBER)}   drawn {col('—', PURPLE)}", COUNT).next_to(L, DOWN, buff=0.24).set_x(PX),
                         tx(f"sharpest drawn depth: {col(num(s['sharpest_z']) + ' m', PURPLE)}", COUNT).next_to(L, DOWN, buff=0.24))
        top_r = tx("blur vs depth", LABEL).move_to([PX, 0, 0]).set_y(PH / 2 + 0.22 + 0.2)
        self.add(ax, ticks, xl, yl, top_r)
        cur_img, cur_c, cur_t = None, None, None
        for i, s in enumerate(m["settings"]):
            L = im(C[f"z{s['zf']:g}"], h=PH).move_to(LEFT * PX)
            c, t = curves(s), texts(s, L)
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
        la = tx("normals from its depth map", LABEL); lb = tx("its normal map", LABEL)
        la.move_to([x0 + la.width / 2 + 0.1, top + 0.36, 0]); lb.move_to([x1 - lb.width / 2 - 0.1, top + 0.36, 0])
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
        pic.clear_updaters(); ln.clear_updaters()
        self.play(FadeOut(pic), FadeOut(ln), FadeOut(la), FadeOut(lb), FadeOut(cnt), run_time=0.5)
        self.add(pc, lab2, cnt2)
        self.play(ot.animate.set_value(n / fps), run_time=n / fps, rate_func=linear)


# ================================================================== E: how the refocus works (post 6)
class E_Refocus(Base):
    def construct(self):
        m = meta("E")
        E = np.load(f"{DATA}/E/imgs.npz")
        L = im(E["img"], h=PH).move_to(LEFT * PX)
        R = im(E["dep"], h=PH).move_to(RIGHT * PX)
        g1 = Group(L, R, label_above(L, "photo"), label_above(R, "its depth map"))
        self.add(g1)
        self.wait(2.2)
        # the depth map cut into layers, each a card of the photo's pixels at that distance
        layers = m["layers"]
        n = len(layers)
        cw, gap = 2.12, 0.2
        xs = [(-(n - 1) / 2 + k) * (cw + gap) for k in range(n)]
        cards = Group(*[im(E[f"sharp{k}"], w=cw).move_to([xs[k], 0.55, 0]) for k in range(n)])
        blurs = Group(*[im(E[f"blur{k}"], w=cw).move_to([xs[k], 0.55, 0]) for k in range(n)])

        def zr(l):
            lo, hi = l["z_lo"], l["z_hi"]
            return f"under {hi:g} m" if lo < 1 else (f"over {lo:g} m" if hi > 100 else f"{lo:g} to {hi:g} m")
        tops = VGroup(*[tx(zr(l), 24).next_to(cards[k], UP, buff=0.18) for k, l in enumerate(layers)])
        rmax = 0.55
        cmax = max(l["coc_px"] for l in layers)
        disks = VGroup(*[Circle(radius=max(0.035, rmax * l["coc_px"] / cmax), color=AMBER, stroke_width=0,
                                fill_opacity=0.9).move_to([xs[k], -1.55, 0]) for k, l in enumerate(layers)])
        dl = VGroup(*[tx(f"blur disk {l['coc_px']:.0f} px", 24, AMBER).move_to([xs[k], -2.45, 0]) for k, l in enumerate(layers)])
        head = tx(f"cut into layers by distance · focus at {col('4 m', AMBER)}, f/1.7", LABEL).to_edge(UP, buff=0.45)
        self.play(FadeOut(g1), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.12), run_time=1.4)
        self.add(tops, head)
        self.wait(1.2)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in disks], lag_ratio=0.1), run_time=1.0)
        self.add(dl)
        self.wait(0.8)
        self.play(*[FadeIn(b) for b in blurs], run_time=1.2)
        self.remove(cards)
        self.wait(1.4)
        # stack back to front into one photo
        big = im(E["ref"], h=BIGH - 0.4).move_to(DOWN * 0.15)
        self.play(FadeOut(tops), FadeOut(disks), FadeOut(dl), FadeOut(head), run_time=0.4)
        order = sorted(range(n), key=lambda k: -layers[k]["z_med"])   # far first
        for b in blurs:
            b.generate_target()
        self.play(LaggedStart(*[b.animate.move_to(big).set(width=big.width) for b in [blurs[k] for k in order]],
                              lag_ratio=0.15), run_time=2.0)
        lab = tx(f"stacked back to front: focus {col('4 m', AMBER)}, f/1.7", LABEL).next_to(big, UP, buff=0.22)
        self.play(FadeIn(big), run_time=0.6)
        self.remove(blurs)
        self.add(lab)
        self.wait(3.0)
