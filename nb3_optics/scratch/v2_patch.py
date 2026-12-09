p = "x_clips_v2.py"; s = open(p).read()
s = s.replace('''"""NB3 optics X-thread clips, v1 (2026-12-09). Ground truth: storyboard.md. Data: precompute.py (not in git).
''', '''"""NB3 optics X-thread clips, v2 (2026-12-09). Ground truth: storyboard.md. Data: precompute.py (not in git).

v2 changes from v1 (Claude's review of the v1 480p sheets):
- Labels above and counts below panels align by their top edge (descenders made v1's labels sit at different heights).
- A_Lens: per lens the call with the most SIFT inliers (v1's 35 mm s0 had 8 inliers and a skewed frame); the drawn
  frame is an upright box (centre and zoom from the similarity fit), clipped to the photo.
- B_Aperture: text switches instantly; only the images crossfade (v1 ghosted two labels).
- C_Focus: axes drawn at the bottom and left edges (v1's x-axis sat at 1 px); legend inside the plot; ticks 24.
- E_Refocus: 4 larger layer cards on dark cards (v1: 6 small sparse ones), focus 3.2 m at f/2.8 on the two people,
  every card removed after the stack (v1 left the sharp cards behind).
''')
s = s.replace('NAME = "x_clips_v1"', 'NAME = "x_clips_v2"')
s = s.replace('''def label_above(mob, s, size=LABEL):
    return tx(s, size).next_to(mob, UP, buff=0.22)


def below(mob, s, size=COUNT):
    return tx(s, size).next_to(mob, DOWN, buff=0.24)''', '''CAP_H = None


def _cap():
    global CAP_H
    if CAP_H is None:
        CAP_H = tx("Ag", LABEL).height             # one line with ascender and descender
    return CAP_H


def label_above(mob, s, size=LABEL):
    t = tx(s, size)
    t.align_to(mob, LEFT).set_x(mob.get_x())
    t.move_to([mob.get_x(), mob.get_top()[1] + 0.2 + _cap() / 2, 0])
    t.shift(UP * (t.get_top()[1] - (mob.get_top()[1] + 0.2 + _cap())) * -1)   # top edge on one line
    return t


def below(mob, s, size=COUNT):
    t = tx(s, size)
    t.move_to([mob.get_x(), 0, 0])
    t.shift(UP * ((mob.get_bottom()[1] - 0.22) - t.get_top()[1]))                # top edge on one line
    return t''')
a = s.index("# ================================================================== A: lens (post 2)")
d = s.index("# ================================================================== D: geometry (post 5)")
e = s.index("# ================================================================== E: how the refocus works (post 6)")
ABC = r'''# ================================================================== A: lens (post 2)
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
        ax = Axes(x_range=[X0, X1, 1], y_range=[Y0, Y1, 1], x_length=PW - 1.0, y_length=PH - 0.9, tips=False,
                  axis_config=dict(stroke_opacity=0, include_ticks=False))
        ax.move_to(RIGHT * (PX + 0.4) + UP * 0.25)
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
                     ).arrange(RIGHT, buff=0.4).move_to(ax.c2p((X0 + X1) / 2, Y1)).shift(DOWN * 0.1)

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


'''
E_ = r'''# ================================================================== E: how the refocus works (post 6)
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
'''
s = s[:a] + ABC + s[d:e] + E_
open(p, "w").write(s)
