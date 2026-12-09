p = "x_clips_v3.py"; s = open(p).read()
s = s.replace('"""NB3 optics X-thread clips, v2 (2026-12-09).', '''"""NB3 optics X-thread clips, v3 (2026-12-09).

v3 changes from v2 (Claude's review of the v2 480p sheets):
- T_Teaser: full frame 4:3 (1440x1080 at -qh, Brian: "full frame"); the photo fills the frame; labels sit on the image
  in dark rounded boxes (house rule for full-frame clips); a label shows only when its region fits it with margin.
- C_Focus: legend moved to the count row under the plot (it crossed the thin-lens curve at 1.5 m); plot shortened.
- E_Refocus: data fix in precompute.py (the 48-layer render had its sensor width and focus swapped).
''' + '\n(v2 notes follow.)\nNB3 optics X-thread clips, v2 (2026-12-09).', 1)
s = s.replace('NAME = "x_clips_v2"', 'NAME = "x_clips_v3"')
t0 = s.index("# ================================================================== T: teaser (post 1)")
a0 = s.index("# ================================================================== A: lens (post 2)")
T = r'''# ================================================================== T: teaser (post 1)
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


'''
s = s[:t0] + T + s[a0:]
# C: shorter plot, legend in the count row
s = s.replace("ax = Axes(x_range=[X0, X1, 1], y_range=[Y0, Y1, 1], x_length=PW - 1.0, y_length=PH - 0.9, tips=False,",
              "ax = Axes(x_range=[X0, X1, 1], y_range=[Y0, Y1, 1], x_length=PW - 1.0, y_length=PH - 1.35, tips=False,")
s = s.replace("ax.move_to(RIGHT * (PX + 0.4) + UP * 0.25)", "ax.move_to(RIGHT * (PX + 0.4) + UP * 0.55)")
s = s.replace('''                     ).arrange(RIGHT, buff=0.4).move_to(ax.c2p((X0 + X1) / 2, Y1)).shift(DOWN * 0.1)''',
              '''                     ).arrange(RIGHT, buff=0.5)''')
s = s.replace('''        self.add(frame, ticks, xl, yl, leg, top_r)''', '''        leg.shift([PX - leg.get_x(), (L0.get_bottom()[1] - 0.22) - leg.get_top()[1], 0])   # count row
        self.add(frame, ticks, xl, yl, leg, top_r)''')
open(p, "w").write(s)
