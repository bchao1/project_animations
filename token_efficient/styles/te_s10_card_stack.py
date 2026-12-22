"""S10 card stack: each paper arrives as a slanted card sliding in from the right and covers most of the frame;
the earlier papers stay visible as thin slanted slivers on the left. At the end the stack fans out into four
equal columns with all labels."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

STARTS = [0.0, 1.8, 3.6, 5.4]
SLIDE, SLIVER, SLANT = 0.5, 92, 130
FAN = (7.15, 7.7)


class STYLE(Style):
    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        f = ramp(t, *FAN, ease_io)
        s = r.px(SLANT)
        g = r.px(DIVIDER_PX) / 2
        lefts = []
        for k in range(4):
            u = ramp(t, STARTS[k], STARTS[k] + SLIDE, ease_out)
            x_stack = k * r.px(SLIVER) if k else -s       # card 0 covers the full frame
            x = lerp(r.W + 20, x_stack, u) if k else lerp(r.W + 20, -s, u)
            x = lerp(x, r.W * k / 4 if k else -s, f)
            lefts.append((x, u))
        def line(k):
            x = lefts[k][0]
            return (x + s, r.HH), (x, r.H)

        present = [lefts[k][1] > 0 for k in range(4)]
        for k, key in enumerate(KEYS):
            x, u = lefts[k]
            if u <= 0:
                continue
            a, b = line(k)
            region = halfplane_poly(r, [line_hp(a, b, +1, g if k else 0)])
            if not region:
                continue
            if k < 3 and present[k + 1]:
                c, d = line(k + 1)
                vis = halfplane_poly(r, [line_hp(c, d, -1, g)], region) or region
            else:
                # top card: lay out for its landing spot, carried along with the slide
                x_land = lerp(k * r.px(SLIVER) if k else -s, r.W * k / 4 if k else -s, f)
                land = halfplane_poly(r, [line_hp((x_land + s, r.HH), (x_land, r.H), +1, g if k else 0)])
                vis = shift(land, x - x_land) if land else region
            width = lerp(r.W - max(0, k * r.px(SLIVER)) + s, r.W / 4 + 2 * s, f)
            fb = (x, r.HH, x + width, r.H)
            ox, oy = math.floor(fb[0]), math.floor(fb[1])
            opts = opts_for(key, n_max=1, poly_local=[(px - ox, py - oy) for px, py in vis])
            draw_panel(r, region, self.src[key], local_t(key, t, STARTS[k]), opts, frame_box=fb)
            if k:
                divider_band(r, a, b)
            # keep the band off the header
            r.canvas[:int(round(r.HH))] = OFFWHITE
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        # labels: the top card while stacked, every column after the fan
        top_k = max([k for k in range(4) if lefts[k][1] > 0], default=0)
        for k, key in enumerate(KEYS):
            x = lefts[k][0]
            nxt = lefts[k + 1][0] if k < 3 and lefts[k + 1][1] > 0 else r.W
            poly = halfplane_poly(r, [line_hp((x + s, r.HH), (x, r.H), +1, g if k else 0),
                                      line_hp((nxt + s, r.HH), (nxt, r.H), -1, g)] if nxt < r.W else
                                  [line_hp((x + s, r.HH), (x, r.H), +1, g if k else 0)])
            if not poly:
                continue
            a = ramp(t, STARTS[k] + 0.35, STARTS[k] + 0.6) * (1 if k == top_k else 0)
            a = max(a, ramp(t, FAN[1] - 0.15, FAN[1] + 0.15))
            label_for_poly(r, poly, LABELS[key], alpha=a, margin=40 if k == top_k and f == 0 else 26,
                           bottom=40 if k == top_k and f == 0 else 30)
