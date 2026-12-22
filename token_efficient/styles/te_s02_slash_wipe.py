"""S02 slash wipe: one paper at a time fills the frame (1.75 s each). A 10 px off-white diagonal divider sweeps
right to left to reveal the next paper. At 7.0 s the same wipe reveals all four papers as slanted columns."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

STARTS = [0.0, 1.75, 3.5, 5.25]
QUAD_T = 7.0
WIPE = 0.42
SLANT = 150


class STYLE(Style):
    def full(self, r, key, t, start, alpha=1.0):
        poly = content_rect(r)
        draw_panel(r, poly, self.src[key], local_t(key, t, start), opts_for(key, n_max=3))
        label_for_poly(r, poly, LABELS[key], alpha=alpha, margin=48, bottom=40)

    def quad(self, r, t, alpha=1.0):
        polys = cols_from_bottom(r, [0, r.W * .25, r.W * .5, r.W * .75, r.W], SLANT * 0.8)
        for k, (key, p) in enumerate(zip(KEYS, polys)):
            draw_panel(r, p, self.src[key], local_t(key, t, QUAD_T + 5) if key in ("spd", "st") else t + START[key],
                       opts_for(key, n_max=2))
            label_for_poly(r, p, LABELS[key], alpha=alpha)

    def scene(self, r, idx, t, label_alpha=1.0):
        if idx < 4:
            self.full(r, KEYS[idx], t, STARTS[idx], label_alpha)
        else:
            self.quad(r, t, label_alpha)

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.05, 0.45), title_dx=lerp(-30, 0, ramp(t, 0.05, 0.6, ease_out)))
        cuts = STARTS + [QUAD_T]
        idx = max(k for k, c in enumerate(cuts) if t >= c)
        u = ramp(t, cuts[idx], cuts[idx] + WIPE, ease_io)
        # previous scene underneath during the wipe (off-white page before the first)
        if u < 1 and idx > 0:
            self.scene(r, idx - 1, t, label_alpha=1 - ramp(t, cuts[idx], cuts[idx] + 0.15))
        # moving divider: bottom x goes from right (off) to left (off)
        s = r.px(SLANT)
        xb = lerp(r.W + 30, -s - 30, u)
        p, q = (xb + s, r.HH), (xb, r.H)
        new_poly = halfplane_poly(r, [line_hp(p, q, +1, r.px(DIVIDER_PX) / 2)])
        if u >= 1:
            new_poly = content_rect(r)
        if new_poly:
            tmp_alpha = ramp(t, cuts[idx] + WIPE * 0.6, cuts[idx] + WIPE + 0.25)
            if idx < 4:
                key = KEYS[idx]
                full = content_rect(r)
                fb = bbox(full)
                pl = [(x - math.floor(fb[0]), y - math.floor(fb[1])) for x, y in full]
                draw_panel(r, new_poly, self.src[key], local_t(key, t, STARTS[idx]),
                           opts_for(key, n_max=3, poly_local=pl), frame_box=fb)
                label_for_poly(r, content_rect(r), LABELS[key], alpha=tmp_alpha, margin=48, bottom=40)
            else:
                # quad revealed behind the wipe: draw into a temp canvas region by clipping each column
                polys = cols_from_bottom(r, [0, r.W * .25, r.W * .5, r.W * .75, r.W], SLANT * 0.8)
                for k, (key, pc) in enumerate(zip(KEYS, polys)):
                    pc2 = clip_to(pc, new_poly) if u < 1 else pc
                    if pc2:
                        lt = 1e3 if key in ("spd", "st") else t + START[key]
                        fb = bbox(pc)
                        pl = [(x - math.floor(fb[0]), y - math.floor(fb[1])) for x, y in pc]
                        draw_panel(r, pc2, self.src[key], lt, opts_for(key, n_max=2, poly_local=pl), frame_box=fb)
                    label_for_poly(r, pc, LABELS[key], alpha=tmp_alpha)
        if 0 < u < 1:
            divider_band(r, p, q)
