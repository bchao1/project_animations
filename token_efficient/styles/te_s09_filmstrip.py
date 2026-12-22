"""S09 filmstrip: the four papers sit on one strip of slanted frames. It opens as four columns, widens so the
first paper fills the frame, pans paper to paper, and folds back into four columns at the end."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

SLANT = 120
OPEN, FOLD = (0.7, 1.15), (7.25, 7.75)
PANS = [(2.4, 2.85), (4.05, 4.5), (5.7, 6.15)]


class STYLE(Style):
    def view(self, t):
        z = ramp(t, *OPEN, ease_io) * (1 - ramp(t, *FOLD, ease_io))
        p = sum(ramp(t, a, b, ease_io) for a, b in PANS)
        p = p * (1 - ramp(t, *FOLD, ease_io))       # fold back to the strip start while narrowing
        return z, p

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        z, p = self.view(t)
        w = lerp(r.W / 4, r.W, z)
        # at the fold the strip must land as four columns: anchor so x_j = (j - p) * w
        xb = [(j - p) * w for j in range(5)]
        top = [x + r.px(SLANT) for x in xb]
        top[0] = xb[0] if p < 1e-3 and z < 1e-3 else top[0]
        polys = slanted_columns(r, top, xb, gap=DIVIDER_PX)
        # outer edges of the strip: squared off when the strip fills the frame
        for i, (key, poly) in enumerate(zip(KEYS, polys)):
            poly = clip_to(poly, content_rect(r))
            if not poly:
                continue
            tin = 0.06 * i
            poly = shift(poly, 0, lerp(r.H * 0.5, 0, ramp(t, tin, tin + 0.5, ease_out)))
            starts = [OPEN[0], PANS[0][0], PANS[1][0], PANS[2][0]]
            draw_panel(r, poly, self.src[key], local_t(key, t, starts[i]), opts_for(key, n_max=1))
            colw = xb[i + 1] - xb[i]
            vis = min(xb[i + 1], r.W) - max(xb[i], 0)
            la = clamp01((vis - r.px(320)) / r.px(60)) * ramp(t, tin + 0.3, tin + 0.6)
            label_for_poly(r, poly, LABELS[key], alpha=la, margin=40 if colw > r.W * 0.5 else 26,
                           bottom=40 if colw > r.W * 0.5 else 30)
