"""S06 build-up: starts with one paper filling the frame. Every 2 s a new slanted column slides in from the right
and the earlier columns make room, so the frame ends as all four papers side by side."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

STAGE = [0.0, 2.0, 4.0, 6.0]
TR = 0.5
SLANT = 120


class STYLE(Style):
    def bounds(self, r, t):
        W = r.W
        off = W + r.px(SLANT) + r.px(20)
        xb = [0, off, off, off, W]
        for n in range(2, 5):
            u = ramp(t, STAGE[n - 1], STAGE[n - 1] + TR, ease_io)
            if u <= 0:
                break
            for j in range(1, n):
                prev = xb[j]
                xb[j] = lerp(prev, W * j / n, u)
        # a boundary further right than the frame means that column has not arrived
        return [min(x, off) for x in xb[:4]] + [W]

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        xb = self.bounds(r, t)
        top = [0] + [x + r.px(SLANT) for x in xb[1:4]] + [r.W]
        polys = slanted_columns(r, top, xb)
        intro = ramp(t, 0.0, 0.5, ease_out)
        for i, (key, p) in enumerate(zip(KEYS, polys)):
            if xb[i] >= r.W:
                continue
            p = clip_to(p, content_rect(r))
            if not p:
                continue
            if i == 0:
                p = shift(p, 0, (1 - intro) * r.H * 0.5)
            b = bbox(p)
            draw_panel(r, p, self.src[key], local_t(key, t, STAGE[i]), opts_for(key, n_max=1))
            colw = (xb[i + 1] - xb[i])
            la = clamp01((colw - r.px(300)) / r.px(60)) * ramp(t, STAGE[i] + 0.3, STAGE[i] + 0.6)
            label_for_poly(r, p, LABELS[key], alpha=la, margin=34 if colw > r.W * 0.4 else 26,
                           bottom=40 if colw > r.W * 0.4 else 30)
