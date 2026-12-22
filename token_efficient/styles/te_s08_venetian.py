"""S08 venetian slashes: one paper fills the frame at a time. Each change runs as six diagonal stripes that flip
to the next paper one after another, each with a moving off-white edge."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

STARTS = [0.0, 2.0, 4.0, 6.0]
N, SLANT, STAG, FLIP = 6, 170, 0.05, 0.3


class STYLE(Style):
    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        idx = max(k for k, c in enumerate(STARTS) if t >= c)
        T = STARTS[idx]
        full = content_rect(r)
        key = KEYS[idx]
        s = r.px(SLANT)
        span = r.W + s
        xs = [-s + span * j / N for j in range(N + 1)]
        g = r.px(DIVIDER_PX) / 2
        done = t >= T + STAG * (N - 1) + FLIP
        if not done and idx > 0:
            kp = KEYS[idx - 1]
            draw_panel(r, full, self.src[kp], local_t(kp, t, STARTS[idx - 1]), opts_for(kp, n_max=3))
            label_for_poly(r, full, LABELS[kp], alpha=1 - ramp(t, T, T + 0.12), margin=48, bottom=40)
        if done:
            draw_panel(r, full, self.src[key], local_t(key, t, T), opts_for(key, n_max=3))
        else:
            for j in range(N):
                u = ramp(t, T + j * STAG, T + j * STAG + FLIP, ease_io)
                if u <= 0:
                    continue
                xl, xr = xs[j], xs[j + 1]
                xm = lerp(xl, xr, u)
                hps = [line_hp((xl + s, r.HH), (xl, r.H), +1, 0), line_hp((xm + s, r.HH), (xm, r.H), -1, g if u < 1 else 0)]
                p = halfplane_poly(r, hps)
                if p:
                    draw_panel(r, p, self.src[key], local_t(key, t, T), opts_for(key, n_max=3, poly_local=None),
                               frame_box=bbox(full))
                if 0 < u < 1:
                    band = halfplane_poly(r, [line_hp((xm + s, r.HH), (xm, r.H), +1, -g),
                                              line_hp((xm + s, r.HH), (xm, r.H), -1, -g)])
                    if band:
                        fill_poly(r, band, OFFWHITE)
        label_for_poly(r, full, LABELS[key], alpha=ramp(t, T + 0.3, T + 0.55), margin=48, bottom=40)
