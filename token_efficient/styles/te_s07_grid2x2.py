"""S07 slanted 2x2: a tilted cross of off-white dividers makes four panels. They appear one by one, then a
spotlight with a slow push-in walks through the papers. Centered title."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

T0 = 0.85
TURN = (DUR - T0) / 4


class STYLE(Style):
    def quads(self, r):
        g = r.px(DIVIDER_PX) / 2
        vp, vq = (r.W / 2 + r.px(60), r.HH), (r.W / 2 - r.px(60), r.H)
        ym = (r.HH + r.H) / 2
        hp_, hq = (0, ym + r.px(18)), (r.W, ym - r.px(18))
        L, Rr = line_hp(vp, vq, -1, g), line_hp(vp, vq, +1, g)
        U, D = line_hp(hp_, hq, +1, g), line_hp(hp_, hq, -1, g)
        return [halfplane_poly(r, [L, U]), halfplane_poly(r, [Rr, U]), halfplane_poly(r, [L, D]),
                halfplane_poly(r, [Rr, D])]

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.5), centered=True)
        for i, (key, p) in enumerate(zip(KEYS, self.quads(r))):
            tin = 0.08 + 0.14 * i
            a = ramp(t, tin, tin + 0.4)
            ts = T0 + i * TURN
            lit = ramp(t, ts - 0.15, ts + 0.15) * (1 - ramp(t, ts + TURN - 0.15, ts + TURN + 0.15) if i < 3 else 1)
            dim = 0.45 * (1 - lit) * ramp(t, T0 - 0.2, T0 + 0.1)
            zoom = 1.0 + 0.07 * ramp(t, ts, ts + TURN, lambda x: x) * (1 if t < ts + TURN + 0.3 or i == 3 else 0)
            zoom = zoom * lerp(1.12, 1.0, ramp(t, tin, tin + 0.6, ease_out))
            lt = local_t(key, t, ts) if key in ("spd", "st") else t + START[key]
            draw_panel(r, p, self.src[key], lt, opts_for(key, n_max=2, zoom=zoom), dim=dim, alpha=a)
            label_for_poly(r, p, LABELS[key], alpha=ramp(t, tin + 0.25, tin + 0.55), margin=28, bottom=26)
