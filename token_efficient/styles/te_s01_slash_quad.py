"""S01 slash quad: four slanted columns under the header, all playing at once. The columns rise in one by one,
then a spotlight walks across them (active column full brightness, the others dimmed) so a speaker can talk over
each paper for about 1.8 s."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa


class STYLE(Style):
    SLANT = 120

    def cols(self, r):
        W = r.W
        bot = [0, W * 0.25, W * 0.5, W * 0.75, W]
        top = [0] + [x + r.px(self.SLANT) for x in bot[1:-1]] + [W]
        return slanted_columns(r, top, bot)

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.5), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        polys = self.cols(r)
        T0, TURN = 0.8, (DUR - 0.8) / 4
        for i, (key, poly) in enumerate(zip(KEYS, polys)):
            t_in = 0.1 + 0.1 * i
            u = ramp(t, t_in, t_in + 0.55, ease_out)
            dy = lerp(r.H * 0.5, 0, u)
            p = [(x, y + dy) for x, y in poly]
            fb = bbox(poly)
            fb = (fb[0], fb[1] + dy, fb[2], fb[3] + dy)
            # spotlight
            act = [ramp(t, T0 + k * TURN - 0.15, T0 + k * TURN + 0.15) - ramp(t, T0 + (k + 1) * TURN - 0.15,
                   T0 + (k + 1) * TURN + 0.15) for k in range(4)]
            lit = act[i] if i < 3 else ramp(t, T0 + 3 * TURN - 0.15, T0 + 3 * TURN + 0.15)
            dim = 0.5 * (1 - lit) * ramp(t, T0 - 0.2, T0 + 0.1)
            turn_start = T0 + i * TURN
            lt = local_t(key, t, turn_start) if key in ("spd", "st") else t + START[key]
            draw_panel(r, p, self.src[key], lt, opts_for(key, n_max=2), dim=dim, frame_box=fb)
            label_for_poly(r, p, LABELS[key], alpha=ramp(t, t_in + 0.35, t_in + 0.7))
