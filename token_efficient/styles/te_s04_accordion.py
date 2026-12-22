"""S04 accordion: four slanted columns. Each paper in turn widens to half the frame while the others narrow
and dim; labels show on columns wide enough to hold them. Ends back on four equal columns."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

T0, TURN, TR = 0.7, 1.7, 0.42
SLANT = 120
BIG = 3.6


class STYLE(Style):
    def weights(self, t):
        states = [[1, 1, 1, 1]]
        times = [0.0]
        for k in range(4):
            w = [1] * 4
            w[k] = BIG
            states.append(w)
            times.append(T0 + k * TURN)
        states.append([1, 1, 1, 1])
        times.append(T0 + 4 * TURN)
        cur = states[0]
        for k in range(1, len(states)):
            u = ramp(t, times[k], times[k] + TR, ease_io)
            cur = [lerp(a, b, u) for a, b in zip(cur, states[k])]
        return cur

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        w = self.weights(t)
        tot = sum(w)
        xb = [0]
        for v in w:
            xb.append(xb[-1] + r.W * v / tot)
        polys = cols_from_bottom(r, xb, SLANT)
        wmax = r.W * BIG / (BIG + 3) + r.px(SLANT)
        for i, (key, p) in enumerate(zip(KEYS, polys)):
            t_in = 0.08 * i
            dy = lerp(r.H * 0.5, 0, ramp(t, t_in, t_in + 0.5, ease_out))
            p = shift(p, 0, dy)
            b = bbox(p)
            cx = (b[0] + b[2]) / 2
            act = (w[i] - 1) / (BIG - 1)
            dim = 0.38 * (1 - act) * ramp(t, T0 - 0.1, T0 + 0.2) * (1 - ramp(t, T0 + 4 * TURN, T0 + 4 * TURN + TR))
            start = T0 + i * TURN
            lt = local_t(key, t, start) if key in ("spd", "st") else t + START[key]
            draw_panel(r, p, self.src[key], lt, opts_for(key, n_max=1), dim=dim,
                       frame_box=(cx - wmax / 2, b[1], cx + wmax / 2, b[3]))
            colw = (xb[i + 1] - xb[i])
            la = clamp01((colw - r.px(330)) / r.px(60)) * ramp(t, t_in + 0.3, t_in + 0.6)
            label_for_poly(r, p, LABELS[key], alpha=la)
