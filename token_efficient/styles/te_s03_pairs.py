"""S03 pairs: one diagonal divider splits the frame in two. First the two "fewer tokens in space" papers
(Foveated, LoT), then a vertical push swaps in the two "fewer tokens over time" papers (SPEED, Spectral Tracing).
Centered title."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

SWAP = 3.85
PUSH = 0.45
SLANT = 140


class STYLE(Style):
    def halves(self, r):
        s = r.px(SLANT) / 2
        p, q = (r.W / 2 + s, r.HH), (r.W / 2 - s, r.H)
        g = r.px(DIVIDER_PX) / 2
        return halfplane_poly(r, [line_hp(p, q, -1, g)]), halfplane_poly(r, [line_hp(p, q, +1, g)])

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.05, 0.5), centered=True)
        L, Rp = self.halves(r)
        Hc = r.H - r.HH
        u = ramp(t, SWAP, SWAP + PUSH, ease_io)
        intro = ramp(t, 0.0, 0.55, ease_out)
        swap_start = SWAP + 0.05
        for side, poly, (ka, kb), sgn in ((0, L, ("fov", "spd"), -1), (1, Rp, ("lot", "st"), +1)):
            fb = bbox(poly)
            d0 = (1 - intro) * Hc * (-sgn)          # intro: left slides down from the top, right up from below
            if u < 1:
                dy = d0 + sgn * u * Hc * -1
                draw_panel(r, shift(poly, 0, 0), self.src[ka], local_t(ka, t, 0.0), opts_for(ka, n_max=2),
                           frame_box=(fb[0], fb[1] + dy, fb[2], fb[3] + dy))
            if u > 0:
                dy = sgn * (1 - u) * Hc
                draw_panel(r, poly, self.src[kb], local_t(kb, t, swap_start), opts_for(kb, n_max=2),
                           frame_box=(fb[0], fb[1] + dy, fb[2], fb[3] + dy))
            la = ramp(t, 0.35, 0.7) * (1 - ramp(t, SWAP - 0.05, SWAP + 0.1))
            lb = ramp(t, SWAP + PUSH - 0.05, SWAP + PUSH + 0.25)
            label_for_poly(r, poly, LABELS[ka], alpha=la, margin=40, bottom=40)
            label_for_poly(r, poly, LABELS[kb], alpha=lb, margin=40, bottom=40)
        # the moving footage must not paint over the header
        r.canvas[:int(round(r.HH))] = OFFWHITE
        draw_header(r, title_alpha=ramp(t, 0.05, 0.5), centered=True)
