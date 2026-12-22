"""S05 hero + strip: the active paper fills a large panel with a diagonal right edge; the other three wait in a
stack of thumbnails on the right, split by tilted dividers. Every 2 s the next paper wipes into the hero panel."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from te_common import *  # noqa

TURN, WIPE = 2.0, 0.42


class STYLE(Style):
    def layout(self, r):
        g = r.px(DIVIDER_PX) / 2
        p, q = (r.W * 0.665, r.HH), (r.W * 0.615, r.H)
        hero = halfplane_poly(r, [line_hp(p, q, -1, g)])
        right = halfplane_poly(r, [line_hp(p, q, +1, g)])
        Hc = r.H - r.HH
        lines = []
        for j in (1, 2):
            y = r.HH + Hc * j / 3
            lines.append(((0, y + r.px(16)), (r.W, y - r.px(16))))
        thumbs = []
        for j in range(3):
            hps = []
            if j > 0:
                a, b = lines[j - 1]
                hps.append(line_hp(a, b, -1, g))     # below line j-1 (left side of a left->right line is down)
            if j < 2:
                a, b = lines[j]
                hps.append(line_hp(a, b, +1, g))     # above line j
            thumbs.append(halfplane_poly(r, hps, right))
        return hero, thumbs, (p, q)

    def frame(self, r, t):
        r.clear()
        draw_header(r, title_alpha=ramp(t, 0.0, 0.45), title_dx=lerp(-30, 0, ramp(t, 0, 0.6, ease_out)))
        hero, thumbs, (hp, hq) = self.layout(r)
        k = min(3, int(t // TURN))
        u = ramp(t, k * TURN, k * TURN + WIPE, ease_io) if k > 0 else 1.0
        intro = ramp(t, 0.0, 0.5, ease_out)
        hb = bbox(hero)
        # hero: previous paper under the wipe
        if u < 1:
            kp = KEYS[k - 1]
            draw_panel(r, hero, self.src[kp], local_t(kp, t, (k - 1) * TURN), opts_for(kp, n_max=2))
            label_for_poly(r, hero, LABELS[kp], alpha=1 - ramp(t, k * TURN, k * TURN + 0.15), margin=40, bottom=40)
        key = KEYS[k]
        s = hp[0] - hq[0]
        xb = lerp(hb[2] + 20, hb[0] - s - 40, u)
        a, b = (xb + s, r.HH), (xb, r.H)
        reg = clip_to(halfplane_poly(r, [line_hp(a, b, +1, r.px(DIVIDER_PX) / 2)]), hero) if u < 1 else hero
        dx = (1 - intro) * -hb[2]
        if reg:
            fb = (hb[0] + dx, hb[1], hb[2] + dx, hb[3])
            pl = [(x + dx - math.floor(fb[0]), y - math.floor(fb[1])) for x, y in hero]
            draw_panel(r, shift(reg, dx), self.src[key], local_t(key, t, k * TURN),
                       opts_for(key, n_max=2, poly_local=pl), frame_box=fb)
        label_for_poly(r, hero, LABELS[key], alpha=ramp(t, k * TURN + WIPE * 0.7, k * TURN + WIPE + 0.2) if k
                       else ramp(t, 0.3, 0.6), margin=40, bottom=40)
        if 0 < u < 1:
            # divider band clipped to the hero panel: draw it as a thin polygon
            g = r.px(DIVIDER_PX) / 2
            band = halfplane_poly(r, [line_hp(a, b, +1, -g), line_hp(a, b, -1, -g)])
            band = clip_to(band, hero)
            if band:
                fill_poly(r, band, OFFWHITE)
        # thumbs: the other three papers in play order, crossfade at each turn
        others = [x for x in KEYS if x != key]
        prev = [x for x in KEYS if x != KEYS[k - 1]] if k > 0 else others
        cf = ramp(t, k * TURN, k * TURN + WIPE) if k > 0 else 1.0
        for j, poly in enumerate(thumbs):
            tin = 0.1 + 0.1 * j
            dxj = lerp(r.W * 0.5, 0, ramp(t, tin, tin + 0.5, ease_out))
            pj = shift(poly, dxj)
            for kk, al in ((prev[j], 1 - cf), (others[j], cf)):
                if al <= 0.003:
                    continue
                draw_panel(r, pj, self.src[kk], local_t(kk, t, 99) if kk in ("spd", "st") else t + START[kk],
                           opts_for(kk, n_max=2), alpha=al if kk != prev[j] or al < 1 else 1.0)
            for kk, al in ((prev[j], 1 - cf), (others[j], cf)):
                if prev[j] == others[j]:
                    al = 1.0
                label_for_poly(r, pj, LABELS[kk], alpha=al * ramp(t, tin + 0.3, tin + 0.6), margin=24, bottom=22)
                if prev[j] == others[j]:
                    break
