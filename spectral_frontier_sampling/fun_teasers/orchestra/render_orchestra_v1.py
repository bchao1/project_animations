"""Spectral Tracing fun teaser #9 'orchestra', v1 (2026-12-06). numpy + PIL frames -> ffmpeg, synthesized music.

A concert stage seen from above. Rows are frequency rings (row r has about r seats, so the seats up to row R grow as
R^2 = tokens). Players wake row by row from the inner (bass) rows outward as the climber's rings rise above the noise
(frontier(14)). Left: full resolution seats and pays all 16,384 seats from step 1. Right: Spectral Tracing hires rows in
the real 11 growth steps of OURS[14] (n/2 rows), just past the waking edge. Payroll = compute (paper FLOP model, cost()).

  0.0-1.6   poster: both stages, title, legend (orchestra tunes: an A and hall hiss)
  1.6-13.2  steps 0..49 on a step clock; players wake; ours hires rows; payroll bars fill
 13.2-15.2  results: "83% of its pay went to sleeping players" (WASTE: sum(cost(256)-cost(2f))/sum(cost(256)) = 0.835,
            as clip M3) and "17.2% of the full-res payroll" (compute_frac(OURS[14]))
 15.2-20.0  bow: the climber final image framed, conductor bows, "5.3x faster" (13.2 s vs 70.5 s, measured), applause

Usage: python render_orchestra_v1.py l|h|still t ...
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (FULL, OURS, PROMPTS, SR, Track, back_out, clamp, cli, compute_frac, cost, ease, ease_out, fmt,  # noqa: E402
                    final, font, frontier, growth_steps, note, text, tokens)

W, H = 1920, 1080
DUR = 20.0
IDX = 14
F = frontier(IDX).astype(float)
OS = OURS[IDX]
WASTE_FULL = float((cost(FULL) - cost(2 * F)).sum() / cost(FULL).sum())          # 0.835 -> "83%"
OURS_FRAC = compute_frac(OS)                                                       # 0.172
SPEEDUP = PROMPTS[IDX]["speedup"]                                                  # 5.33
T_OURS, T_FULL = PROMPTS[IDX]["t_ours"], PROMPTS[IDX]["t_full"]                    # 13.2 s, 70.5 s
assert abs(WASTE_FULL - 0.835) < 0.01 and abs(OURS_FRAC - 0.172) < 0.001

# ------------------------------------------------------------------ palette
GOLD = (232, 190, 110)
GOLD_L = (255, 222, 150)
CREAM = (240, 228, 205)
DIM = (150, 132, 115)
AMBER = (255, 202, 40)
PURPLE = (224, 64, 251)
RED = (255, 92, 92)
SLEEP_HEAD = (88, 82, 80)
SLEEP_CHAIR = (52, 36, 28)
# sections by ring (low -> high frequency)
SECTIONS = [("basses", 1, 8, (205, 70, 80)), ("cellos", 9, 24, (232, 120, 50)), ("violas", 25, 48, (250, 175, 55)),
            ("violins", 49, 88, (255, 230, 120)), ("piccolos", 89, 128, (200, 230, 255))]


def section_of(ring):
    for k, (_, a, b, c) in enumerate(SECTIONS):
        if ring <= b:
            return k
    return len(SECTIONS) - 1


# ------------------------------------------------------------------ timeline
T0, T20, T35, T50 = 1.6, 4.6, 7.0, 13.2       # step clock anchors (steps 0, 20, 35, 50)
T_RES = 13.2
T_END = 15.2
BAR = 2.4                                      # music: bars start 1.2, 3.6, 6.0, 8.4, 10.8; final chord 13.2


def step_at(t):
    """continuous step 0..50 at video time t."""
    return float(np.interp(t, [T0, T20, T35, T50], [0, 20, 35, 50]))


def time_of_step(k):
    return float(np.interp(k, [0, 20, 35, 50], [T0, T20, T35, T50]))


def front_at(t):
    """frontier ring at time t (step k's value holds during step k, short ramp to the next)."""
    s = step_at(t)
    k = int(min(49, math.floor(s)))
    nxt = F[min(49, k + 1)]
    fr = s - math.floor(s)
    return float(F[k] + (nxt - F[k]) * ease(clamp((fr - 0.5) / 0.5)))


def side_at(t):
    """our latent side at time t, with the growth animation progress (old, new, p)."""
    s = step_at(t)
    k = int(min(49, math.floor(s)))
    if k >= 1 and OS[k] != OS[k - 1]:
        p = clamp((s - k) / 0.8)
        return OS[k - 1], OS[k], p
    return OS[k], OS[k], 1.0


# ------------------------------------------------------------------ geometry
R0, R = 50, 435                 # podium radius, stage radius (px)
PODIUM_Y = 800
CX = (480, 1440)
ROWS = 32                       # drawn chair rows, 4 rings each
SP = (R - R0) / ROWS


def ring_r(ring):
    return R0 + ring / 128 * (R - R0)


def build_seats():
    out = []
    for j in range(ROWS):
        ring_c = 4 * j + 2
        rho = ring_r(ring_c)
        n = max(2, int(round(math.pi * rho / SP)))
        for i in range(n):
            th = math.pi * (i + 0.5) / n
            out.append((rho * math.cos(th), -rho * math.sin(th), ring_c, j, i, th))
    return out


SEATS = build_seats()
rng = np.random.default_rng(3)
ZSEAT = set(int(i) for i in rng.choice(len(SEATS), len(SEATS) // 16, replace=False))
ZPH = {i: rng.uniform(0, 1) for i in ZSEAT}


def make_background(stages=True):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    # velvet curtain: vertical pleats, deep burgundy
    pleat = 0.55 + 0.45 * np.cos(x / 1920 * 2 * np.pi * 26) ** 2
    base = np.stack([60 * pleat, 10 * pleat, 18 * pleat], -1)
    vig = np.clip(1 - ((x - W / 2) / (W * 0.75)) ** 2 - ((y - H * 0.45) / (H * 0.9)) ** 2, 0, 1)
    img = base * (0.35 + 0.65 * vig[..., None])
    for cx in (CX if stages else ()):
        d = np.sqrt((x - cx) ** 2 + (y - PODIUM_Y) ** 2)
        inside = (d <= R + 12) & (y <= PODIUM_Y + 6)
        # wood floor: planks along x, warm radial light
        plank = 0.86 + 0.14 * ((np.floor((x - cx) / 23) % 2) * 0.6 + 0.4 * np.sin(y / 7 + np.floor((x - cx) / 23) * 3) ** 2)
        light = np.clip(1.15 - d / (R * 1.25), 0.25, 1.0)
        wood = np.stack([118 * plank, 72 * plank, 40 * plank], -1) * light[..., None]
        rim = (d > R) & (d <= R + 12) & (y <= PODIUM_Y + 6)
        img = np.where(inside[..., None], wood, img)
        img = np.where(rim[..., None], np.array([70, 40, 22], np.float32) * 1.0, img)
        # podium
        pod = d <= R0 - 12
        img = np.where((pod & (y <= PODIUM_Y + 6))[..., None], np.array([40, 22, 14], np.float32), img)
    # front edge shadow below stages
    if stages:
        img[PODIUM_Y + 6:PODIUM_Y + 14] *= 0.4
    return np.clip(img, 0, 255).astype(np.uint8)


BG = make_background()
BG_END = (make_background(stages=False).astype(np.float32) * 0.45).astype(np.uint8)
FINAL = final(IDX, 470)


# ------------------------------------------------------------------ music timing (also drives the beat pulse)
ENTRY = []
for k, (_, a, b, c) in enumerate(SECTIONS):
    st = next(s for s in range(50) if F[s] >= a)
    ENTRY.append(time_of_step(st))


def beat_pulse(t, sec):
    if t < ENTRY[sec]:
        return 0.0
    beat = BAR / 4
    ph = ((t - 1.2) / beat) % 1.0
    return math.exp(-ph * 4)


# ------------------------------------------------------------------ drawing
def draw_conductor(d, cx, t, scale=1.0):
    y0 = PODIUM_Y - 6
    d.ellipse([cx - 13 * scale, y0 - 13 * scale, cx + 13 * scale, y0 + 13 * scale], fill=(20, 16, 18), outline=GOLD, width=2)
    d.ellipse([cx - 6 * scale, y0 - 6 * scale, cx + 6 * scale, y0 + 6 * scale], fill=(230, 210, 190))
    a = -math.pi / 2 + 0.6 * math.sin(t * 2 * math.pi / (BAR / 2))
    d.line([cx, y0, cx + 34 * math.cos(a) * scale, y0 + 34 * math.sin(a) * scale], fill=CREAM, width=2)


def draw_stage(frame, glow, d, dg, side, cx, t, alpha_txt, grow=None):
    """side: latent side whose n/2 rows are hired (seats); grow = (old, new, p) for ours."""
    f = front_at(t)
    if grow is not None:
        old, new, p = grow
        edge = old / 2 + (new / 2 - old / 2) * ease_out(p)
    else:
        old = new = side
        p = 1.0
        edge = side / 2
    zfont = font("cmunti.ttf", 13)
    for si, (sx, sy, ring_c, j, i, th) in enumerate(SEATS):
        x, y = cx + sx, PODIUM_Y + sy
        if ring_c > new / 2:
            continue
        s = 1.0
        if ring_c > old / 2:                                  # newly hired row: chair pops in
            s = back_out(clamp((p - 0.15 * (ring_c - old / 2) / max(1, new / 2 - old / 2)) / 0.75))
            if s <= 0.02:
                continue
        a = clamp((f - (ring_c - 2)) / 3.0)
        sec = section_of(ring_c)
        col = SECTIONS[sec][3]
        cr = 5.6 * s
        d.ellipse([x - cr, y - cr, x + cr, y + cr], fill=SLEEP_CHAIR, outline=(90, 62, 40))
        hr = 3.6 * s
        hc = tuple(int(SLEEP_HEAD[c] + (col[c] - SLEEP_HEAD[c]) * a) for c in range(3))
        d.ellipse([x - hr, y - hr, x + hr, y + hr], fill=hc)
        if a > 0.05:
            pl = 0.75 + 0.45 * beat_pulse(t, sec)
            g = tuple(int(col[c] * a * pl) for c in range(3))
            gr = 7.5 * s
            dg.ellipse([x - gr, y - gr, x + gr, y + gr], fill=g)
        elif si in ZSEAT and alpha_txt > 0:
            ph = (t * 0.45 + ZPH[si]) % 1.0
            zc = tuple(int(v * (1 - ph) * 0.9 * alpha_txt) for v in (190, 180, 200))
            d.text((x + 4 + 6 * ph, y - 8 - 16 * ph), "z", font=zfont, fill=zc)
    # hired-rows edge (ours only)
    if grow is not None:
        rr = ring_r(edge) + SP / 2
        bb = [cx - rr, PODIUM_Y - rr, cx + rr, PODIUM_Y + rr]
        d.arc(bb, 180, 360, fill=AMBER, width=3)
        dg.arc(bb, 180, 360, fill=(255, 190, 40), width=7)
    draw_conductor(d, cx, t)


def centered(d, x, y, s, fnt, fill):
    text(d, (x, y), s, fnt, fill, anchor="mm")


def bar(d, x, y, w, h, frac_total, frac_sleep, col):
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=(30, 16, 16), outline=(110, 80, 60))
    fw = w * clamp(frac_total)
    if fw > 2:
        d.rounded_rectangle([x, y, x + fw, y + h], radius=h // 2, fill=col)
        sw = w * clamp(frac_sleep)
        if sw > 2:
            # sleeping share: grey with black hatch, drawn at the right end of the filled part
            x1 = x + fw
            x0 = x1 - sw
            d.rectangle([x0, y + 1, x1 - 1, y + h - 1], fill=(120, 118, 118))
            for hx in range(int(x0) - h, int(x1), 7):
                d.line([max(x0, hx), y + h - 1 - max(0, x0 - hx), min(x1 - 1, hx + h), y + 1 + max(0, hx + h - x1 + 1)],
                       fill=(30, 30, 30), width=2)


def cum(sched, s):
    """cumulative cost (relative to 50 full-res steps) and its sleeping part, up to continuous step s."""
    k = int(math.floor(s))
    fr = s - k
    c = cost(sched) / 50
    sl = (cost(sched) - cost(np.minimum(2 * F, sched))) / 50
    tot = c[:k].sum() + (c[k] * fr if k < 50 else 0)
    slp = sl[:k].sum() + (sl[k] * fr if k < 50 else 0)
    return float(tot), float(slp)


def frame(t):
    img = Image.fromarray(BG.copy())
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    dg = ImageDraw.Draw(glow)
    end = ease(clamp((t - T_END) / 0.7))            # 0 -> 1 into the bow
    a_txt = 1 - end

    if end < 1:
        draw_stage(img, glow, d, dg, 256, CX[0], t, a_txt)
        draw_stage(img, glow, d, dg, None, CX[1], t, a_txt, grow=side_at(t))
        g = glow.filter(ImageFilter.GaussianBlur(4))
        arr = np.asarray(img).astype(np.float32) + np.asarray(g).astype(np.float32) * 0.5
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(img)

        # title + legend
        centered(d, W / 2, 62, "Spectral Tracing", font("Cinzel.ttf", 62), GOLD_L)
        centered(d, W / 2, 122, "every row of chairs is one frequency. the bass wakes first, the piccolos last.",
                 font("cmunti.ttf", 30), CREAM)
        lf = font("cmunrm.ttf", 24)
        xs = W / 2 - 430
        for nm, a, b, c in SECTIONS:
            d.ellipse([xs, 178 - 8, xs + 16, 178 + 8], fill=c)
            text(d, (xs + 24, 178), nm, lf, CREAM, anchor="lm")
            xs += 24 + d.textlength(nm, font=lf) + 40
        text(d, (xs + 4, 178), "low to high frequency", font("cmunti.ttf", 24), DIM, anchor="lm")

        # stage labels
        centered(d, CX[0], 268, "FULL RESOLUTION", font("Cinzel.ttf", 34), CREAM)
        centered(d, CX[1], 268, "SPECTRAL TRACING", font("Cinzel.ttf", 34), AMBER)

        # step clock between the stages
        s = step_at(t)
        k = int(min(50, max(1, math.ceil(s)))) if s > 0 else 0
        centered(d, W / 2, 252, "STEP", font("Cinzel.ttf", 22), DIM)
        centered(d, W / 2, 290, f"{k}", font("Cinzel.ttf", 46), GOLD_L)
        centered(d, W / 2, 330, "of 50", font("cmunti.ttf", 22), DIM)

        # seats + payroll
        side = side_at(t)
        cur = side[1] if side[2] > 0.5 else side[0]
        sf = font("cmunrm.ttf", 30)
        sfb = font("cmunbx.ttf", 30)
        for i, (cx, n) in enumerate(((CX[0], 256), (CX[1], cur))):
            tok = fmt(tokens(n))
            wv = d.textlength(tok, font=sfb)
            rest = " of 16,384 seats paid"
            wr = d.textlength(rest, font=sf)
            x0 = cx - (wv + wr) / 2
            text(d, (x0, 846), tok, sfb, AMBER if i else CREAM, anchor="lm")
            text(d, (x0 + wv, 846), rest, sf, CREAM, anchor="lm")
            tot, slp = cum(FULL if i == 0 else OS, s)
            bar(d, cx - 350, 880, 700, 24, tot, slp, (200, 160, 90) if i == 0 else AMBER)
            pf = font("cmunrm.ttf", 24)
            text(d, (cx - 350, 930), f"payroll so far: {100 * tot:.0f}% of the full-res bill", pf, DIM, anchor="lm")
        # sleeping legend
        lx, ly = W / 2 - 150, 1000
        d.rectangle([lx, ly - 9, lx + 30, ly + 9], fill=(120, 118, 118))
        for hx in range(int(lx) - 18, int(lx + 30), 7):
            d.line([max(lx, hx), ly + 9 - max(0, lx - hx), min(lx + 30, hx + 18), ly - 9 + max(0, hx + 18 - lx - 30)],
                   fill=(30, 30, 30), width=2)
        text(d, (lx + 42, ly), "pay to players still asleep (noise)", font("cmunti.ttf", 24), DIM, anchor="lm")

        # results
        r = clamp((t - T_RES - 0.1) / 0.25)
        if r > 0:
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            do = ImageDraw.Draw(ov)
            a = int(255 * r * a_txt)
            for cx, s1, c in ((CX[0], f"{WASTE_FULL * 100:.0f}% of its pay went to sleeping players", RED),
                              (CX[1], f"pays only {OURS_FRAC * 100:.1f}% of the full-res bill", AMBER)):
                fb = font("cmunbx.ttf", 32)
                tw = do.textlength(s1, font=fb)
                do.rounded_rectangle([cx - tw / 2 - 18, 560 - 30, cx + tw / 2 + 18, 560 + 30], radius=14,
                                     fill=(18, 8, 10, int(225 * r * a_txt)), outline=c + (a,), width=2)
                do.text((cx, 560), s1, font=fb, fill=c + (a,), anchor="mm")
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        if end > 0:
            arr = np.asarray(img).astype(np.float32) * (1 - 0.85 * end)
            img = Image.fromarray(arr.astype(np.uint8))

    if end > 0:
        img = draw_bow(img, t, end)
    if t < 0.0:
        pass
    return np.asarray(img)


def draw_bow(img, t, end):
    if end >= 1:
        img = Image.fromarray(BG_END)
    # spotlight cone
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    cone = np.clip(1 - np.abs(x - W / 2) / (180 + (y / H) * 420), 0, 1) ** 1.5 * np.clip(1.05 - y / H * 0.6, 0, 1)
    arr = np.asarray(img).astype(np.float32)
    arr += cone[..., None] * np.array([90, 70, 40], np.float32) * end
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # framed picture
    p = back_out(clamp((t - T_END - 0.2) / 0.7), 1.2)
    if p > 0.01:
        sz = int(470 * p)
        pic = Image.fromarray(FINAL).resize((max(1, sz), max(1, sz)), Image.LANCZOS)
        x0, y0 = int(W / 2 - sz / 2), int(360 - sz / 2)
        fr = int(20 * p)
        d.rectangle([x0 - fr, y0 - fr, x0 + sz + fr, y0 + sz + fr], fill=(150, 108, 45))
        d.rectangle([x0 - fr + 4, y0 - fr + 4, x0 + sz + fr - 4, y0 + sz + fr - 4], outline=GOLD_L, width=3)
        d.rectangle([x0 - 3, y0 - 3, x0 + sz + 3, y0 + sz + 3], fill=(60, 40, 20))
        img.paste(pic, (x0, y0))
    # conductor silhouette (front view) bowing, left of the frame
    img = draw_bow_figure(img, 500, 650, t)
    ta = clamp((t - T_END - 0.9) / 0.3)
    if ta > 0:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        do = ImageDraw.Draw(ov)
        a = int(255 * ta)
        do.text((W / 2, 690), f"{SPEEDUP:.1f}× faster", font=font("Cinzel.ttf", 84), fill=PURPLE + (a,), anchor="mm")
        do.text((W / 2, 770), f"{T_OURS:.1f} s instead of {T_FULL:.1f} s at full resolution",
                font=font("cmunti.ttf", 34), fill=CREAM + (a,), anchor="mm")
        tb = clamp((t - T_END - 1.6) / 0.3)
        if tb > 0:
            b = int(255 * tb)
            do.text((W / 2, 870), "Spectral Tracing", font=font("Cinzel.ttf", 52), fill=GOLD_L + (b,), anchor="mm")
            do.text((W / 2, 935), "pay each player only once their part begins", font=font("cmunti.ttf", 36),
                    fill=CREAM + (b,), anchor="mm")
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    # rose petals falling (applause)
    d = ImageDraw.Draw(img)
    rr = np.random.default_rng(11)
    for i in range(36):
        t0 = T_END + 0.8 + rr.uniform(0, 3.0)
        if t < t0:
            continue
        u = t - t0
        px = rr.uniform(200, 1720) + 30 * math.sin(u * 2 + i)
        py = -20 + u * rr.uniform(120, 220)
        if py > H:
            continue
        c = [(220, 60, 80), (240, 200, 120), (255, 150, 160)][i % 3]
        ang = u * 3 + i
        rx, ry = 7, 4 * abs(math.cos(ang)) + 1
        d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=c)
    return img


def draw_bow_figure(img, cx, base, t):
    """front-view conductor silhouette in tails, rim-lit in gold; the bow foreshortens the torso and drops the head."""
    b = 0.0
    tb = t - (T_END + 1.0)
    if tb > 0:
        b = math.sin(math.pi * clamp(tb / 1.5))            # one bow, 0 -> 1 -> 0
    sil = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(sil)
    hip_y = base - 120
    th = 130 * (1 - 0.55 * b)                             # torso height on screen
    sh_y = hip_y - th
    # legs
    d.polygon([(cx - 30, base), (cx - 8, base), (cx - 4, hip_y), (cx - 34, hip_y)], fill=255)
    d.polygon([(cx + 8, base), (cx + 30, base), (cx + 34, hip_y), (cx + 4, hip_y)], fill=255)
    d.ellipse([cx - 40, base - 8, cx - 4, base + 6], fill=255)
    d.ellipse([cx + 4, base - 8, cx + 40, base + 6], fill=255)
    # tailcoat: shoulders to waist, tails flaring below the hip
    d.polygon([(cx - 58, sh_y + 10), (cx + 58, sh_y + 10), (cx + 40, hip_y), (cx + 50, hip_y + 55),
               (cx + 22, hip_y + 18), (cx - 22, hip_y + 18), (cx - 50, hip_y + 55), (cx - 40, hip_y)], fill=255)
    d.ellipse([cx - 60, sh_y - 4, cx - 30, sh_y + 30], fill=255)
    d.ellipse([cx + 30, sh_y - 4, cx + 60, sh_y + 30], fill=255)
    # arms: left hangs, right holds the baton (lowered in the bow)
    d.line([cx - 52, sh_y + 14, cx - 64, sh_y + 14 + th * 0.85], fill=255, width=20)
    ax, ay = cx + 54, sh_y + 14
    ex, ey = cx + 92, sh_y + 14 - 60 * (1 - b) + 60 * b
    d.line([ax, ay, ex, ey], fill=255, width=20)
    # head (drops in front of the shoulders in the bow)
    hy = sh_y - 30 * (1 - b) + 2 * b
    hr = 27 * (1 - 0.1 * b)
    d.ellipse([cx - hr, hy - hr * 1.1, cx + hr, hy + hr * 1.1], fill=255)
    m = np.asarray(sil, np.float32) / 255
    rim = np.asarray(sil.filter(ImageFilter.GaussianBlur(5)), np.float32) / 255
    arr = np.asarray(img).astype(np.float32)
    glow = np.clip(rim - m * 0.0, 0, 1)[..., None] * np.array([150, 112, 50], np.float32)
    arr = arr + glow * (1 - m[..., None])
    arr = arr * (1 - m[..., None]) + np.array([14, 10, 12], np.float32) * m[..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    do = ImageDraw.Draw(out)
    bx, by = ex + 60 * math.cos(-1.0 + 1.6 * b), ey + 60 * math.sin(-1.0 + 1.6 * b)
    do.line([ex, ey, bx, by], fill=CREAM, width=3)
    # white shirt front and bow tie
    if th > 30:
        do.polygon([(cx - 14, sh_y + 12), (cx + 14, sh_y + 12), (cx, sh_y + 12 + th * 0.55)], fill=(225, 215, 200))
        do.polygon([(cx - 12, sh_y + 8), (cx, sh_y + 14), (cx - 12, sh_y + 20)], fill=(14, 10, 12))
        do.polygon([(cx + 12, sh_y + 8), (cx, sh_y + 14), (cx + 12, sh_y + 20)], fill=(14, 10, 12))
    return out


# ------------------------------------------------------------------ audio
def voice(freq, dur, vol, kind="string", vib=5.0, att=0.08, rel=0.25):
    t = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * freq * t + 0.004 * freq / vib * np.sin(2 * np.pi * vib * t) * 2 * np.pi
    if kind == "string":
        y = sum((0.85 ** h) / h * np.sin((h) * ph) for h in range(1, 9))
    elif kind == "bass":
        y = np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
    elif kind == "flute":
        y = np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.02 * np.random.default_rng(int(freq)).standard_normal(len(t))
    else:
        y = np.sin(ph)
    env = np.minimum(1, t / att) * np.clip((dur - t) / rel, 0, 1)
    return vol * y * env


CHORDS = {"D": ["D", "F#", "A"], "Bm": ["B", "D", "F#"], "G": ["G", "B", "D"], "Em": ["E", "G", "B"], "A": ["A", "C#", "E"]}
PROG = [(3.6, "D"), (6.0, "Bm"), (8.4, "G"), (10.8, "A")]
MELODY = {"D": ["F#5", "A5", "D6", "A5"], "Bm": ["F#5", "B5", "D6", "B5"], "G": ["G5", "B5", "D6", "B5"],
          "A": ["A5", "C#6", "E6", "G6"]}


def build_audio(path):
    tr = Track(DUR)
    rng = np.random.default_rng(5)
    beat = BAR / 4
    # hall hiss: noise that fades as the signal grows (noise = what the model starts from)
    n = rng.standard_normal(int(DUR * SR))
    from scipy.signal import butter, lfilter
    bb, aa = butter(2, [400 / (SR / 2), 6000 / (SR / 2)], "band")
    n = lfilter(bb, aa, n)
    tt = np.arange(len(n)) / SR
    hiss_env = np.interp(tt, [0, 1.6, 7.0, 11.5, 13.2, DUR], [0.10, 0.10, 0.06, 0.02, 0.0, 0.0])
    tr.add(n * hiss_env, 0)
    # tuning A (oboe-ish) under the poster
    tr.add(voice(440, 1.5, 0.10, "string", att=0.3, rel=0.5), 0.05)
    tr.add(voice(220, 1.3, 0.05, "string", att=0.4, rel=0.4), 0.3, pan=-0.4)
    # chair knocks at each growth
    for k, o, nw in growth_steps(IDX):
        tk = time_of_step(k)
        y = voice(180 + 0 * k, 0.09, 0.22, "sine", att=0.002, rel=0.08) * np.exp(-np.arange(int(0.09 * SR)) / SR / 0.02)
        tr.add(y, tk, pan=0.6)
    # sections: each enters at its ENTRY time (first beat after), play through the bars
    for start, ch in PROG:
        notes = CHORDS[ch]
        for b in range(4):
            tb = start + b * beat
            if tb >= ENTRY[0]:                              # basses: root, octave 2
                if b % 2 == 0:
                    tr.add(voice(note(notes[0] + "2"), beat * 2, 0.34, "bass", att=0.05, rel=0.3), tb, pan=-0.3)
            if tb >= ENTRY[1]:                              # cellos: arpeggio eighths
                for e, nm in enumerate([notes[0] + "3", notes[2] + "3", notes[0] + "4", notes[2] + "3"][::1]):
                    if e % 2 == b % 2:
                        pass
                    tr.add(voice(note(nm), beat / 2 * 1.2, 0.10, "string", att=0.03, rel=0.12), tb + e * beat / 4,
                           pan=-0.2)
            if tb >= ENTRY[2] and b == 0:                   # violas: sustained third
                tr.add(voice(note(notes[1] + "4"), BAR, 0.08, "string", att=0.25, rel=0.5), tb, pan=0.1)
                tr.add(voice(note(notes[2] + "4"), BAR, 0.06, "string", att=0.25, rel=0.5), tb, pan=0.2)
            if tb >= ENTRY[3]:                              # violins: melody quarters
                tr.add(voice(note(MELODY[ch][b]), beat * 1.05, 0.09, "string", att=0.04, rel=0.15), tb, pan=0.35)
            if tb >= ENTRY[4]:                              # piccolos: sparkle sixteenths
                for e in range(4):
                    nm = [notes[0] + "6", notes[2] + "6", notes[1] + "7", notes[2] + "6"][e]
                    tr.add(voice(note(nm), beat / 4, 0.035, "flute", att=0.01, rel=0.05), tb + e * beat / 4, pan=0.6)
    # final chord: everyone, D major, swell
    for nm, v, kind, pan in (("D2", 0.34, "bass", -0.3), ("D3", 0.14, "string", -0.2), ("A3", 0.12, "string", -0.1),
                             ("F#4", 0.10, "string", 0.1), ("A4", 0.08, "string", 0.15), ("D5", 0.09, "string", 0.3),
                             ("F#5", 0.07, "string", 0.35), ("D6", 0.04, "flute", 0.5), ("A6", 0.03, "flute", 0.6)):
        tr.add(voice(note(nm), 3.6, v, kind, att=0.12, rel=1.6), 13.2, pan=pan)
    # applause: many short claps
    for i in range(1400):
        tc = rng.uniform(T_END + 0.6, DUR)
        L = int(0.012 * SR)
        y = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.003 * SR)) * 0.06
        env = clamp((tc - T_END - 0.6) / 0.8) * clamp((DUR - tc) / 0.8)
        tr.add(lfilter(*butter(2, [800 / (SR / 2), 5000 / (SR / 2)], "band"), y) * env * 4, tc,
               pan=rng.uniform(-0.9, 0.9))
    # hall reverb
    ir_len = int(1.8 * SR)
    ir = rng.standard_normal((ir_len, 2)) * np.exp(-np.arange(ir_len) / (0.45 * SR))[:, None]
    ir /= np.abs(ir).sum(0) ** 0.5 * 8
    wet = np.stack([fftconvolve(tr.buf[:, c], ir[:, c])[:len(tr.buf)] for c in range(2)], 1)
    tr.buf = tr.buf + 0.35 * wet
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, "ST_orchestra_v1", build_audio, workers=14)
