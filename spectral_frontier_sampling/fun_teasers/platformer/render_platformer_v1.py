"""Spectral Tracing, 20-s 8-bit platformer teaser "SPECTRAL TRACER", v1 (numpy + PIL frames -> ffmpeg, chiptune). No manim.

The level is paper Fig. 2 on the climber (prompt 14): x = sampling step 1..50, height = per-step compute (FLOP model,
cost(n), full res = top of the screen). Inside each column: warm bricks up to the spectral frontier (signal, coloured
from the final image), static fuzz above it (noise). Three runners walk the same steps:
  TRACER (ours, amber)   : stands on OURS[14]; its path is built under its feet (online, not known ahead).
  2X STAGES (SPEED-3)    : a fixed, pre-built path 64 -> 128 at step 27 -> 256 at step 36: two giant leaps into noise.
  FULL RES (red)         : walks on the ceiling (256 at every step).
Columns a runner has walked are tinted in its colour up to its path (= the compute it paid); the part a rival pays
above our path is hatched. Bottom HUD: compute paid so far as a share of 50 full-res steps (compute_frac).

  0.0-2.2  title screen over the level start (poster frame), PRESS START
  2.2-2.9  READY / GO
  2.9-13.4 the run, step clock 0 -> 50 (slow around the growths), inset = x0-hat of ours on its real token grid
 13.4-14.3 hero enters the goal picture, LEVEL CLEAR
 14.3-15.6 zoom out: the whole level = paper Fig. 2 painted by the three runners
 15.6-20.0 score screen: final image + compute 17.2% / 34.7% / 100%, "2X LESS THAN 2X STAGES", "5.3X FASTER"

Numbers: compute_frac(OURS[14]) = 0.172, compute_frac(SPEED3) = 0.347, full = 1.0 (paper FLOP model, same as clip C3);
5.3X = measured 13.2 s vs 70.5 s (PROMPTS[14]). Tokens in the inset = (n/2)^2 of 16,384.
Usage: python render_platformer_v1.py l|h | still t ...
"""
import os
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (OURS, SPEED3, FULL, PROMPTS, N_STEPS, cost, compute_frac, frontier, x0, final, token_mosaic,  # noqa: E402
                    font, fmt, clamp, ease, ease_out, back_out, Track, SR, note, cli)

NAME = "ST_platformer_v1"
DUR = 20.0
IDX = 14
LW, LH = 480, 270          # low-res canvas, upscaled x4
S = 4
FNT = "PressStart2P-Regular.ttf"

# palette
BG = (10, 12, 34)
AMBER = (255, 202, 40)
CYAN = (70, 210, 255)
RED = (255, 82, 82)
PURPLE = (224, 64, 251)
WHITE = (255, 255, 255)
GREY = (150, 150, 160)
SHADOW = (40, 0, 60)
DIRT = (92, 52, 30)
GRASS = (60, 170, 70)

# geometry (low-res px)
BASE = 232                 # ground line
HS = 168                   # cost 1.0 -> 168 px (top lane at y = 64)
SW0 = 16                   # px per step while running
GOAL_W = 64

# numbers
F = frontier(IDX)
C_OURS, C_S3, C_FULL = compute_frac(OURS[IDX]), compute_frac(SPEED3), compute_frac(FULL)
assert abs(C_OURS - PROMPTS[IDX]["compute"]["ours"]) < 1e-3 and abs(C_S3 - PROMPTS[IDX]["compute"]["speed3"]) < 1e-3
SPEEDUP = PROMPTS[IDX]["speedup"]
T_OURS, T_FULL = PROMPTS[IDX]["t_ours"], PROMPTS[IDX]["t_full"]
RATIO = C_S3 / C_OURS
LAG = {"ours": -0.25, "s3": 0.5, "full": 1.35}     # start positions (steps behind): no overlapping sprites

SCHED = {"ours": OURS[IDX], "s3": SPEED3, "full": FULL}
COL = {"ours": AMBER, "s3": CYAN, "full": RED}
PH = {k: np.round(cost(v) * HS).astype(int) for k, v in SCHED.items()}     # path height per step (px)
SIG = np.round(cost(2 * F) * HS).astype(int)                                 # frontier height per step (px)
CUM = {k: np.concatenate([[0], np.cumsum(cost(v))]) / N_STEPS for k, v in SCHED.items()}

# ------------------------------------------------------------------ timeline
T_GO = 2.2
T_RUN = 2.9
KEYS = [(T_RUN, 0.0), (4.7, 19.0), (5.6, 21.0), (6.1, 26.0), (7.2, 28.2), (7.9, 34.6), (9.1, 37.2),
        (12.5, 47.0), (13.4, 50.0)]
T_GOAL = 13.4
T_CLEAR = 13.9
T_ZOOM = (14.3, 15.2)
T_SCORE = 15.6
T_BARS = (16.0, 16.9)
T_LESS = 17.2
T_FAST = 18.0
T_NAME = 18.7


def kclock(t):
    """step position 0..50 of the runners."""
    if t <= KEYS[0][0]:
        return 0.0
    for (t0, k0), (t1, k1) in zip(KEYS, KEYS[1:]):
        if t <= t1:
            return k0 + (k1 - k0) * (t - t0) / (t1 - t0)
    return 50.0 + max(0.0, t - KEYS[-1][0]) * 1.6


# ------------------------------------------------------------------ text
@lru_cache(maxsize=4096)
def text_rgba(s, size, color, shadow=True):
    f = font(FNT, size)
    off = 1 if shadow else 0
    w = int(f.getlength(s)) + off + 1
    h = size + off + 1
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if shadow:
        d.text((off, off), s, font=f, fill=SHADOW + (255,))
    d.text((0, 0), s, font=f, fill=tuple(color) + (255,))
    return im


def put(cv, s, size, color, x, y, anchor="l", alpha=1.0, scale=1, shadow=True):
    if alpha <= 0:
        return
    im = text_rgba(s, size, tuple(color), shadow)
    if scale != 1:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.NEAREST)
    if alpha < 1:
        im = im.copy()
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    if anchor == "c":
        x -= im.width // 2
        y -= im.height // 2
    elif anchor == "r":
        x -= im.width
    cv.alpha_composite(im, (int(x), int(y))) if 0 <= x and 0 <= y and x + im.width <= cv.width and \
        y + im.height <= cv.height else _clip(cv, im, int(x), int(y))


def _clip(cv, im, x, y):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cv.width, x + im.width), min(cv.height, y + im.height)
    if x1 > x0 and y1 > y0:
        cv.alpha_composite(im.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))


# ------------------------------------------------------------------ sprites (original pixel art)
HERO = ["....aa....",
        "....y.....",
        "..oooooo..",
        ".oooooooo.",
        ".okkkkkko.",
        ".okwkkwko.",
        ".okkkkkko.",
        ".oooooooo.",
        "..oddddo..",
        ".oooooooo.",
        "o.oooooo.o",
        "..oo..oo..",
        "..dd..dd..",
        ".ddd..ddd."]
HERO_B = HERO[:11] + ["...oooo...", "...d..d...", "..dd..dd.."]
RIVAL = ["..cc..cc....",
         "..cccccc....",
         ".cccccccccc.",
         ".cwwcccwwcc.",
         ".cbbcccbbcc.",
         ".cccccccccc.",
         "cccxcxxcxccc",
         "cccxcxxcxccc",
         ".cccccccccc.",
         ".cccccccccc.",
         "..cc....cc..",
         "..cc....cc..",
         ".bbb....bbb."]
RIVAL_B = RIVAL[:10] + ["...cc..cc...", "...cc..cc...", "..bbb..bbb.."]
BRUTE = ["...rrrrrrrr...",
         "..rrrrrrrrrr..",
         "..rwwrrrrwwr..",
         "..rkkrrrrkkr..",
         "..rrrrrrrrrr..",
         "ggrrrrrrrrrrgg",
         "ggrrhhhhhhrrgg",
         "ggrrhhhhhhrrgg",
         "ggrrrrrrrrrrgg",
         "ggrrrrrrrrrrgg",
         "..rrrrrrrrrr..",
         "..rrr....rrr..",
         "..rrr....rrr..",
         ".kkkk....kkkk."]
BRUTE_B = BRUTE[:11] + ["...rrr..rrr...", "...rrr..rrr...", "..kkkk..kkkk.."]
PAL = {"a": AMBER, "y": (255, 255, 200), "o": AMBER, "k": (30, 20, 10), "w": WHITE, "d": (150, 90, 0),
       "c": CYAN, "b": (20, 60, 120), "x": (255, 255, 255), "r": RED, "g": (120, 30, 30), "h": (255, 200, 200)}


@lru_cache(None)
def sprite(rows):
    h, w = len(rows), len(rows[0])
    im = np.zeros((h, w, 4), np.uint8)
    for i, r in enumerate(rows):
        for j, ch in enumerate(r):
            if ch != ".":
                im[i, j, :3] = PAL[ch]
                im[i, j, 3] = 255
    return Image.fromarray(im, "RGBA")


def draw_sprite(cv, rows, x, y_feet, flip=False, alpha=1.0):
    im = sprite(tuple(rows))
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if alpha < 1:
        im = im.copy()
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    _clip(cv, im, int(round(x - im.width / 2)), int(round(y_feet - im.height)))


# ------------------------------------------------------------------ level art
@lru_cache(None)
def brick_tex():
    """signal texture: the climber's final image, as 4x3 bricks with mortar, mapped onto the level (steps x height)."""
    W_ = N_STEPS * SW0
    img = final(IDX, 512).astype(np.float32)
    im = np.asarray(Image.fromarray(img.astype(np.uint8)).resize((W_ // 4, HS // 3), Image.BOX), np.float32)
    im = im[::-1]                                     # bottom of the level = bottom of the image
    big = np.repeat(np.repeat(im, 3, 0), 4, 1)[:HS, :W_]
    # warm it a bit and add mortar lines
    big = np.clip(big * 0.85 + np.array([40, 18, 0]), 0, 255)
    yy, xx = np.mgrid[0:HS, 0:W_]
    mortar = (yy % 3 == 2) | (((xx + 2 * ((yy // 3) % 2)) % 4) == 3)
    big[mortar] *= 0.55
    return big.astype(np.uint8)          # row 0 = bottom


@lru_cache(None)
def noise_frames():
    rng = np.random.default_rng(3)
    out = []
    for _ in range(8):
        v = rng.integers(0, 4, (HS, N_STEPS * SW0))
        lvl = np.array([18, 38, 62, 96])[v]
        sp = rng.random((HS, N_STEPS * SW0)) < 0.025
        lvl = np.where(sp, 170, lvl)
        rgb = np.stack([lvl * 0.75, lvl * 0.8, lvl * 1.15], -1)
        out.append(np.clip(rgb, 0, 255).astype(np.uint8))
    return out


def level_world(t, k_paid):
    """the whole level at SW0 px/step, row 0 = bottom (HS x 50*SW0 x 3), with paid tints and hatch."""
    nz = noise_frames()[int(t * 15) % 8].astype(np.float32)
    br = brick_tex().astype(np.float32)
    W_ = N_STEPS * SW0
    col = np.repeat(np.arange(N_STEPS), SW0)
    yy = np.arange(HS)[:, None]
    sig = SIG[col][None]
    world = np.where((yy < sig)[..., None], br, nz)
    # paid tints: full first, then 2x stages, then ours
    xx = np.arange(W_)[None]
    hatch = ((xx + yy + int(t * 30)) % 6) < 2
    po = PH["ours"][col][None]
    for key, a in (("full", 0.42), ("s3", 0.45), ("ours", 0.5)):
        kp = k_paid[key]
        if kp <= 0:
            continue
        paid_cols = col[None] < np.floor(kp)
        part = np.clip(kp - np.floor(kp), 0, 1)
        edge = (col[None] == np.floor(kp)) & ((np.arange(W_)[None] % SW0) < part * SW0)
        m = (paid_cols | edge) & (yy < PH[key][col][None])
        c = np.array(COL[key], np.float32)
        world = np.where(m[..., None], world * (1 - a) + c * a, world)
        if key != "ours":
            hm = m & (yy >= np.maximum(po, sig)) & hatch          # noise they paid above our path
            world = np.where(hm[..., None], world * 0.35 + c * 0.65, world)
    # frontier glow line
    fl = (yy == sig) | (yy == sig + 1)
    world = np.where((fl & (sig > 0))[..., None], world * 0.3 + 255 * 0.7, world)
    return world


def draw_level(cv_np, t, sw, cam, k_paid, ours_k):
    """blit the world (scaled to sw px per step) at screen x = j*sw - cam, plus the runners' paths."""
    world = level_world(t, k_paid).astype(np.uint8)
    W_ = N_STEPS * SW0
    wpx = int(round(N_STEPS * sw))
    if wpx != W_:
        world = np.asarray(Image.fromarray(world).resize((wpx, HS), Image.NEAREST))
    img = world[::-1]                                  # row 0 = top now
    x0 = int(round(-cam))
    xa, xb = max(0, x0), min(LW, x0 + wpx)
    if xb > xa:
        cv_np[BASE - HS:BASE, xa:xb] = img[:, xa - x0:xb - x0]
    # paths: fixed ones drawn ahead (dim), ours only where it has walked (+1 step, built under its feet)
    for key in ("full", "s3", "ours"):
        c = np.array(COL[key])
        for j in range(N_STEPS):
            if key == "ours" and j > ours_k + 0.6:
                break
            xa_, xb_ = int(round(j * sw - cam)), int(round((j + 1) * sw - cam))
            if xb_ <= 0 or xa_ >= LW:
                continue
            xa_, xb_ = max(0, xa_), min(LW, xb_)
            y = BASE - PH[key][j]
            bright = key == "ours" or j < k_paid[key] + 1
            cc = c if bright else (c * 0.45).astype(int)
            cv_np[max(0, y - 2):y, xa_:xb_] = cc
            # vertical riser to next step
            if j + 1 < N_STEPS and PH[key][j + 1] != PH[key][j] and not (key == "ours" and j + 1 > ours_k + 0.6):
                y2 = BASE - PH[key][j + 1]
                cv_np[min(y, y2) - 2:max(y, y2), max(0, xb_ - 2):xb_] = cc
    # ground
    cv_np[BASE:BASE + 4] = DIRT
    cv_np[BASE:BASE + 1] = GRASS


def runner_pos(key, k):
    """(step pos, y_feet, airborne) with jump arcs at the growths."""
    ph = PH[key]
    j = int(np.clip(np.floor(k), 0, N_STEPS - 1))
    y = ph[j]
    air = False
    J = 0.55 if key == "ours" else 1.1
    nxt = j + 1
    if nxt < N_STEPS and ph[nxt] != ph[j] and k > nxt - J:
        u = (k - (nxt - J)) / J
        dh = ph[nxt] - ph[j]
        y = ph[j] + dh * ease_out(u) + (8 + 0.25 * abs(dh)) * 4 * u * (1 - u)
        air = True
    return y, air


# ------------------------------------------------------------------ frame
def stars(cv_np, t):
    rng = np.random.default_rng(7)
    xs, ys = rng.integers(0, LW, 60), rng.integers(0, BASE - HS, 60)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if (int(t * 3) + i) % 7:
            cv_np[y, x] = (200, 200, 255)


def hud_bottom(cv, k_paid, alpha=1.0):
    rows = [("ours", "TRACER"), ("s3", "2X STAGES"), ("full", "FULL RES")]
    for r, (key, nm) in enumerate(rows):
        y = 238 + r * 11
        put(cv, nm, 8, COL[key], 6, y, alpha=alpha)
        kp = clamp(k_paid[key] / N_STEPS) * N_STEPS
        j = int(np.floor(kp))
        val = CUM[key][j] + (CUM[key][min(N_STEPS, j + 1)] - CUM[key][j]) * (kp - j) if j < N_STEPS else CUM[key][-1]
        d = ImageDraw.Draw(cv)
        x0, x1 = 92, 92 + int(round(300 * val))
        d.rectangle((92, y, 392, y + 7), fill=(30, 30, 50, int(255 * alpha)))
        if x1 > x0:
            d.rectangle((x0, y, x1, y + 7), fill=tuple(COL[key]) + (int(255 * alpha),))
        put(cv, f"{val * 100:5.1f}%", 8, WHITE, 474, y, anchor="r", alpha=alpha)
    put(cv, "COMPUTE PAID", 8, GREY, 6, 228 - 8, alpha=0)  # (placeholder, kept invisible)


def frame(t):
    k = kclock(t)
    cvn = np.zeros((LH, LW, 3), np.uint8)
    cvn[:] = BG
    stars(cvn, t)

    zoom = ease(clamp((t - T_ZOOM[0]) / (T_ZOOM[1] - T_ZOOM[0])))
    sw = SW0 + (9 - SW0) * zoom
    hero_x_world = min(k, 50.0) * SW0
    cam_run = clamp(hero_x_world - 150, -40, N_STEPS * SW0 + GOAL_W + 10 - LW)
    cam = cam_run * (1 - zoom) + (-(LW - N_STEPS * 9) / 2) * zoom
    k_paid = {key: clamp(k - LAG[key], 0, 50.0) if t > T_RUN else 0.0 for key in SCHED}
    draw_level(cvn, t, sw, cam, k_paid, k)

    # goal: a framed picture door at the end of the level
    gx = int(round(N_STEPS * sw - cam)) + 10
    if zoom < 1 and gx < LW:
        gy0, gh = BASE - HS - 2, HS + 2
        a = 1 - zoom
        gimg = final(IDX, 48)
        fr = np.zeros((gh, 52, 3), np.uint8)
        fr[:] = (120, 80, 20)
        fr[2:-2, 2:-2] = (40, 25, 5)
        pic = np.asarray(Image.fromarray(gimg).resize((48, 48), Image.NEAREST))
        fr[gh - 50:gh - 2, 2:50] = pic
        xa, xb = max(0, gx), min(LW, gx + 52)
        if xb > xa:
            cvn[gy0:gy0 + gh, xa:xb] = (cvn[gy0:gy0 + gh, xa:xb] * (1 - a) + fr[:, xa - gx:xb - gx] * a).astype(np.uint8)

    cv = Image.fromarray(cvn).convert("RGBA")
    d = ImageDraw.Draw(cv)

    # runners
    if t < T_ZOOM[0] + 0.2:
        walk = int(t * 8) % 2
        sa = 1.0 if t < T_ZOOM[0] else 1 - (t - T_ZOOM[0]) / 0.2
        for key, rows, rows_b in (("full", BRUTE, BRUTE_B), ("s3", RIVAL, RIVAL_B), ("ours", HERO, HERO_B)):
            lag = LAG[key]
            kk = min(k, 50.0) - lag
            if key == "ours" and k >= 50:
                kk = 50.0 + (t - T_GOAL) * 1.6
            y, air = runner_pos(key, float(np.clip(kk, 0, 49.99)))
            sx = kk * SW0 - cam + SW0 * 0.5
            if key == "ours" and kk > 50:
                if t > T_CLEAR:
                    continue
                y = PH["ours"][-1] if kk < 50.4 else 0
            moving = T_RUN < t < T_GOAL + (0.5 if key == "ours" else 0)
            r = rows_b if (moving and walk and not air) else rows
            if t < T_RUN and key == "full":
                sx += 0
            draw_sprite(cv, r, sx, BASE - y, alpha=sa)


    # coins: each runner pays for every step it enters (coins per step ~ its per-step compute)
    if T_RUN < t < T_ZOOM[0]:
        for key in ("full", "s3", "ours"):
            sched = SCHED[key]
            for j in range(N_STEPS):
                tj = t_of_k(j + LAG[key])
                if not (tj <= t < tj + 0.5):
                    continue
                u = (t - tj) / 0.5
                nc = max(1, int(round(float(cost(sched[j])) * 6)))
                y0 = BASE - PH[key][j] - 14
                for c in range(nc):
                    ang = (c - (nc - 1) / 2) * 0.35
                    cx = (j + 0.5) * SW0 - cam + np.sin(ang) * 40 * u
                    cy = y0 - 46 * u + 60 * u * u * 0.5 - c * 2
                    al = int(255 * (1 - u))
                    if cy < 50 or (cx > 380 and cy < 92):
                        continue                          # keep coins off the HUD and the inset
                    d.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 220, 60, al), outline=(150, 90, 0, al))
    # labels near the action
    if T_RUN + 0.2 < t < 7.4:
        a = clamp((t - T_RUN - 0.2) / 0.2) * clamp((7.4 - t) / 0.3)
        put(cv, "NOISE", 8, (170, 180, 255), 300, 140, anchor="c", alpha=a)
        put(cv, "SIGNAL", 8, (255, 200, 140), 300, BASE - 14, anchor="c", alpha=a)
    # hop and leap pop-ups
    for (kk, o, n_) in [(j, OURS[IDX][j - 1], OURS[IDX][j]) for j in range(1, N_STEPS) if OURS[IDX][j] != OURS[IDX][j - 1]]:
        tk = t_of_k(kk - 0.3)
        if tk < t < tk + 0.6 and t < T_GOAL:
            u = (t - tk) / 0.6
            sx = kk * SW0 - cam
            y = BASE - PH["ours"][kk] - 22 - 10 * u
            put(cv, f"GROW {n_}" if kk == 20 else f"{n_}", 8, AMBER, sx, y, anchor="c", alpha=1 - u)
    for kk, lab in ((27, "X4 TOKENS!"), (36, "X4 TOKENS!")):
        tk = t_of_k(kk + LAG['s3'] - 1.1)
        if tk < t < tk + 1.1:
            u = (t - tk) / 1.1
            sx = kk * SW0 - cam + (60 if kk == 36 else 0)
            y = BASE - PH["s3"][kk] - 26 - 8 * u
            put(cv, lab, 8, CYAN, sx, max(48, y), anchor="c", alpha=min(1, 3 * (1 - u)))
            if kk == 27:
                put(cv, "ALL NOISE!", 8, RED, sx, max(66, y + 10), anchor="c", alpha=min(1, 3 * (1 - u)) * (u > 0.3))

    # top HUD
    if T_RUN <= t < T_CLEAR:
        put(cv, f"STEP {min(50, int(k) + 1):2d}/50", 8, WHITE, 6, 6)
        put(cv, "SPECTRAL TRACER", 8, AMBER, 6, 18)
        put(cv, "COINS = COMPUTE", 8, (255, 230, 120), 6, 30)
    if t < T_ZOOM[0] + 0.3:
        hud_bottom(cv, k_paid if t > T_RUN else {key: 0 for key in SCHED},
                   alpha=1 if t < T_ZOOM[0] else 1 - (t - T_ZOOM[0]) / 0.3)

    # inset label (low-res text), image is pasted at full res below
    ins_a = clamp((t - T_RUN + 0.3) / 0.3) * (1 - clamp((t - T_CLEAR) / 0.2))
    step = int(np.clip(np.floor(k), 0, 49))
    n = int(OURS[IDX][step])
    if ins_a > 0:
        d.rectangle((394, 4, 476, 86), outline=AMBER + (int(255 * ins_a),), width=2)
        put(cv, "TOKENS", 8, GREY, 388, 10, anchor="r", alpha=ins_a)
        put(cv, fmt((n // 2) ** 2), 8, AMBER, 388, 22, anchor="r", alpha=ins_a)
        put(cv, "OF 16,384", 8, GREY, 388, 34, anchor="r", alpha=ins_a)

    # title screen
    if t < T_GO + 0.3:
        a = 1 if t < T_GO else 1 - (t - T_GO) / 0.3
        put(cv, "SPECTRAL", 24, AMBER, LW // 2, 50, anchor="c", alpha=a)
        put(cv, "TRACER", 24, AMBER, LW // 2, 80, anchor="c", alpha=a)
        put(cv, "WORLD 1: THE CLIMBER", 8, WHITE, LW // 2, 104, anchor="c", alpha=a)
        if int(t * 2.5) % 2 == 0:
            put(cv, "PRESS START", 8, WHITE, LW // 2, 124, anchor="c", alpha=a)
        # name tags at the start
        put(cv, "YOU", 8, AMBER, 48, BASE - PH["ours"][0] - 40, anchor="c", alpha=a)
        put(cv, "FULL RES", 8, RED, 70, BASE - HS - 26, anchor="c", alpha=a)
        put(cv, "2X STAGES", 8, CYAN, 70, BASE - PH["s3"][0] - 60, anchor="c", alpha=a)
        d.line((36, BASE - PH["s3"][0] - 52, 36, BASE - 26), fill=CYAN + (int(255 * a),))
        d.line((48, BASE - PH["ours"][0] - 34, 48, BASE - 22), fill=AMBER + (int(255 * a),))
    if T_GO <= t < T_RUN + 0.4:
        lab = "READY?" if t < 2.6 else "GO!"
        u = (t - (T_GO if t < 2.6 else 2.6))
        put(cv, lab, 24 if lab == "GO!" else 16, WHITE, LW // 2, 110, anchor="c",
            scale=max(1, int(1 + 2 * (1 - clamp(u / 0.15)))), alpha=1 - clamp((t - T_RUN) / 0.4) if lab == "GO!" else 1)

    if T_CLEAR <= t < T_ZOOM[0] + 0.4:
        a = 1 - clamp((t - T_ZOOM[0]) / 0.4)
        sc = 1 if t > T_CLEAR + 0.12 else 2
        put(cv, "LEVEL CLEAR!", 16, AMBER, LW // 2, 40, anchor="c", alpha=a, scale=sc)

    # zoomed-out map legend
    if t >= T_ZOOM[1] - 0.2 and t < T_SCORE + 0.3:
        a = clamp((t - T_ZOOM[1] + 0.2) / 0.3) * (1 - clamp((t - T_SCORE) / 0.3))
        put(cv, "THE WHOLE LEVEL = COMPUTE PAID", 8, WHITE, LW // 2, 30, anchor="c", alpha=a)
        put(cv, "STEP 1", 8, GREY, 15, BASE + 8, alpha=a)
        put(cv, "STEP 50", 8, GREY, 465, BASE + 8, anchor="r", alpha=a)
        put(cv, "HATCHED = NOISE THE TRACER SKIPPED", 8, GREY, LW // 2, 44, anchor="c", alpha=a)

    # score screen
    if t >= T_SCORE:
        a = clamp((t - T_SCORE) / 0.25)
        ov = Image.new("RGBA", (LW, LH), (0, 0, 0, int(170 * a)))
        cv.alpha_composite(ov)
        d = ImageDraw.Draw(cv)
        d.rectangle((14, 14, 466, 256), fill=(12, 10, 30, int(240 * a)), outline=AMBER + (int(255 * a),), width=2)
        d.rectangle((17, 17, 463, 253), outline=(120, 80, 20, int(255 * a)), width=1)
        put(cv, "LEVEL CLEAR!", 16, AMBER, LW // 2, 32, anchor="c", alpha=a)
        d.rectangle((26, 56, 184, 214), outline=WHITE + (int(255 * a),), width=2)
        put(cv, "COMPUTE PAID", 8, GREY, 198, 60, alpha=a)
        put(cv, "(50 FULL-RES STEPS = 100%)", 8, (100, 100, 120), 198, 72, alpha=a, shadow=False)
        u = ease_out(clamp((t - T_BARS[0]) / (T_BARS[1] - T_BARS[0])))
        for r, (key, nm, v) in enumerate((("ours", "TRACER", C_OURS), ("s3", "2X STAGES", C_S3), ("full", "FULL RES", C_FULL))):
            y = 90 + r * 28
            put(cv, nm, 8, COL[key], 198, y, alpha=a)
            x1 = 198 + int(round(200 * v * u))
            d.rectangle((198, y + 11, 398, y + 19), fill=(30, 30, 50, int(255 * a)))
            if x1 > 198:
                d.rectangle((198, y + 11, x1, y + 19), fill=tuple(COL[key]) + (int(255 * a),))
            put(cv, f"{v * u * 100:.1f}%", 8, WHITE, 456, y + 11, anchor="r", alpha=a)
        if t >= T_LESS:
            put(cv, f"{RATIO:.0f}X LESS THAN 2X STAGES!", 8, WHITE if t < T_LESS + 0.1 else PURPLE, 198 + 129, 182, anchor="c")
        if t >= T_FAST:
            put(cv, f"{SPEEDUP:.1f}X FASTER", 16, WHITE if t < T_FAST + 0.1 else PURPLE, 198 + 129, 202, anchor="c")
            put(cv, "THAN FULL RES", 8, PURPLE, 198 + 129, 218, anchor="c")
        if t >= T_FAST + 0.35:
            put(cv, f"{T_OURS:.1f} S VS {T_FULL:.1f} S", 8, GREY, 198 + 129, 232, anchor="c")
        if t >= T_NAME:
            put(cv, "SPECTRAL TRACING", 8, AMBER, 105, 230, anchor="c", alpha=clamp((t - T_NAME) / 0.3))

    out = np.asarray(cv.convert("RGB"))
    big = np.repeat(np.repeat(out, S, 0), S, 1).copy()

    # full-res overlays: inset x0-hat on its real token grid, score image
    if ins_a > 0 and t < T_SCORE:
        px = 312
        im = token_mosaic(x0(IDX, step), n, px)
        x_, y_ = 396 * S + 4, 6 * S + 4
        big[y_:y_ + px, x_:x_ + px] = (big[y_:y_ + px, x_:x_ + px] * (1 - ins_a) + im * ins_a).astype(np.uint8)
    if t >= T_SCORE:
        a = clamp((t - T_SCORE) / 0.25)
        px = 152 * S - 8
        im = final(IDX, px)
        x_, y_ = 28 * S + 4, 58 * S + 4
        big[y_:y_ + px, x_:x_ + px] = (big[y_:y_ + px, x_:x_ + px] * (1 - a) + im * a).astype(np.uint8)
        if t >= T_NAME:
            put_big = None  # noqa: F841
    return big


@lru_cache(None)
def _k_table():
    ts = np.linspace(0, DUR, 4001)
    return ts, np.array([kclock(x) for x in ts])


def t_of_k(kk):
    ts, ks = _k_table()
    i = np.searchsorted(ks, kk)
    return float(ts[min(i, len(ts) - 1)])


# ------------------------------------------------------------------ audio
def sq(freq, dur, duty=0.5, vol=0.3, decay=None):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    ph = np.cumsum(freq(tt)) / SR if callable(freq) else freq * tt
    w = np.where((ph % 1) < duty, 1.0, -1.0)
    env = np.exp(-tt / decay) if decay else np.ones(n)
    env[:40] *= np.linspace(0, 1, 40)
    env[-80:] *= np.linspace(1, 0, 80)
    return w * env * vol


def tri(freq, dur, vol=0.35, decay=None):
    n = int(dur * SR)
    tt = np.arange(n) / SR
    w = 4 * np.abs(((freq * tt) % 1) - 0.5) - 1
    env = np.exp(-tt / decay) if decay else np.ones(n)
    env[-80:] *= np.linspace(1, 0, 80)
    return w * env * vol


def nz(dur, vol=0.3, decay=0.15, seed=0):
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    w = np.repeat(rng.uniform(-1, 1, n // 6 + 1), 6)[:n]
    return w * np.exp(-np.arange(n) / SR / decay) * vol


def build_audio(path):
    tr = Track(DUR)
    # title jingle (original)
    for i, nm in enumerate(["E5", "G5", "C6", "B5", "G5", "E6"]):
        tr.add(sq(note(nm), 0.14, duty=0.25, vol=0.16, decay=0.2), 0.15 + i * 0.16)
    tr.add(sq(note("C6"), 0.6, duty=0.25, vol=0.12, decay=0.35), 1.15)
    # READY / GO
    tr.add(sq(note("C5"), 0.12, vol=0.18), 2.25)
    tr.add(sq(note("C6"), 0.3, vol=0.2, decay=0.15), 2.6)
    # run music: bass + lead loop, 150 bpm eighths, original
    bass = ["C3", "C3", "G2", "C3", "A2", "A2", "E2", "A2", "F2", "F2", "C3", "F2", "G2", "G2", "D3", "G2"]
    lead = ["E5", "G5", "C6", "G5", "E5", "A5", "C6", "A5", "F5", "A5", "C6", "A5", "G5", "B5", "D6", "B5"]
    e = 60 / 150 / 2
    tt, i = T_RUN, 0
    while tt < T_GOAL:
        tr.add(tri(note(bass[i % 16]), e * 0.9, vol=0.32, decay=0.25), tt)
        if i % 2 == 0 or i % 16 > 7:
            tr.add(sq(note(lead[i % 16]), e * 0.8, duty=0.25, vol=0.07, decay=0.12), tt)
        if i % 4 == 2:
            tr.add(nz(0.05, 0.12, 0.03, i), tt)
        tt += e
        i += 1
    # per-step pay sounds: ours = light coin, full res = heavy thud, 2x stages = mid
    prev = 0
    for f_ in np.arange(T_RUN, T_GOAL, 1 / 120):
        kk = int(kclock(f_))
        if kk > prev and kk <= 50:
            j = kk - 1
            tr.add(sq(note("B5"), 0.04, duty=0.25, vol=0.05 + 0.08 * float(cost(OURS[IDX][j]))), f_)
            tr.add(sq(note("A2"), 0.05, duty=0.5, vol=0.05), f_ + 0.01, pan=0.5)
            if SPEED3[j] > 64:
                tr.add(sq(note("E3"), 0.04, duty=0.5, vol=0.04 * float(cost(SPEED3[j])) / 0.2 + 0.01), f_ + 0.02, pan=-0.5)
            prev = kk
    # hero hops
    for j in range(1, N_STEPS):
        if OURS[IDX][j] != OURS[IDX][j - 1]:
            t0 = t_of_k(j - 0.55)
            tr.add(sq(lambda x: 500 + 2600 * x, 0.12, duty=0.25, vol=0.13), t0)
    # rival leaps
    for j in (27, 36):
        t0 = t_of_k(j - 0.45 - 1.1)
        tr.add(sq(lambda x: 180 + 900 * x, 0.45, duty=0.5, vol=0.16), t0)
        tr.add(nz(0.35, 0.2, 0.15, j), t0 + 0.4)
        tr.add(sq(lambda x: 220 * np.exp(-x * 5), 0.4, vol=0.14), t0 + 0.42)
    # goal fanfare
    for i, nm in enumerate(["C5", "E5", "G5", "C6", "E6", "G6"]):
        tr.add(sq(note(nm), 0.08, duty=0.25, vol=0.16), T_GOAL + i * 0.07)
    for nm in ("C5", "E5", "G5", "C6"):
        tr.add(sq(note(nm), 0.9, vol=0.08, decay=0.5), T_CLEAR)
    # zoom whoosh
    tr.add(nz(0.9, 0.12, 0.5, 9) * np.linspace(0, 1, int(0.9 * SR)), T_ZOOM[0])
    # score bars: ticks
    for i in range(18):
        tr.add(sq(note("C6") * 2 ** (i / 18), 0.03, duty=0.125, vol=0.08), T_BARS[0] + i * 0.05)
    for t0, big_ in ((T_LESS, False), (T_FAST, True)):
        tr.add(nz(0.5, 0.25 if big_ else 0.15, 0.15, int(t0 * 10)), t0)
        arp = ["C5", "E5", "G5", "C6", "E6", "G6"] + (["C7"] if big_ else [])
        for i, nm in enumerate(arp):
            tr.add(sq(note(nm), 0.06, duty=0.25, vol=0.16), t0 + 0.03 + i * 0.045)
        tr.add(sq(note("C7" if big_ else "G6"), 0.5, duty=0.25, vol=0.12, decay=0.2), t0 + 0.03 + len(arp) * 0.045)
    for i, nm in enumerate(["G5", "C6", "E6", "G6", "C7"]):
        tr.add(sq(note(nm), 0.2 if i < 4 else 0.9, duty=0.5, vol=0.1, decay=0.4), T_NAME + i * 0.13)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
