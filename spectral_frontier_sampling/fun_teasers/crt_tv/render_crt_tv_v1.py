"""Spectral Tracing fun teaser #10, CRT TV, v1 (2026-12-06). numpy + PIL + cv2 frames -> ffmpeg, synthesized sound.

A 1970s living room with two wood-panel CRT sets. Both show the climber (prompt 14), same prompt and seed, with the
REAL decoded noisy states x_t of each run. Scan lines = latent rows: the left set (FULL RES) always draws 256 lines,
the right set (SPECTRAL TRACING) draws OURS[14][step] lines, and its LINES dial clicks 64 -> 74 -> ... -> 256 at the
real growth steps. Steps advance on the measured wall clocks (common.step_times), shown at 1.25x real time.

  0.0-1.6   poster: both sets on snow, banner "Spectral Tracing / Same prompt. Same seed. Who tunes in first?"
  1.6-12.2  the race (clock 1.25x real time). Ours done at 13.2 s real (video 12.2 s); full res is at step 9 of 50.
 12.2-16.3  our set shows the final image, starburst "5.3x faster", "13.2 s vs 70.5 s"; full res keeps running on snow
 16.3-20.0  end banner "Spectral Tracing / more lines only when the picture has them"

Numbers (common.py): 13.2 s / 70.5 s / 5.3x (PROMPTS[14]); tokens (n/2)^2 of 16,384; compute used = cumulative FLOP-model
cost / 50 full-res steps (ours ends at 17.2%); POWER gauge = per-step cost(n).
Usage: python render_crt_tv_v1.py l|h  |  python render_crt_tv_v1.py still t1 t2 ...
"""
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import (FULL, OURS, PROMPTS, SR, SIGMA, Track, back_out, clamp, cli, cost, ease, ease_out, final, fmt,  # noqa
                    font, growth_steps, note, paste, step_times, tokens, xt)

NAME = "ST_crt_tv_v1"
W, H = 1920, 1080
DUR = 20.0
IDX = 14
T0 = 1.6                 # race start (video s)
RATE = 1.25              # race clock = 1.25x real time
P = PROMPTS[IDX]
E_OURS = np.cumsum(step_times(IDX))            # end of each step (real s), sums to 13.24
E_FULL = np.cumsum(step_times(IDX, FULL))      # 1.41 s per step, sums to 70.5
C_OURS = np.cumsum(cost(OURS[IDX])) / 50       # compute used after each step (of a full-res run)
C_FULL = np.cumsum(cost(FULL)) / 50
T_DONE = T0 + E_OURS[-1] / RATE                 # 12.19
T_STAR = T_DONE + 0.45
T_END = 16.3
GROW = [(T0 + E_OURS[k - 1] / RATE, k, a, b) for k, a, b in growth_steps(IDX)]

# palette
AMBER = (255, 202, 40)
PURPLE = (224, 64, 251)
CREAM = (255, 240, 214)
ORANGE = (236, 120, 36)
MUSTARD = (214, 160, 40)
BROWN = (96, 52, 26)
RUST = (178, 74, 30)

# geometry
CAB_W, CAB_H, CAB_Y = 720, 610, 240
CAB_X = (120, 1080)                            # left = full res, right = ours
S = 500                                        # screen size (px)
SCR_DX, SCR_DY = 26, 34


def rng_img(seed, shape):
    return np.random.default_rng(seed).random(shape).astype(np.float32)


# ------------------------------------------------------------------ static background
def wood(h, w, base, seed, scale=1.0, vertical=True):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b = (xx, yy) if vertical else (yy, xx)
    warp = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), 25) * 60
    g = np.sin((a + warp) * 0.11 * scale + np.sin(b * 0.004) * 3) * 0.5 + 0.5
    fine = cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), 1.2)
    if vertical:
        fine = cv2.GaussianBlur(fine, (1, 41), 0)
    else:
        fine = cv2.GaussianBlur(fine, (41, 1), 0)
    v = 0.82 + 0.13 * g + 0.08 * fine
    return np.clip(np.array(base, np.float32)[None, None] * v[..., None], 0, 255)


def build_background():
    bg = np.zeros((H, W, 3), np.float32)
    floor_y = 905
    # wall: vertical wood panelling with grooves
    wall = wood(floor_y, W, (150, 98, 58), 1)
    for x in range(0, W, 128):
        wall[:, x:x + 4] *= 0.45
        wall[:, x + 4:x + 6] *= 1.12
    bg[:floor_y] = wall
    # 70s stripes (brown / rust / orange / mustard) behind the sets, at mid height
    for k, c in enumerate([BROWN, RUST, ORANGE, MUSTARD]):
        y = 168 + k * 20
        bg[y:y + 20] = bg[y:y + 20] * 0.25 + np.array(c, np.float32) * 0.75
    # baseboard
    bg[floor_y - 22:floor_y] = np.array((70, 40, 22), np.float32)
    # shag carpet
    r = np.random.default_rng(3)
    shag = r.random((H - floor_y, W)).astype(np.float32)
    shag = cv2.GaussianBlur(shag, (0, 0), 0.8)
    carpet = np.array((176, 92, 34), np.float32)[None, None] * (0.6 + 0.6 * shag[..., None])
    bg[floor_y:] = carpet
    # lamp glow (warm, centre top) and room vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xx - 960) / 520) ** 2 + ((yy - 330) / 360) ** 2))
    bg *= (0.55 + 0.75 * glow)[..., None]
    bg += (np.array((255, 170, 80), np.float32) * 0.18)[None, None] * glow[..., None]
    vig = 1 - 0.55 * (((xx - 960) / 1100) ** 2 + ((yy - 520) / 760) ** 2)
    bg *= np.clip(vig, 0.25, 1)[..., None]
    img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    # floor lamp in the gap between the sets
    cx = 960
    d.rectangle([cx - 4, 380, cx + 4, 900], fill=(60, 44, 30))
    d.ellipse([cx - 70, 888, cx + 70, 912], fill=(40, 28, 18))
    d.polygon([(cx - 60, 268), (cx + 60, 268), (cx + 105, 385), (cx - 105, 385)], fill=(238, 196, 120))
    d.polygon([(cx - 60, 268), (cx + 60, 268), (cx + 105, 385), (cx - 105, 385)], outline=(170, 110, 50))
    for k in range(6):
        y = 280 + k * 18
        d.line([(cx - 64 - k * 7, y), (cx + 64 + k * 7, y)], fill=(210, 160, 90, 90), width=2)
    # sets
    for i, x in enumerate(CAB_X):
        draw_cabinet(img, d, x, i)
    out = np.asarray(img).astype(np.float32)
    # shadows of the sets on the carpet
    sh = np.zeros((H, W), np.float32)
    for x in CAB_X:
        cv2.ellipse(sh, (x + CAB_W // 2, 912), (CAB_W // 2 + 30, 26), 0, 0, 360, 1, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 14)
    out *= (1 - 0.55 * sh)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_cabinet(img, d, x, i):
    y = CAB_Y
    cab = wood(CAB_H, CAB_W, (122, 68, 34), 10 + i, scale=0.8, vertical=False)
    # bevel: light top-left, dark bottom-right
    cab[:6] *= 1.25
    cab[:, :6] *= 1.15
    cab[-8:] *= 0.55
    cab[:, -8:] *= 0.6
    m = Image.new("L", (CAB_W, CAB_H), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, CAB_W - 1, CAB_H - 1], 26, fill=255)
    img.paste(Image.fromarray(np.clip(cab, 0, 255).astype(np.uint8)), (x, y), m)
    # legs
    for lx in (x + 70, x + CAB_W - 90):
        d.polygon([(lx, y + CAB_H - 4), (lx + 20, y + CAB_H - 4), (lx + 26, 905), (lx + 10, 905)], fill=(58, 34, 18))
    # bezel around the screen
    sx, sy = x + SCR_DX, y + SCR_DY
    d.rounded_rectangle([sx - 18, sy - 18, sx + S + 18, sy + S + 18], 56, fill=(26, 22, 20))
    d.rounded_rectangle([sx - 18, sy - 18, sx + S + 18, sy + S + 18], 56, outline=(70, 60, 52), width=3)
    # control panel (brushed metal) right of the screen
    px0, px1 = x + SCR_DX + S + 30, x + CAB_W - 22
    d.rounded_rectangle([px0, y + 28, px1, y + CAB_H - 92], 14, fill=(62, 56, 50))
    d.rounded_rectangle([px0, y + 28, px1, y + CAB_H - 92], 14, outline=(150, 138, 120), width=2)
    pcx = (px0 + px1) // 2
    f = font("BarlowCondensed-SemiBold.ttf", 22)
    d.text((pcx, y + 46), "LINES", font=f, fill=(225, 214, 190), anchor="mt")
    d.text((pcx, y + 236), "POWER", font=f, fill=(225, 214, 190), anchor="mt")
    # dial tick ring (LINES): 64 .. 256 on a 270 deg arc
    dcx, dcy, R = pcx, y + 128, 54
    for v in range(64, 257, 16):
        a = dial_angle(v)
        r0 = R + (4 if v % 64 else 0)
        d.line([(dcx + r0 * math.cos(a), dcy + r0 * math.sin(a)), (dcx + (R + 10) * math.cos(a),
                dcy + (R + 10) * math.sin(a))], fill=(230, 220, 200), width=2 if v % 64 else 3)
    fs = font("BarlowCondensed-SemiBold.ttf", 16)
    for v in (64, 128, 192, 256):
        a = dial_angle(v)
        d.text((dcx + (R + 22) * math.cos(a), dcy + (R + 22) * math.sin(a)), str(v), font=fs, fill=(230, 220, 200),
               anchor="mm")
    # POWER gauge face
    gx0, gy0, gx1, gy1 = px0 + 14, y + 256, px1 - 14, y + 350
    d.rounded_rectangle([gx0, gy0, gx1, gy1], 8, fill=(238, 228, 200))
    gcx, gcy = (gx0 + gx1) // 2, gy1 - 10
    for k in range(11):
        a = math.pi * (1 + k / 10)
        c = (200, 40, 30) if k >= 8 else (40, 36, 30)
        d.line([(gcx + 62 * math.cos(a), gcy + 62 * math.sin(a)), (gcx + 72 * math.cos(a), gcy + 72 * math.sin(a))],
               fill=c, width=2)
    d.arc([gcx - 72, gcy - 72, gcx + 72, gcy + 72], 324, 360, fill=(200, 40, 30), width=4)
    # speaker grille
    for k in range(9):
        yy = y + 378 + k * 13
        d.line([(px0 + 16, yy), (px1 - 16, yy)], fill=(30, 26, 24), width=6)
    # nameplate under the screen (chrome)
    label = "FULL RES" if i == 0 else "SPECTRAL TRACING"
    fn = font("BarlowCondensed-ExtraBoldItalic.ttf", 40)
    tw = d.textlength(label, font=fn)
    nx = x + SCR_DX + S // 2
    d.rounded_rectangle([nx - tw / 2 - 22, y + CAB_H - 64, nx + tw / 2 + 22, y + CAB_H - 18], 10, fill=(196, 196, 200))
    d.rounded_rectangle([nx - tw / 2 - 22, y + CAB_H - 64, nx + tw / 2 + 22, y + CAB_H - 18], 10,
                        outline=(240, 240, 245), width=2)
    d.text((nx, y + CAB_H - 41), label, font=fn, fill=(30, 30, 40) if i == 0 else (120, 60, 0), anchor="mm")


def dial_angle(v):
    return math.radians(135 + 270 * (v - 64) / 192)


# ------------------------------------------------------------------ CRT optics (precomputed)
def build_crt():
    u, v = np.meshgrid(np.linspace(-1, 1, S, dtype=np.float32), np.linspace(-1, 1, S, dtype=np.float32))
    r2 = u * u + v * v
    k = 0.075
    mx = ((u * (1 + k * r2)) + 1) * 0.5 * (S - 1)
    my = ((v * (1 + k * r2)) + 1) * 0.5 * (S - 1)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([3, 3, S - 4, S - 4], 54, fill=255)
    mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
    vig = np.clip(1.08 - 0.42 * r2 ** 1.4, 0, 1) * mask
    # glass: soft diagonal sheen + lamp reflection
    sheen = np.clip(1 - np.abs((u + v * 0.6) + 0.65) * 2.2, 0, 1) ** 2 * 0.07
    refl = np.exp(-(((u - 0.45) / 0.22) ** 2 + ((v + 0.62) / 0.12) ** 2)) * 0.16
    gl = (sheen + refl) * mask
    return mx, my, vig, gl


MX, MY, VIG, GLASS = build_crt()


def scanlines(img_nn, n):
    """n x n x 3 latent-resolution image -> S x S CRT raster with n scan lines (each line a beam band)."""
    rows = cv2.resize(img_nn.astype(np.float32), (S, n), interpolation=cv2.INTER_LINEAR)
    y = (np.arange(S) + 0.5) * n / S
    ri = np.clip(np.floor(y).astype(int), 0, n - 1)
    fr = y - np.floor(y)
    prof = 1 - 0.62 * (2 * np.abs(fr - 0.5)) ** 2.2 if n < 200 else 1 - 0.3 * (2 * np.abs(fr - 0.5)) ** 2
    out = rows[ri] * prof[:, None, None]
    return out


def crt(raster, t, seed, glitch=0.0):
    """raster S x S float (0..255) -> curved, glowing screen uint8."""
    r = raster
    if glitch > 0:
        yy = np.arange(S, dtype=np.float32)
        glitch = float(glitch)
        shift = (glitch * 18 * np.sin(yy * 0.03 + t * 90) + glitch * 4 * np.sin(yy * 0.11 + t * 40)).astype(np.float32)
        mx = (MX + shift[:, None]).astype(np.float32)
        my = (MY + glitch * 28).astype(np.float32)
        r = r * (1 + 0.35 * glitch)
    else:
        mx, my = MX, MY
    roll = (t * 0.33 + seed * 0.37) % 1.3 - 0.15
    yy = np.linspace(0, 1, S, dtype=np.float32)
    bar = 1 + 0.06 * np.exp(-((yy - roll) / 0.06) ** 2)
    r = r * bar[:, None, None]
    grain = (np.random.default_rng(int(t * 60) * 7 + seed).standard_normal((S // 2, S // 2)).astype(np.float32))
    grain = cv2.resize(grain, (S, S), interpolation=cv2.INTER_NEAREST)
    r = r + grain[..., None] * 6
    out = cv2.remap(np.clip(r, 0, 255).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)
    glow = cv2.GaussianBlur(out, (0, 0), 7)
    out = out * 0.9 + glow * 0.32
    out = out * VIG[..., None] + (GLASS * 255)[..., None] + np.array((6, 9, 8), np.float32) * VIG[..., None]
    return np.clip(np.nan_to_num(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ data (built once, workers inherit by fork)
def nn(img, n):
    return cv2.resize(img.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)


print("loading x_t frames ...", flush=True)
OURS_NN = [nn(xt(k, "cont_mode"), int(OURS[IDX][k])) for k in range(50)]
N_FULL_SHOWN = int(np.searchsorted(E_FULL, (DUR - T0) * RATE)) + 2
FULL_NN = [nn(xt(k, "fullres"), 256) for k in range(min(50, N_FULL_SHOWN))]
FINAL_NN = nn(final(IDX, 1024), 256)
BG = build_background()
print("ready", flush=True)


def state(E, t):
    """real time t -> (k completed steps, fraction of the current step)."""
    k = int(np.searchsorted(E, t, side="right"))
    if k >= len(E):
        return len(E), 0.0
    t0 = E[k - 1] if k else 0.0
    return k, (t - t0) / (E[k] - t0)


def screen_image(frames, sched, E, treal, final_img=None):
    k, fr = state(E, treal)
    if k >= 50:
        return final_img, 256, 50
    n = int(sched[k])
    a = frames[k]
    if k + 1 < len(frames) and int(sched[k + 1]) == n:
        w = ease((fr - 0.55) / 0.45)
        if w > 0:
            a = a * (1 - w) + frames[k + 1] * w
    return a, n, k


# ------------------------------------------------------------------ frame
def frame(t):
    img = BG.copy()
    treal = max(0.0, (t - T0) * RATE)
    # current states
    fa, fn_, fk = screen_image(FULL_NN, FULL, E_FULL, treal)
    oa, on, ok = screen_image(OURS_NN, OURS[IDX], E_OURS, treal, FINAL_NN)
    # glitch after each growth (our set only)
    g = 0.0
    last = None
    for tg, k, a, b in GROW:
        if tg <= t < tg + 0.22:
            g = max(g, 1 - (t - tg) / 0.22)
        if tg <= t:
            last = (tg, a, b)
    if T_DONE <= t < T_DONE + 0.25:
        g = max(g, 0.6 * (1 - (t - T_DONE) / 0.25))
    for i, (a, n, seed, gl) in enumerate(((fa, fn_, 1, 0.0), (oa, on, 2, g))):
        scr = crt(scanlines(a, n), t, seed, gl)
        x = CAB_X[i] + SCR_DX
        paste(img, scr, x, CAB_Y + SCR_DY)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil, "RGBA")
    # dials, gauges, antennas
    for i in range(2):
        x = CAB_X[i]
        px0, px1 = x + SCR_DX + S + 30, x + CAB_W - 22
        pcx = (px0 + px1) // 2
        dcx, dcy = pcx, CAB_Y + 128
        if i == 0:
            v = 256
        else:
            v = OURS[IDX][min(ok, 49)] if ok < 50 else 256
            if last is not None and t - last[0] < 0.3:
                e = back_out((t - last[0]) / 0.3, 2.5)
                v = last[1] + (last[2] - last[1]) * e
        a = dial_angle(v)
        d.ellipse([dcx - 40, dcy - 40, dcx + 40, dcy + 40], fill=(28, 24, 22), outline=(120, 110, 96), width=3)
        for kk in range(16):                                   # knurled edge
            aa = a + kk * math.pi / 8
            d.line([(dcx + 33 * math.cos(aa), dcy + 33 * math.sin(aa)), (dcx + 39 * math.cos(aa),
                    dcy + 39 * math.sin(aa))], fill=(70, 64, 58), width=3)
        d.line([(dcx, dcy), (dcx + 34 * math.cos(a), dcy + 34 * math.sin(a))], fill=(255, 202, 40) if i else (230, 230, 230),
               width=6)
        nv = 256 if i == 0 else int(OURS[IDX][min(ok, 49)] if ok < 50 else 256)
        d.text((dcx, dcy + 66), f"{nv}", font=font("BarlowCondensed-Bold.ttf", 28),
               fill=AMBER if i else CREAM, anchor="mt")
        # POWER needle = per-step cost of the current grid (0..1 of a full-res step)
        gx0, gx1, gy1 = px0 + 14, px1 - 14, CAB_Y + 350
        gcx, gcy = (gx0 + gx1) // 2, gy1 - 10
        if i == 0:
            pw = 1.0 if treal < E_FULL[-1] else 0.0
        else:
            pw = float(cost(nv)) if ok < 50 else 0.0
        pw = pw + 0.01 * math.sin(t * 37 + i)
        aa = math.pi * (1 + clamp(pw, 0, 1.02))
        d.line([(gcx, gcy), (gcx + 64 * math.cos(aa), gcy + 64 * math.sin(aa))], fill=(180, 20, 20), width=3)
        d.ellipse([gcx - 6, gcy - 6, gcx + 6, gcy + 6], fill=(30, 30, 30))
        # antenna (rabbit ears); ours wiggles at each growth
        acx, acy = x + SCR_DX + S // 2, CAB_Y + 2
        wig = 0.0
        if i == 1 and last is not None:
            dt = t - last[0]
            wig = 0.13 * math.exp(-dt * 5) * math.sin(dt * 34)
        for sgn in (-1, 1):
            ang = math.radians(-90 + sgn * 27) + wig * sgn
            ex, ey = acx + 225 * math.cos(ang), acy - 12 + 225 * math.sin(ang)
            d.line([(acx + sgn * 8, acy - 14), (ex, ey)], fill=(190, 190, 196), width=4)
            d.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=(220, 220, 226))
        d.pieslice([acx - 46, acy - 40, acx + 46, acy + 40], 180, 360, fill=(36, 32, 30), outline=(90, 84, 76), width=2)
    # wall clock (top centre)
    cx, cy = 960, 92
    d.rounded_rectangle([cx - 200, cy - 58, cx + 250, cy + 58], 16, fill=(44, 26, 14), outline=(150, 98, 50), width=4)
    tr = min(treal, (DUR - T0) * RATE)
    s = f"{tr:.1f}"
    fdig = font("BarlowCondensed-Bold.ttf", 70)
    widths = [40 if ch != "." else 18 for ch in s]
    xx = cx + 10 - (sum(widths) + 6 * (len(s) - 1))
    for ch, wch in zip(s, widths):
        if ch != ".":
            d.rounded_rectangle([xx, cy - 44, xx + wch, cy + 40], 6, fill=(22, 18, 16))
            d.line([(xx, cy - 2), (xx + wch, cy - 2)], fill=(60, 50, 44), width=2)
        d.text((xx + wch / 2, cy - 2), ch, font=fdig, fill=CREAM, anchor="mm")
        xx += wch + 6
    d.text((cx + 18, cy - 14), "s", font=font("BarlowCondensed-Bold.ttf", 44), fill=CREAM, anchor="lm")
    d.text((cx + 62, cy - 20), "elapsed", font=font("BarlowCondensed-SemiBold.ttf", 26), fill=(230, 200, 160), anchor="lm")
    d.text((cx + 62, cy + 14), "clock 1.25× real time", font=font("BarlowCondensed-SemiBold.ttf", 22),
           fill=(200, 160, 120), anchor="lm")
    # readouts on the carpet
    fr1 = font("IBMPlexMono-Bold.ttf", 24)
    for i in range(2):
        x = CAB_X[i]
        bx0, bx1, by0, by1 = x + 20, x + CAB_W - 20, 936, 1050
        d.rounded_rectangle([bx0, by0, bx1, by1], 14, fill=(16, 12, 10, 225), outline=(90, 70, 50), width=2)
        col = CREAM if i == 0 else AMBER
        if i == 0:
            k, n = fk, 256
            cu = C_FULL[k - 1] if k else 0.0
            l1 = f"step {min(k + 1, 50):2d}/50   256 lines"
        else:
            k, n = ok, int(OURS[IDX][min(ok, 49)])
            cu = C_OURS[k - 1] if k else 0.0
            l1 = f"step {min(k + 1, 50):2d}/50   {n} lines" if k < 50 else f"done in {P['t_ours']:.1f} s   256 lines"
        # fraction of the current step done for compute (smooth)
        kk, frc = state(E_FULL if i == 0 else E_OURS, treal)
        if kk < 50:
            cs = (C_FULL if i == 0 else C_OURS)
            prev = cs[kk - 1] if kk else 0.0
            cu = prev + (cs[kk] - prev) * frc
        d.text((bx0 + 22, by0 + 20), l1, font=fr1, fill=col)
        d.text((bx0 + 22, by0 + 56), f"{fmt(tokens(n))} of 16,384 tokens", font=fr1, fill=col)
        cw = font("IBMPlexMono-Bold.ttf", 24)
        d.text((bx1 - 22, by0 + 20), "compute used", font=font("IBMPlexMono-Regular.ttf", 20), fill=(200, 180, 150),
               anchor="ra")
        d.text((bx1 - 22, by0 + 50), f"{100 * cu:4.1f}%", font=font("IBMPlexMono-Bold.ttf", 38), fill=col, anchor="ra")
        del cw
    # starburst sticker on our set after it finishes
    if t >= T_STAR:
        e = back_out((t - T_STAR) / 0.35, 2.0)
        star(pil, 1668, 132, 112 * e, t)
    if t >= T_STAR + 0.5:
        a = int(255 * clamp((t - T_STAR - 0.5) / 0.3))
        d = ImageDraw.Draw(pil, "RGBA")
        cx = CAB_X[1] + SCR_DX + S // 2
        y = CAB_Y + SCR_DY + S - 46
        msg = f"{P['t_ours']:.1f} s  vs  {P['t_full']:.1f} s"
        fm = font("BarlowCondensed-Bold.ttf", 40)
        tw = d.textlength(msg, font=fm)
        d.rounded_rectangle([cx - tw / 2 - 18, y - 26, cx + tw / 2 + 18, y + 26], 12, fill=(10, 8, 6, int(a * 0.8)))
        d.text((cx, y), msg, font=fm, fill=CREAM + (a,), anchor="mm")
        # full res: still snow
        cx0 = CAB_X[0] + SCR_DX + S // 2
        msg0 = "still snow ..."
        tw0 = d.textlength(msg0, font=fm)
        d.rounded_rectangle([cx0 - tw0 / 2 - 18, y - 26, cx0 + tw0 / 2 + 18, y + 26], 12, fill=(10, 8, 6, int(a * 0.8)))
        d.text((cx0, y), msg0, font=fm, fill=(255, 120, 110, a), anchor="mm")
    # banners: poster (0 .. 1.6 s) and end card
    if t < T0 + 0.35:
        out_e = ease((t - T0) / 0.35) if t > T0 else 0.0
        banner(pil, "Spectral Tracing", "Same prompt. Same seed. Who tunes in first?", 1 - out_e)
    if t >= T_END:
        banner(pil, "Spectral Tracing", "more lines only when the picture has them", ease_out((t - T_END) / 0.45))
    return np.asarray(pil)


def star(pil, cx, cy, r, t):
    if r < 2:
        return
    d = ImageDraw.Draw(pil, "RGBA")
    pts = []
    rot = math.sin(t * 2.0) * 0.06
    for k in range(32):
        rr = r if k % 2 == 0 else r * 0.78
        a = rot + k * math.pi / 16
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    sh = [(x + 6, y + 8) for x, y in pts]
    d.polygon(sh, fill=(0, 0, 0, 120))
    d.polygon(pts, fill=PURPLE, outline=(255, 255, 255))
    s = r / 120
    if s > 0.3:
        d.text((cx, cy - 16 * s), f"{P['speedup']:.1f}×", font=font("Baloo2.ttf", max(8, int(78 * s))), fill=(255, 255, 255),
               anchor="mm", stroke_width=max(1, int(3 * s)), stroke_fill=(90, 0, 110))
        d.text((cx, cy + 40 * s), "FASTER", font=font("BarlowCondensed-ExtraBoldItalic.ttf", max(8, int(36 * s))),
               fill=(255, 255, 255), anchor="mm")


def banner(pil, title, sub, a):
    """70s striped banner over the carpet. a = 0..1 slide-in."""
    if a <= 0:
        return
    h = 190
    y0 = int(H - h * ease_out(a))
    band = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(band)
    d.rectangle([0, 0, W, h], fill=(34, 18, 10, 255))
    for k, c in enumerate([MUSTARD, ORANGE, RUST, BROWN]):
        d.rectangle([0, k * 8, W, k * 8 + 8], fill=c)
    ft = font("Baloo2.ttf", 92)
    try:
        ft.set_variation_by_name("ExtraBold")
    except Exception:
        pass
    d.text((W // 2 + 4, 92 + 4), title, font=ft, fill=(120, 40, 10), anchor="mm")
    d.text((W // 2, 92), title, font=ft, fill=AMBER, anchor="mm")
    d.text((W // 2, 156), sub, font=font("BarlowCondensed-SemiBold.ttf", 40), fill=CREAM, anchor="mm")
    pil.paste(band, (0, y0), band)


# ------------------------------------------------------------------ sound
def lowpass_tv(y, fc):
    """two-pole one-pole cascade with a time-varying cutoff fc (Hz per sample)."""
    a = 1 - np.exp(-2 * np.pi * fc / SR)
    out = np.empty_like(y)
    s1 = s2 = 0.0
    for i in range(len(y)):
        s1 += a[i] * (y[i] - s1)
        s2 += a[i] * (s1 - s2)
        out[i] = s2
    return out


def epiano(f, dur, vol):
    t = np.arange(int(dur * SR)) / SR
    idx = 1.6 * np.exp(-t / 0.35)
    y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t))
    y += 0.12 * np.sin(2 * np.pi * 14 * f * t) * np.exp(-t / 0.03)        # tine
    env = np.minimum(1, t / 0.004) * np.exp(-t / 1.4) * np.minimum(1, (dur - t) / 0.08)
    return vol * y * env


def build_audio(path):
    tr = Track(DUR)
    n = int(DUR * SR)
    tt = np.arange(n) / SR
    treal = np.maximum(0, (tt - T0) * RATE)
    # per-sample noise level of each set: sigma of its current step (1 = pure noise)
    sig = np.append(SIGMA, 0.0)
    ko = np.minimum(np.searchsorted(E_OURS, treal, side="right"), 50)
    kf = np.minimum(np.searchsorted(E_FULL, treal, side="right"), 50)
    so, sf = sig[ko], sig[kf]
    so = cv2.GaussianBlur(so.astype(np.float32)[None], (0, 0), 1200)[0] if False else so
    # hiss: bandpassed white noise, loud while a set is noisy
    r = np.random.default_rng(5)
    for pan, s_, seed in ((-0.8, sf, 1), (0.8, so, 2)):
        wn = np.random.default_rng(seed).standard_normal(n)
        hp = wn - np.convolve(wn, np.ones(6) / 6, "same")
        amp = 0.22 * np.clip(s_, 0, 1) ** 6
        amp = np.convolve(amp, np.ones(2400) / 2400, "same")
        tr.add(hp * amp, 0, pan)
    del r
    # e-piano theme (Fmaj7 Em7 Dm7 Cmaj7, 2 s per chord), low-passed by our grid's lines (64 -> 256 lines)
    chords = [["F3", "A3", "C4", "E4"], ["E3", "G3", "B3", "D4"], ["D3", "F3", "A3", "C4"], ["C3", "E3", "G3", "B3"]]
    mel = ["A4", "G4", "E4", "C5", "B4", "G4", "A4", "E4", "F4", "D4", "E4", "C4", "G4", "B4", "E5", "D5"]
    theme = np.zeros(n + SR)
    t, j = 0.6, 0
    while t < DUR - 0.3:
        ch = chords[(j // 2) % 4]
        for m in ch:
            y = epiano(note(m), 2.0, 0.12)
            i = int(t * SR)
            theme[i:i + len(y)] += y[:len(theme) - i]
        for q in range(2):
            mm = mel[(2 * j + q) % len(mel)]
            y = epiano(note(mm), 1.0, 0.10)
            i = int((t + q * 0.5 + 0.25) * SR)
            theme[i:i + len(y)] += y[:len(theme) - i]
        t += 1.0
        j += 1
    theme = theme[:n]
    lines_o = np.append(OURS[IDX], 256)[ko]
    fc_o = 220 * (lines_o / 64.0) ** 2.6                      # 64 lines -> 220 Hz, 256 -> 8.4 kHz
    fc_o = np.convolve(fc_o, np.ones(1200) / 1200, "same")
    sig_o = np.clip(1 - so, 0, 1) ** 0.7
    sig_o = np.convolve(sig_o, np.ones(2400) / 2400, "same")
    ours_mix = lowpass_tv(theme, fc_o) * (0.15 + 0.85 * sig_o)
    tr.add(ours_mix * 1.6, 0, 0.55)
    sig_f = np.clip(1 - sf, 0, 1) ** 0.7
    full_mix = lowpass_tv(theme, np.full(n, 8400.0)) * sig_f * 0.6
    tr.add(full_mix, 0, -0.55)
    # end card: our tune moves to the centre a bit louder
    # clunk at each growth (our set, right)
    for tg, k, a, b in GROW:
        ln = int(0.25 * SR)
        tc = np.arange(ln) / SR
        thump = np.sin(2 * np.pi * (70 + 60 * np.exp(-tc / 0.02)) * tc) * np.exp(-tc / 0.06) * 0.55
        click = np.random.default_rng(k).standard_normal(ln) * np.exp(-tc / 0.004) * 0.35
        tr.add(thump + click, tg, 0.6)
    # done: a soft bell chord; poster: CRT power hum
    for m in ("C5", "E5", "G5", "C6"):
        tr.add(epiano(note(m), 2.5, 0.18), T_DONE + 0.02, 0.4)
    hum = 0.03 * np.sin(2 * np.pi * 60 * tt) * (tt < T0 + 0.5)
    tr.add(hum, 0, 0)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
