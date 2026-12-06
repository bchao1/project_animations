"""Spectral Tracing fun teaser #3, TV weather broadcast, v1 (2026-12-06). numpy + PIL + cv2 frames -> ffmpeg, synth audio.

  0.0-0.4   poster: studio, map frame, legend, ticker (first steps already on the map)
  0.4-9.4   the climber's spectrogram (log10 SNR per step and ring, lsnr(14)) is revealed step by step as a
            temperature map: cold blue = noise, warm red = signal. The spectral frontier (frontier(14)) is a warm front
            with red semicircles; the amber line is our grid edge (OURS[14]/2, 11 small growths); the white dashed line
            is SPEED-3's fixed 2x stages (SPEED3/2). The zone the 2x line covers above ours is hatched "forecast: noise".
            Live cam inset: x0-hat of the climber on its token grid, "N of 16,384 tokens".
  9.4-12.0  tags get compute shares (17.2% vs 34.7%, FLOP model); lower third: 13.2 s vs 70.5 s, 5.3x faster.
 12.0-12.6  wipe
 12.6-18.0  "7-image forecast": 7 cards (sorted by measured speedup), icon by speedup class, first growth step,
            our schedule as a mini chart; then each card's measured speedup pops (purple).
 18.0-20.0  end card: "Spectral Tracing · every image gets its own forecast".
Y axis of the map: half linear ring, half compute-scaled (yfrac with c = 0.5), so area hints at compute.
Usage: python render_weather_v1.py l|h | still t ...
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

from common import (AX_F, AX_Y, DATA, N_STEPS, OURS, PROMPTS, SHORT, SPEED3, IDS, Track, back_out, clamp,  # noqa: E402
                    compute_frac, ease, ease_out, fmt, font, frontier, lsnr, note, paste, tokens, token_mosaic, x0,
                    final, cli, LD, SR, growth_steps)

NAME = "ST_weather_v1"
W, H = 1920, 1080
DUR = 20.0
RUN = 14

# ------------------------------------------------------------------ palette and fonts
AMBER = (255, 202, 40)
PURPLE = (224, 64, 251)
WHITE = (255, 255, 255)
RED = (230, 45, 45)
NAVY = (10, 22, 48)
CYAN = (90, 200, 255)
GREY = (170, 180, 195)
FB = "BarlowCondensed-Bold.ttf"
FBI = "BarlowCondensed-ExtraBoldItalic.ttf"
FS = "BarlowCondensed-SemiBold.ttf"
FT = "TitilliumWeb-Black.ttf"

# ------------------------------------------------------------------ timeline
T_REV0, T_REV1 = 0.4, 9.4
T_NUM = 9.6
T_WIPE = 12.0
T_CARDS = 12.6
T_POP = 15.1
T_END = 18.0

# map geometry
MX, MY, MW, MH = 70, 168, 1250, 640
C_MIX = 0.5
LUT = np.load(os.path.join(DATA, "rdbu_r_lut.npy"))


def yfrac(f):
    f = np.asarray(f, float)
    return (1 - C_MIX) * f / 128 + C_MIX * np.interp(f, AX_F, AX_Y)


def Y(f):
    return MY + MH * (1 - yfrac(f))


def X(k):
    """x of the centre of step column k (0..49)."""
    return MX + (np.asarray(k, float) + 0.5) * MW / N_STEPS


def snr_rgb(v):
    v = np.clip(np.asarray(v, float), -4, 2)
    t = np.where(v < LD, 0.5 * (v + 4) / (LD + 4), 0.5 + 0.5 * (v - LD) / (2 - LD))
    return (LUT[np.clip(np.round(t * 255), 0, 255).astype(int)] * 255).astype(np.uint8)


# step progress k(t): slower through the growth phase
KNOTS_T = [T_REV0, 2.4, 4.8, 8.6, T_REV1]
KNOTS_K = [0.0, 19.0, 34.0, 47.0, 50.0]


def kprog(t):
    return float(np.interp(t, KNOTS_T, KNOTS_K))


def t_of_k(k):
    return float(np.interp(k, KNOTS_K, KNOTS_T))


# ------------------------------------------------------------------ static assets (built once, shared by fork)
def build_map():
    L = lsnr(RUN)
    fgrid = np.linspace(0, 128, 8193)
    frac = 1 - (np.arange(MH) + 0.5) / MH
    f = np.interp(frac, yfrac(fgrid), fgrid)                        # ring per pixel row
    s = (np.arange(MW) + 0.5) / MW * N_STEPS - 0.5                  # step per pixel column
    S, F = np.meshgrid(np.clip(s, 0, 49), f)
    field = map_coordinates(np.clip(L, -4.5, 2.5), [S, F], order=1)
    field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), 2.0)
    rgb = snr_rgb(field).astype(np.float32)
    # glossy weather-map lighting: soft top light + slight saturation boost
    yy = np.linspace(0, 1, MH)[:, None, None]
    rgb = rgb * (1.05 - 0.12 * yy) + 18 * (1 - yy) ** 3
    # isobars
    iso = np.zeros((MH, MW), np.uint8)
    for lv in (-3.5, -3.0, -2.5, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        m = (field >= lv).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.polylines(iso, cs, False, 255, 1, cv2.LINE_AA)
    iso[:2, :] = 0
    iso[-2:, :] = 0
    iso[:, :2] = 0
    iso[:, -2:] = 0
    a = iso[..., None].astype(np.float32) / 255 * 0.35
    rgb = rgb * (1 - a) + 255 * a
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_bg():
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    top = np.array([16, 44, 92], np.float32)
    bot = np.array([4, 10, 26], np.float32)
    g = top * (1 - y[..., None]) + bot * y[..., None]
    # diagonal light streaks
    streak = (np.sin((x * 3.0 - y * 1.6) * math.pi * 2.0) * 0.5 + 0.5) ** 8
    g = g + streak[..., None] * np.array([20, 40, 70], np.float32) * 0.35
    vign = 1 - 0.45 * ((x - 0.5) ** 2 + (y - 0.45) ** 2)
    return np.clip(g * vign[..., None], 0, 255).astype(np.uint8)


CAM = 430
CAMX, CAMY = 1400, 228


def build_cams():
    out = []
    for k in range(N_STEPS):
        n = int(OURS[RUN][k])
        t = n // 2
        gap = 0.12 if t <= 64 else 0.0
        out.append(token_mosaic(x0(RUN, k), n, CAM, gap=gap, bg=(6, 12, 28)))
    return out


ORDER = sorted(IDS, key=lambda i: -PROMPTS[i]["speedup"])
CARD_W, CARD_GAP = 246, 17
CARD_X0 = (W - (7 * CARD_W + 6 * CARD_GAP)) // 2
CARD_Y0, CARD_H = 190, 690
THUMB = 214


def build_thumbs():
    return {i: final(i, THUMB) for i in IDS}


MAP = build_map()
BG = build_bg()
CAMS = build_cams()
THUMBS = build_thumbs()
FRONT = frontier(RUN)
OUR_H = OURS[RUN] / 2
SP3_H = SPEED3 / 2
GROWS = growth_steps(RUN)
rng = np.random.default_rng(3)
FLAKES = rng.uniform(0, 1, (160, 3))         # (step-frac, height-frac, phase)
NOISE_TEX = rng.normal(0, 1, (MH // 6 + 2, MW // 6 + 2)).astype(np.float32)


# ------------------------------------------------------------------ drawing helpers
def rrect(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def glass_panel(img, box, r=18, alpha=0.55, tint=(10, 26, 60)):
    x0_, y0_, x1, y1 = [int(v) for v in box]
    sub = img[y0_:y1, x0_:x1].astype(np.float32)
    m = Image.new("L", (x1 - x0_, y1 - y0_), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, x1 - x0_ - 1, y1 - y0_ - 1), r, fill=255)
    m = np.asarray(m, np.float32)[..., None] / 255 * alpha
    gy = np.linspace(1.25, 0.8, y1 - y0_)[:, None, None]
    tint_arr = np.array(tint, np.float32) * gy
    img[y0_:y1, x0_:x1] = np.clip(sub * (1 - m) + tint_arr * m, 0, 255).astype(np.uint8)


def sun_icon(d, cx, cy, r, t=0.0):
    for a in range(12):
        ang = a * math.pi / 6 + t * 0.6
        d.line([(cx + math.cos(ang) * r * 1.25, cy + math.sin(ang) * r * 1.25),
                (cx + math.cos(ang) * r * 1.7, cy + math.sin(ang) * r * 1.7)], fill=(255, 200, 40), width=max(2, int(r / 6)))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 205, 50), outline=(255, 240, 160), width=2)
    d.ellipse((cx - r * 0.55, cy - r * 0.7, cx - r * 0.05, cy - r * 0.3), fill=(255, 235, 140))


def cloud(d, cx, cy, s, fill=(235, 242, 250), outline=(150, 170, 200)):
    parts = [(-0.55, 0.1, 0.42), (-0.1, -0.2, 0.55), (0.45, 0.0, 0.45), (0.1, 0.22, 0.4), (-0.45, 0.28, 0.32),
             (0.55, 0.28, 0.32)]
    for dx, dy, rr in parts:
        d.ellipse((cx + (dx - rr) * s, cy + (dy - rr) * s, cx + (dx + rr) * s, cy + (dy + rr) * s), fill=outline)
    for dx, dy, rr in parts:
        rr2 = rr - 0.05
        d.ellipse((cx + (dx - rr2) * s, cy + (dy - rr2) * s, cx + (dx + rr2) * s, cy + (dy + rr2) * s), fill=fill)


def weather_icon(d, kind, cx, cy, t):
    if kind == "sun":
        sun_icon(d, cx, cy, 30, t)
    elif kind == "partly":
        sun_icon(d, cx + 18, cy - 14, 22, t)
        cloud(d, cx - 8, cy + 14, 44)
    elif kind == "rain":
        cloud(d, cx, cy - 8, 48, fill=(200, 210, 225), outline=(110, 125, 150))
        for j in range(5):
            ph = (t * 2.2 + j * 0.37) % 1
            x = cx - 36 + j * 18
            y = cy + 22 + ph * 26
            d.line([(x, y), (x - 5, y + 11)], fill=CYAN, width=3)
    else:  # storm
        cloud(d, cx, cy - 10, 50, fill=(130, 140, 160), outline=(70, 80, 100))
        fl = (int(t * 3) % 3) == 0
        col = (255, 240, 120) if fl else (255, 205, 50)
        d.polygon([(cx + 2, cy + 10), (cx - 16, cy + 40), (cx - 2, cy + 40), (cx - 12, cy + 66), (cx + 18, cy + 30),
                   (cx + 4, cy + 30), (cx + 14, cy + 10)], fill=col)
        for j in (0, 4):
            ph = (t * 2.2 + j * 0.37) % 1
            x = cx - 36 + j * 18
            y = cy + 22 + ph * 26
            d.line([(x, y), (x - 5, y + 11)], fill=CYAN, width=3)


def snowflake(d, x, y, r, col):
    for a in range(3):
        ang = a * math.pi / 3
        dx, dy = math.cos(ang) * r, math.sin(ang) * r
        d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=col, width=2)


def path_points(xs, ys):
    """dense polyline through (xs, ys) with Catmull-Rom smoothing."""
    pts = np.stack([xs, ys], 1).astype(float)
    if len(pts) < 2:
        return pts
    out = []
    P = np.vstack([pts[0], pts, pts[-1]])
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for s in np.linspace(0, 1, 8, endpoint=False):
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * s3))
    out.append(pts[-1])
    return np.array(out)


def warm_front(d, pts, col=RED, spacing=46, r=9, phase=0.0):
    if len(pts) < 2:
        return
    d.line([tuple(p) for p in pts], fill=col, width=6, joint="curve")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    s = (phase % 1) * spacing + spacing * 0.5
    while s < total - 4:
        i = int(np.searchsorted(cum, s) - 1)
        i = max(0, min(i, len(pts) - 2))
        u = (s - cum[i]) / max(seg[i], 1e-6)
        p = pts[i] + u * (pts[i + 1] - pts[i])
        tg = (pts[i + 1] - pts[i]) / max(seg[i], 1e-6)
        nrm = np.array([tg[1], -tg[0]])
        if nrm[1] > 0:
            nrm = -nrm                    # bumps point up, into the cold (noise) side
        poly = []
        for a in np.linspace(0, math.pi, 14):
            q = p + tg * math.cos(a) * r + nrm * math.sin(a) * r
            poly.append(tuple(q))
        d.polygon(poly, fill=col)
        s += spacing


def stair_pts(h, k_end):
    """staircase polyline of a per-step half-side h, revealed up to fractional step k_end."""
    pts = []
    dx = MW / N_STEPS
    kk = int(math.floor(k_end))
    for k in range(min(kk + 1, N_STEPS)):
        x0_ = MX + k * dx
        x1 = MX + min(k + 1, k_end) * dx if k == kk else MX + (k + 1) * dx
        y = float(Y(h[k]))
        if pts and abs(pts[-1][1] - y) > 0.1:
            pts.append((x0_, y))
        elif not pts:
            pts.append((x0_, y))
        pts.append((x1, y))
    return pts


def dashed(d, pts, col, width=4, dash=16, gap=10):
    pts = np.array(pts, float)
    if len(pts) < 2:
        return
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = 0.0
    while s < cum[-1]:
        e = min(s + dash, cum[-1])
        a = np.array([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])
        b = np.array([np.interp(e, cum, pts[:, 0]), np.interp(e, cum, pts[:, 1])])
        # include corners inside the dash
        mids = [pts[j] for j in range(len(pts)) if s < cum[j] < e]
        d.line([tuple(a)] + [tuple(m) for m in mids] + [tuple(b)], fill=col, width=width)
        s = e + gap


def pill(d, x, y, s, fnt, fg, bg, anchor="lm", pad=10, outline=None):
    bb = d.textbbox((0, 0), s, font=fnt)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if anchor == "lm":
        box = (x, y - h / 2 - pad * 0.8, x + w + 2 * pad, y + h / 2 + pad * 0.8)
    elif anchor == "rm":
        box = (x - w - 2 * pad, y - h / 2 - pad * 0.8, x, y + h / 2 + pad * 0.8)
    else:
        box = (x - w / 2 - pad, y - h / 2 - pad * 0.8, x + w / 2 + pad, y + h / 2 + pad * 0.8)
    d.rounded_rectangle(box, 8, fill=bg, outline=outline, width=2)
    d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), s, font=fnt, fill=fg, anchor="mm")
    return box


# ------------------------------------------------------------------ chrome (logo, ticker, clock)
TICKER = ("SPECTRAL TRACING  •  LOW FREQUENCIES CLEAR OUT OF THE NOISE FIRST, FINE DETAIL LAST  •  "
          "THE GRID GROWS IN SMALL STEPS RIGHT BEHIND EACH IMAGE'S FRONT  •  TOKENS ONLY WHERE DETAIL HAS EMERGED  "
          "•  NO TRAINING  •  ")


def draw_chrome(img, d, t, step_txt=None):
    # logo bug
    cx, cy = 92, 70
    for rr, a in ((40, 70), (32, 120), (24, 200)):
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(255, 202, 40, a), width=3)
    d.ellipse((cx - 16, cy - 16, cx + 16, cy + 16), fill=AMBER)
    d.text((150, 70), "ST", font=font(FT, 50), fill=WHITE, anchor="lm")
    d.text((222, 70), "WEATHER", font=font(FB, 50), fill=AMBER, anchor="lm")
    d.text((223, 104), "THE SPECTRAL FORECAST", font=font(FS, 20), fill=GREY, anchor="lm")
    # live + clock
    on = (int(t * 2) % 2) == 0
    sw = d.textlength(step_txt or "", font=font(FB, 34))
    lx = 1850 - sw - 30 - d.textlength("LIVE", font=font(FB, 34))
    d.ellipse((lx - 30, 56, lx - 10, 76), fill=(255, 50, 50) if on else (120, 20, 20))
    d.text((lx, 66), "LIVE", font=font(FB, 34), fill=WHITE, anchor="lm")
    if step_txt:
        d.text((1850, 66), step_txt, font=font(FB, 34), fill=AMBER, anchor="rm")
    # ticker
    d.rectangle((0, 1008, W, 1064), fill=(8, 14, 32))
    d.rectangle((0, 1008, W, 1011), fill=AMBER)
    fnt = font(FS, 32)
    tw = d.textlength(TICKER, font=fnt)
    off = -((t * 150) % tw)
    x = 250 + off
    while x < W:
        d.text((x, 1037), TICKER, font=fnt, fill=WHITE, anchor="lm")
        x += tw
    d.rectangle((0, 1008, 236, 1064), fill=(200, 30, 40))
    d.text((118, 1037), "ST WEATHER", font=font(FB, 34), fill=WHITE, anchor="mm")


def draw_legend(pim, d, x, y):
    d.text((x, y - 26), "MAP KEY", font=font(FB, 24), fill=GREY, anchor="lm")
    bar = snr_rgb(np.linspace(-4, 2, CAM - 150))[None].repeat(14, 0)
    pim.paste(Image.fromarray(bar), (x + 75, y + 8))
    d.text((x, y + 15), "NOISE", font=font(FB, 22), fill=(150, 190, 255), anchor="lm")
    d.text((x + CAM, y + 15), "SIGNAL", font=font(FB, 22), fill=(255, 140, 120), anchor="rm")
    yy = y + 52
    d.line([(x, yy), (x + 50, yy)], fill=RED, width=6)
    for cxx in (x + 12, x + 38):
        d.pieslice((cxx - 8, yy - 8, cxx + 8, yy + 8), 180, 360, fill=RED)
    d.text((x + 64, yy), "Spectral front: detail breaks through", font=font(FS, 24), fill=WHITE, anchor="lm")
    yy += 36
    d.line([(x, yy), (x + 50, yy)], fill=AMBER, width=6)
    d.text((x + 64, yy), "Spectral Tracing: our grid", font=font(FS, 24), fill=WHITE, anchor="lm")
    yy += 36
    dashed(d, [(x, yy), (x + 50, yy)], WHITE, width=4, dash=12, gap=8)
    d.text((x + 64, yy), "Fixed 2\u00d7 stages", font=font(FS, 24), fill=WHITE, anchor="lm")


# ------------------------------------------------------------------ beat 1: the spectral forecast map
def map_frame(t):
    img = BG.copy()
    k_f = kprog(t)
    k_i = min(int(k_f), N_STEPS - 1)

    # map bezel + revealed map + unobserved region
    glass_panel(img, (MX - 18, MY - 62, MX + MW + 18, MY + MH + 64), r=22, alpha=0.7)
    xr = int(round(MW * k_f / N_STEPS))
    region = img[MY:MY + MH, MX:MX + MW]
    # unobserved: drifting cloud noise
    tex = cv2.resize(NOISE_TEX, (MW + 12, MH + 12), interpolation=cv2.INTER_CUBIC)
    sh = int(t * 30) % 6
    tex = tex[sh:sh + MH, sh:sh + MW]
    unobs = np.clip(np.array([28, 44, 78], np.float32) * 0.7 + MAP.astype(np.float32) * 0.22 + tex[..., None] * 10,
                    0, 255).astype(np.uint8)
    region[:] = unobs
    if xr > 0:
        region[:, :xr] = MAP[:, :xr]
    # scan line
    if 0 < xr < MW:
        for j in range(18):
            a = (1 - j / 18) ** 2 * 0.6
            xx = xr - j
            if 0 <= xx < MW:
                region[:, xx] = np.clip(region[:, xx] * (1 - a) + np.array([255, 255, 255]) * a, 0, 255)
    pim = Image.fromarray(img)
    d = ImageDraw.Draw(pim, "RGBA")

    # grid lines + axes
    for k in (0, 10, 20, 30, 40, 50):
        x = MX + k * MW / N_STEPS
        d.line([(x, MY), (x, MY + MH)], fill=(255, 255, 255, 28), width=1)
        d.text((x, MY + MH + 24), f"{k}", font=font(FS, 26), fill=GREY, anchor="mm")
    d.text((MX + 25 * MW / N_STEPS, MY + MH + 24), "STEPS DONE", font=font(FB, 26), fill=GREY, anchor="mm")
    for f, lab in ((8, "COARSE"), (32, ""), (64, ""), (128, "FINE")):
        y = float(Y(f))
        d.line([(MX, y), (MX + MW, y)], fill=(255, 255, 255, 30), width=1)
    d.polygon([(MX - 2, MY - 26), (MX + 18, MY - 26), (MX + 8, MY - 46)], fill=GREY)
    d.text((MX + 28, MY - 36), "DETAIL (FREQUENCY)", font=font(FB, 26), fill=GREY, anchor="lm")
    d.text((MX + MW + 6, MY - 36), "CLIMBER · ONE IMAGE, 50 STEPS", font=font(FB, 26), fill=WHITE, anchor="rm")
    d.rectangle((MX, MY, MX + MW, MY + MH), outline=(255, 255, 255, 90), width=2)

    # noise zone between SPEED-3 (above) and ours (below), hatched + snowflakes
    if k_f > 0:
        top = stair_pts(SP3_H, k_f)
        bot = stair_pts(OUR_H, k_f)
        poly = top + bot[::-1]
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon(poly, fill=255)
        hatch = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hatch)
        for x in range(MX - MH, MX + MW + 10, 16):
            hd.line([(x, MY + MH), (x + MH, MY)], fill=(235, 245, 255, 120), width=2)
        tint = Image.new("RGBA", (W, H), (200, 225, 255, 55))
        layer = Image.alpha_composite(tint, hatch)
        layer.putalpha(Image.fromarray(np.minimum(np.asarray(layer)[..., 3], np.asarray(m))))
        pim.paste(layer, (0, 0), layer)
        d = ImageDraw.Draw(pim, "RGBA")
        mm = np.asarray(m)
        for fx, fy, ph in FLAKES:
            kx = fx * N_STEPS
            if kx > k_f:
                continue
            x = float(X(kx - 0.5))
            yy = MY + ((fy + t * 0.04 + ph) % 1) * MH
            if mm[int(min(max(yy, 0), H - 1)), int(min(max(x, 0), W - 1))]:
                snowflake(d, x, yy, 6, (255, 255, 255, 200))
        if k_f > 30.5:
            a = int(255 * clamp((k_f - 30.5) / 1.5))
            xl, yl = float(X(31.5)), float((Y(64) + Y(37)) / 2)
            pill(d, xl, yl, "FORECAST: NOISE", font(FB, 28), (20, 40, 80, a), (235, 245, 255, int(a * 0.92)),
                 anchor="mm")

    # lines: SPEED-3 dashed white, ours amber, front red
    if k_f > 0:
        sp = stair_pts(SP3_H, k_f)
        dashed(d, sp, (0, 0, 0, 120), width=8)
        dashed(d, sp, WHITE, width=4)
        ob = stair_pts(OUR_H, k_f)
        d.line(ob, fill=(0, 0, 0, 140), width=10)
        d.line(ob, fill=AMBER, width=6)
        ks = np.arange(0, min(k_i + 1, N_STEPS))
        xs = list(X(ks))
        ys = list(Y(FRONT[ks]))
        if k_f < N_STEPS and k_i + 1 < N_STEPS:
            u = k_f - k_i
            xs.append(float(X(k_i) + u * MW / N_STEPS))
            ys.append(float(Y(FRONT[k_i] + (FRONT[k_i + 1] - FRONT[k_i]) * u)))
        if len(xs) >= 2:
            pts = path_points(np.array(xs), np.array(ys))
            pts[:, 1] = np.minimum(pts[:, 1], MY + MH - 6)
            warm_front(d, pts, phase=-t * 0.6)
        # head tags
        kk = min(k_f, N_STEPS - 0.001)
        hx = MX + kk * MW / N_STEPS
        show_num = t >= T_NUM
        ours_tag = "SPECTRAL TRACING" + (f"  {compute_frac(OURS[RUN]) * 100:.1f}% COMPUTE" if show_num else "")
        sp_tag = "FIXED 2× STAGES" + (f"  {compute_frac(SPEED3) * 100:.1f}% COMPUTE" if show_num else "")
        yo = float(Y(OUR_H[k_i]))
        ys3 = float(Y(SP3_H[k_i]))
        fx = min(hx + 14, MX + MW - 10)
        anc = "lm" if hx < MX + MW - 420 else "rm"
        fx = hx + 14 if anc == "lm" else MX + MW - 14
        ty_s = ys3 - 30 if ys3 - 30 > MY + 20 else ys3 + 30
        ty_o = yo - 30 if abs((yo - 30) - ty_s) > 44 else yo + 32
        if anc == "rm":
            ty_s, ty_o = MY + 36, MY + 88
        pill(d, fx, ty_s, sp_tag, font(FB, 26), (10, 20, 40), (240, 245, 255, 235), anchor=anc)
        pill(d, fx, ty_o, ours_tag, font(FB, 26), (30, 20, 0), AMBER + (245,), anchor=anc)

    # live cam inset
    img2 = np.asarray(pim).copy()
    glass_panel(img2, (CAMX - 18, CAMY - 70, CAMX + CAM + 18, 990), r=22, alpha=0.7)
    pim = Image.fromarray(img2)
    d = ImageDraw.Draw(pim, "RGBA")
    d.text((CAMX, CAMY - 38), "LIVE CAM", font=font(FB, 30), fill=WHITE, anchor="lm")
    d.ellipse((CAMX + 118, CAMY - 46, CAMX + 134, CAMY - 30), fill=(255, 50, 50) if (int(t * 2) % 2 == 0) else (110, 20, 20))
    d.text((CAMX + CAM, CAMY - 38), "WHAT THE MODEL SEES", font=font(FS, 22), fill=GREY, anchor="rm")
    cam = CAMS[k_i]
    pim.paste(Image.fromarray(cam), (CAMX, CAMY))
    # growth flash
    flash = 0.0
    for (kg, a_, b_) in GROWS:
        dt_ = t - t_of_k(kg)
        if 0 <= dt_ < 0.45:
            flash = max(flash, 1 - dt_ / 0.45)
    d.rectangle((CAMX - 3, CAMY - 3, CAMX + CAM + 3, CAMY + CAM + 3), outline=AMBER + (int(120 + 135 * flash),),
                width=3 + int(5 * flash))
    n = int(OURS[RUN][k_i])
    d.text((CAMX, CAMY + CAM + 36), f"{fmt(tokens(n))}", font=font(FT, 46), fill=AMBER, anchor="lm")
    d.text((CAMX + CAM, CAMY + CAM + 40), "of 16,384 tokens", font=font(FB, 28), fill=WHITE, anchor="rm")
    nb = sum(1 for g in GROWS if t_of_k(g[0]) <= t)
    d.text((CAMX, CAMY + CAM + 92), f"GRID {n // 2} × {n // 2}", font=font(FB, 28), fill=GREY, anchor="lm")
    d.text((CAMX + CAM, CAMY + CAM + 92), f"GROWTHS {nb} / {len(GROWS)}", font=font(FB, 28), fill=GREY, anchor="rm")
    draw_legend(pim, d, CAMX, CAMY + CAM + 178)
    if flash > 0:
        d.text((CAMX + CAM / 2, CAMY + 40), "GRID GROWS", font=font(FBI, 44),
               fill=AMBER + (int(255 * flash),), anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0, int(200 * flash)))

    # opening banner (poster frame)
    if t < 1.5:
        u = 1 - ease((t - 1.0) / 0.5)
        bx0, by0, bx1, by1 = MX + 80, MY + 190, MX + MW - 80, MY + 400
        arr = np.asarray(pim).copy()
        glass_panel(arr, (bx0, by0, bx1, by1), r=24, alpha=0.88 * u, tint=(12, 30, 72))
        pim = Image.fromarray(arr)
        d = ImageDraw.Draw(pim, "RGBA")
        d.rectangle((bx0, by0 + 20, bx0 + 10, by1 - 20), fill=AMBER + (int(255 * u),))
        sun_icon(d, bx0 + 110, (by0 + by1) / 2, 46, t) if u > 0.5 else None
        d.text((bx0 + 200, by0 + 82), "TODAY'S SPECTRAL FORECAST", font=font(FT, 62), fill=(255, 255, 255, int(255 * u)),
               anchor="lm")
        d.text((bx0 + 202, by0 + 150), "where detail breaks through the noise, step by step", font=font(FS, 34),
               fill=AMBER + (int(255 * u),), anchor="lm")

    # lower third
    lt_y = 872
    if t < T_NUM:
        head = "LOW FREQUENCIES CLEAR FIRST · FINE DETAIL ARRIVES LAST"
        sub = "Spectral Tracing grows the grid right behind the front"
        lower_third(pim, lt_y, head, sub, t, 0.0)
    else:
        u = ease_out((t - T_NUM) / 0.5)
        lower_third(pim, lt_y, "CLIMBER: 13.2 s  vs  70.5 s AT FULL RES", "same image, same 50 steps", t, 0, right=(
            "5.3× FASTER", u))
    d = ImageDraw.Draw(pim, "RGBA")
    draw_chrome(pim, d, t, f"STEP {min(int(k_f), 50)} / 50")
    return np.asarray(pim)


def lower_third(pim, y, head, sub, t, slide, right=None):
    img = np.asarray(pim).copy()
    glass_panel(img, (MX - 18, y, MX + MW + 18, y + 118), r=14, alpha=0.82,
                tint=(14, 30, 70))
    pim.paste(Image.fromarray(img))
    d = ImageDraw.Draw(pim, "RGBA")
    d.rectangle((MX - 18, y, MX - 8, y + 118), fill=AMBER)
    d.text((MX + 12, y + 40), head, font=font(FB, 44), fill=WHITE, anchor="lm")
    d.text((MX + 14, y + 88), sub, font=font(FS, 30), fill=(200, 215, 235), anchor="lm")
    if right:
        s, u = right
        if u > 0:
            sc = back_out(u)
            f = font(FT, int(max(10, 72 * sc)))
            d.text((1070, y + 60), s, font=f, fill=PURPLE, anchor="mm", stroke_width=3, stroke_fill=(30, 0, 40))


# ------------------------------------------------------------------ beat 2: 7-image forecast
def icon_kind(sp):
    return "sun" if sp >= 7 else "partly" if sp >= 5 else "rain" if sp >= 3.5 else "storm"


def icon_text(sp):
    return {"sun": "CLEAR · STAYS SMALL", "partly": "SOME DETAIL", "rain": "DETAILED",
            "storm": "DENSE DETAIL"}[icon_kind(sp)]


def cards_frame(t):
    img = BG.copy()
    pim = Image.fromarray(img)
    d = ImageDraw.Draw(pim, "RGBA")
    d.text((W / 2, 150), "THE 7-IMAGE FORECAST", font=font(FT, 60), fill=WHITE, anchor="mm")
    d.text((W / 2, 196), "same model · same 50 steps · each image traces its own front", font=font(FS, 30),
           fill=GREY, anchor="mm")
    for j, idx in enumerate(ORDER):
        ts = T_CARDS + 0.12 * j
        u = ease_out((t - ts) / 0.55)
        if u <= 0:
            continue
        p = PROMPTS[idx]
        sp = p["speedup"]
        x = CARD_X0 + j * (CARD_W + CARD_GAP)
        y = CARD_Y0 + 40 + int((1 - u) * 120)
        a = u
        arr = np.asarray(pim).copy()
        glass_panel(arr, (x, y, x + CARD_W, y + CARD_H - 40), r=18, alpha=0.78 * a, tint=(18, 38, 84))
        pim = Image.fromarray(arr)
        d = ImageDraw.Draw(pim, "RGBA")
        d.rounded_rectangle((x, y, x + CARD_W, y + 52), 18, fill=(255, 202, 40, int(235 * a)))
        d.rectangle((x, y + 30, x + CARD_W, y + 52), fill=(255, 202, 40, int(235 * a)))
        nm = SHORT[idx].upper()
        fs = 30 if len(nm) <= 14 else 25
        d.text((x + CARD_W / 2, y + 27), nm, font=font(FB, fs), fill=(30, 20, 0, int(255 * a)), anchor="mm")
        th = THUMBS[idx]
        if a > 0.05:
            ti = Image.fromarray(th)
            pim.paste(ti, (x + (CARD_W - THUMB) // 2, y + 64))
            d = ImageDraw.Draw(pim, "RGBA")
        weather_icon(d, icon_kind(sp), x + CARD_W / 2, y + 336, t)
        d.text((x + CARD_W / 2, y + 412), icon_text(sp), font=font(FB, 26), fill=WHITE, anchor="mm")
        g = growth_steps(idx)
        d.text((x + CARD_W / 2, y + 446), f"GRID FIRST GROWS AT STEP {g[0][0]}", font=font(FS, 21),
               fill=GREY, anchor="mm")
        # mini schedule chart
        cx0, cy0, cw, ch = x + 18, y + 470, CARD_W - 36, 70
        d.rectangle((cx0, cy0, cx0 + cw, cy0 + ch), fill=(6, 12, 30, 200))
        s = OURS[idx]
        pts = []
        for k in range(N_STEPS):
            yv = cy0 + ch - (s[k] - 64) / 192 * (ch - 6) - 3
            pts += [(cx0 + k * cw / N_STEPS, yv), (cx0 + (k + 1) * cw / N_STEPS, yv)]
        dashed(d, [(cx0, cy0 + 3), (cx0 + cw, cy0 + 3)], (255, 255, 255, 120), width=2, dash=6, gap=5)
        d.line(pts, fill=AMBER, width=3)
        d.text((cx0 + 2, cy0 + ch + 14), "our grid size, steps 0–50", font=font(FS, 18), fill=GREY, anchor="lm")
        # speedup
        tp = T_POP + 0.24 * j
        v = (t - tp) / 0.45
        if v > 0:
            sc = back_out(clamp(v))
            d.text((x + CARD_W / 2, y + 596), f"{sp:.1f}×", font=font(FT, max(8, int(70 * sc))), fill=PURPLE,
                   anchor="mm", stroke_width=2, stroke_fill=(30, 0, 40))
            if v > 0.6:
                d.text((x + CARD_W / 2, y + 636), "faster than full res", font=font(FS, 21), fill=WHITE,
                       anchor="mm")
    if t >= T_POP + 1.8:
        u = ease_out((t - T_POP - 1.8) / 0.5)
        arr = np.asarray(pim).copy()
        glass_panel(arr, (CARD_X0, 902, W - CARD_X0, 990), r=14, alpha=0.82 * u, tint=(14, 30, 70))
        pim = Image.fromarray(arr)
        d = ImageDraw.Draw(pim, "RGBA")
        d.rectangle((CARD_X0, 902, CARD_X0 + 10, 990), fill=AMBER + (int(255 * u),))
        d.text((W / 2, 946), "SMOOTH IMAGES STAY SMALL LONGER  \u2022  DETAILED IMAGES GROW EARLY", font=font(FB, 42),
               fill=(255, 255, 255, int(255 * u)), anchor="mm")
    # end card
    if t >= T_END:
        u = ease_out((t - T_END) / 0.5)
        arr = np.asarray(pim).astype(np.float32)
        arr = arr * (1 - 0.86 * u)
        arr8 = arr.astype(np.uint8)
        glass_panel(arr8, (360, 370, W - 360, 720), r=26, alpha=0.85 * u, tint=(14, 32, 76))
        pim = Image.fromarray(arr8)
        d = ImageDraw.Draw(pim, "RGBA")
        sc = 0.85 + 0.15 * ease_out((t - T_END) / 0.6)
        d.text((W / 2, 470), "Spectral Tracing", font=font(FT, int(120 * sc)), fill=(255, 255, 255, int(255 * u)),
               anchor="mm")
        d.text((W / 2, 580), "every image gets its own forecast", font=font(FB, int(54 * sc)),
               fill=AMBER + (int(255 * u),), anchor="mm")
        d.text((W / 2, 660), "2.9× to 7.7× faster than full res on these 7 images", font=font(FS, 32),
               fill=(220, 200, 255, int(255 * u)), anchor="mm")
    d = ImageDraw.Draw(pim, "RGBA")
    draw_chrome(pim, d, t, "7-IMAGE OUTLOOK")
    return np.asarray(pim)


def frame(t):
    if t < T_WIPE:
        return map_frame(t)
    if t < T_CARDS:
        u = ease((t - T_WIPE) / (T_CARDS - T_WIPE))
        a = map_frame(t)
        b = cards_frame(t)
        # glossy diagonal wipe
        xs = np.arange(W)[None, :] + np.arange(H)[:, None] * 0.35
        edge = u * (W + H * 0.35 + 200) - 100
        m = (xs < edge)[..., None]
        out = np.where(m, b, a)
        band = (np.abs(xs - edge) < 60)[..., None]
        out = np.where(band, np.clip(out.astype(np.int32) + 90, 0, 255), out).astype(np.uint8)
        return out
    return cards_frame(t)


# ------------------------------------------------------------------ audio
def lowpass(y, fc):
    a = math.exp(-2 * math.pi * fc / SR)
    return lfilter([1 - a], [1, -a], y)


def build_audio(path):
    tr = Track(DUR)
    bpm = 112
    beat = 60 / bpm
    bar = 4 * beat
    prog = [("C", ["C4", "E4", "G4", "B4"], "C2"), ("A", ["A3", "C4", "E4", "G4"], "A1"),
            ("F", ["F3", "A3", "C4", "E4"], "F1"), ("G", ["G3", "B3", "D4", "F4"], "G1")]
    rng_ = np.random.default_rng(1)
    # intro jingle: brassy stab + lead
    for k, nm in enumerate(["C5", "E5", "G5", "C6"]):
        y = sum(np.sin(2 * np.pi * note(nm) * h * np.arange(int(0.5 * SR)) / SR) / h for h in (1, 2, 3, 4))
        y *= np.exp(-np.arange(len(y)) / SR / 0.25) * 0.14
        tr.add(y, 0.05 + k * 0.13, pan=-0.2 + 0.13 * k)
    n_bars = int(DUR / bar) + 1
    for b in range(n_bars):
        t0 = b * bar
        nm, chord, root = prog[b % 4]
        # pad: detuned saws, low-passed
        dur = bar
        tt = np.arange(int(dur * SR)) / SR
        pad = np.zeros_like(tt)
        for c in chord:
            f = note(c)
            for det in (-0.004, 0.004):
                pad += 2 * ((f * (1 + det) * tt) % 1) - 1
        pad = lowpass(pad, 1400) * 0.022
        env = np.minimum(1, tt / 0.25) * np.minimum(1, (dur - tt) / 0.25)
        tr.add(pad * env, t0, pan=0)
        # bass: root on 1 and 3, fifth-ish walk
        for q, mult in ((0, 1), (1.5, 1), (2, 1.5), (3, 2)):
            f = note(root) * mult
            y = np.sin(2 * np.pi * f * np.arange(int(0.4 * SR)) / SR)
            y += 0.3 * np.sin(4 * np.pi * f * np.arange(int(0.4 * SR)) / SR)
            y *= np.exp(-np.arange(len(y)) / SR / 0.18) * 0.22
            tr.add(y, t0 + q * beat)
        # hats on 8ths, clap on 2 & 4, soft kick on 1 & 3
        for e in range(8):
            hn = lowpass(rng_.normal(0, 1, int(0.05 * SR)), 9000)
            hn = hn - lowpass(hn, 5000)
            hn *= np.exp(-np.arange(len(hn)) / SR / 0.015) * (0.09 if e % 2 else 0.05)
            tr.add(hn, t0 + e * beat / 2, pan=0.3)
        for q in (1, 3):
            cl = lowpass(rng_.normal(0, 1, int(0.12 * SR)), 3000) * np.exp(-np.arange(int(0.12 * SR)) / SR / 0.04) * 0.09
            tr.add(cl, t0 + q * beat, pan=-0.1)
        for q in (0, 2):
            n_ = int(0.25 * SR)
            ph = 2 * np.pi * np.cumsum(55 + 90 * np.exp(-np.arange(n_) / SR / 0.03)) / SR
            tr.add(np.sin(ph) * np.exp(-np.arange(n_) / SR / 0.12) * 0.25, t0 + q * beat)
    # growth bloops (rising glide)
    for j, (kg, a_, b_) in enumerate(GROWS):
        n_ = int(0.18 * SR)
        f0 = 500 + 40 * j
        ph = 2 * np.pi * np.cumsum(np.linspace(f0, f0 * 1.6, n_)) / SR
        tr.add(np.sin(ph) * np.exp(-np.arange(n_) / SR / 0.07) * 0.12, t_of_k(kg), pan=0.4)
    # whoosh at the wipe
    n_ = int(0.9 * SR)
    wn = rng_.normal(0, 1, n_)
    out = np.zeros(n_)
    st = 0.0
    for i in range(0, n_, 480):
        fc = 300 + 5000 * math.sin(math.pi * i / n_)
        a = math.exp(-2 * math.pi * fc / SR)
        seg, zi = lfilter([1 - a], [1, -a], wn[i:i + 480], zi=[st])
        st = zi[0]
        out[i:i + 480] = seg
    out *= np.sin(np.linspace(0, math.pi, n_)) * 0.35
    tr.add(out, T_WIPE - 0.2)
    # speedup stings: marimba-ish, rising
    sc = ["C5", "D5", "E5", "G5", "A5", "C6", "D6"]
    for j in range(7):
        f = note(sc[j])
        tt = np.arange(int(0.6 * SR)) / SR
        y = (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(2 * np.pi * 4 * f * tt) * np.exp(-tt / 0.03)) * np.exp(-tt / 0.22)
        tr.add(y * 0.16, T_POP + 0.24 * j, pan=-0.6 + 0.2 * j)
    # first-beat number sting
    for k, nm in enumerate(["G4", "C5", "E5"]):
        tt = np.arange(int(0.8 * SR)) / SR
        y = sum(np.sin(2 * np.pi * note(nm) * h * tt) / h ** 1.5 for h in (1, 2, 3)) * np.exp(-tt / 0.3)
        tr.add(y * 0.12, T_NUM + 0.05 + k * 0.06)
    # end jingle
    for k, nm in enumerate(["C5", "E5", "G5", "C6", "E6"]):
        tt = np.arange(int(1.2 * SR)) / SR
        y = sum(np.sin(2 * np.pi * note(nm) * h * tt) / h for h in (1, 2, 3)) * np.exp(-tt / (0.25 if k < 4 else 0.7))
        tr.add(y * 0.13, T_END + k * 0.12, pan=-0.3 + 0.15 * k)
    tr.write(path, DUR)


if __name__ == "__main__":
    cli(frame, DUR, NAME, build_audio, workers=14)
