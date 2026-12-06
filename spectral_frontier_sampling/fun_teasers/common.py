"""Shared data and video plumbing for the Spectral Tracing fun teasers (no manim).

Every number a teaser shows comes from here, so all ten styles agree. Data: ../data (sfs_v3.npz / sfs_v3.json,
capture_v3/<idx>/ x0-hat frames) and the climber's real x_t previews (WD, see ../sfs_paths.py).

Facts (all checked against the stored runs, 2026-12-06):
- A latent of side n holds frequencies (rings) up to n/2 and has (n/2)^2 tokens. Full res at 2K: n = 256, 16,384 tokens.
- Ours starts at n = 64 and grows in steps of 2 latents, at most 2x per growth (OURS[idx] = side per step, 50 steps).
- SPEED-3 (fixed 2x stages, one dataset-average power): 64 -> 128 at step 27 -> 256 at step 36 (SPEED3).
- Ring w has emerged at step k when SNR = (1 - s_k)^2 P[w] / s_k^2 >= delta = 0.01 (P = this sample's final latent
  ring power). Frontier = last ring of the run of emerged rings counted up from ring 1 (project website definition).
- Per-step cost relative to a full-res step = cost(n), the paper's FLOP model (aT + bT^2, T = (n/2)^2 + 512).
- Climber (14): full res 70.5 s, ours 13.2 s, 5.3x (measured). Compute: ours 17.2%, SPEED-3 34.7%, SPEED-2 42.1%
  of full res (FLOP model; ours / SPEED-3 = 2.01x less). Full res spends 83% of its compute on noise (clip M3).
- Per-prompt measured speedups (7 capture prompts): 2.9x (koi pond) to 7.7x (astronaut in dunes), table PROMPTS.
- 20,000-prompt benchmark: smoothest 10% 6.45x, most detailed 10% 3.95x (DECILES).
"""
import json
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
SFS = os.path.dirname(HERE)
DATA = os.path.join(SFS, "data")
FONTS = os.path.join(HERE, "fonts")
sys.path.insert(0, SFS)
from sfs_paths import WD  # noqa: E402

N_STEPS, NF = 50, 256
Z = dict(np.load(os.path.join(DATA, "sfs_v3.npz")))
META = json.load(open(os.path.join(DATA, "sfs_v3.json")))
DELTA = META["delta"]
LD = float(np.log10(DELTA))
SIGMA = np.asarray(json.load(open(os.path.join(DATA, "sigmas_2k_shared.json")))["sigmas"], float)[:N_STEPS]
AX_F, AX_Y = Z["axis_f"], Z["axis_y"]
PROMPTS = {int(k): v for k, v in META["prompts"].items()}   # name, K, sizes, t_ours, t_full, speedup, compute
SHORT = {14: "climber", 50: "mountain lake", 12: "Kyoto torii", 35: "astronaut in dunes", 58: "koi pond",
         99: "beach umbrella", 54: "jellyfish"}
IDS = (14, 50, 12, 35, 58, 99, 54)
DECILES = {"smooth10": 6.45, "detailed10": 3.95, "n": 20000}
OURS = {i: np.asarray(Z[f"ours_{i}"], int) for i in IDS}          # latent side per step (50)
SPEED3 = np.asarray(Z["speed3"], int)
SPEED2 = np.asarray(Z["speed2"], int)
FULL = np.full(N_STEPS, 256, int)
WASTE_FULL_CLIMBER = 0.83                                         # clip M3


def tokens(n):
    return (np.asarray(n) // 2) ** 2


def cost(n):
    """per-step cost relative to one full-res step (paper FLOP model)."""
    return np.interp(np.asarray(n, float) / 2, AX_F, AX_Y)


def compute_frac(sched):
    """total compute of a 50-step schedule relative to 50 full-res steps (ours on 14 -> 0.172)."""
    return float(cost(sched).sum() / N_STEPS)


def step_times(idx, sched=None):
    """wall-clock seconds per step for ours (or another schedule) scaled so ours sums to the measured total."""
    sched = OURS[idx] if sched is None else sched
    c = cost(sched)
    if sched is FULL:
        return c / c.sum() * PROMPTS[idx]["t_full"]
    return c / cost(OURS[idx]).sum() * PROMPTS[idx]["t_ours"]


def P_of(idx):
    """final latent ring power (129 rings); ring 128 -> ring 127 (Nyquist grid artifact)."""
    P = np.asarray(Z[f"P_{idx}"], float).copy()
    P[NF // 2] = P[NF // 2 - 1]
    return P


@lru_cache(None)
def lsnr(idx):
    """log10 SNR per step and ring, shape (50, 129). Emerged where >= LD (= -2)."""
    P = P_of(idx)
    with np.errstate(divide="ignore"):
        return np.log10(np.maximum((1 - SIGMA[:, None]) ** 2 * P[None] / SIGMA[:, None] ** 2, 1e-12))


@lru_cache(None)
def frontier(idx):
    """per step: last ring of the run of emerged rings counted from ring 1 (0 = nothing emerged)."""
    L = lsnr(idx)
    out = np.zeros(N_STEPS, int)
    for k in range(N_STEPS):
        w = 0
        while w + 1 <= NF // 2 and L[k, w + 1] >= LD:
            w += 1
        out[k] = w
    return out


def growth_steps(idx):
    """list of (step, old_side, new_side) for ours."""
    s = OURS[idx]
    return [(k, int(s[k - 1]), int(s[k])) for k in range(1, N_STEPS) if s[k] != s[k - 1]]


# ------------------------------------------------------------------ images
def _cap(idx):
    return os.path.join(DATA, "capture_v3", str(idx))


@lru_cache(None)
def _x0_files(idx):
    fs = sorted(f for f in os.listdir(_cap(idx)) if f.startswith("x0_") and f.endswith(".png"))
    return {int(f[3:5]): os.path.join(_cap(idx), f) for f in fs}


@lru_cache(256)
def x0(idx, step, px=None):
    """model's clean estimate x0-hat at step 0..49 as uint8 RGB at its native size (8n px), or resized to px."""
    im = Image.open(_x0_files(idx)[min(step, 49)]).convert("RGB")
    if px:
        im = im.resize((px, px), Image.LANCZOS)
    return np.asarray(im)


@lru_cache(64)
def final(idx, px=1024):
    return np.asarray(Image.open(os.path.join(_cap(idx), "final.png")).convert("RGB").resize((px, px), Image.LANCZOS))


XT_DIR = os.path.join(WD, "figure_prompts_previews_xt/cinematic/4klsdb/2k/previews")


@lru_cache(128)
def xt(step, arm="cont_mode", px=None):
    """REAL noisy state x_t of the climber (14) at step 0..49 (decoded), native size 8n px. arm: cont_mode | fullres."""
    d = os.path.join(XT_DIR, arm, "14")
    f = [x for x in os.listdir(d) if x.startswith(f"xt_{step:02d}_")][0]
    im = Image.open(os.path.join(d, f)).convert("RGB")
    if px:
        im = im.resize((px, px), Image.LANCZOS)
    return np.asarray(im)


def token_mosaic(img, n, px, gap=0.0, bg=(0, 0, 0)):
    """img -> (n/2) x (n/2) token grid (2x2 latent patches = 1 token), each token its block mean, drawn at px x px.
    gap = fraction of a cell left as a border (0 = flat mosaic)."""
    t = n // 2
    a = np.asarray(Image.fromarray(img).resize((t, t), Image.BOX), np.uint8)
    big = np.asarray(Image.fromarray(a).resize((px, px), Image.NEAREST)).copy()
    if gap > 0:
        c = px / t
        e = np.arange(px)
        m = ((e % c) < c * gap / 2) | ((e % c) > c * (1 - gap / 2))
        big[m, :] = bg
        big[:, m] = bg
    return big


# ------------------------------------------------------------------ drawing helpers
@lru_cache(None)
def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size)


def text(draw, xy, s, fnt, fill, anchor="la", stroke=0, stroke_fill=(0, 0, 0)):
    draw.text(xy, s, font=fnt, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=stroke_fill)


def fmt(n):
    return f"{int(round(n)):,}"


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x, s=1.70158):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def paste(dst, src, x, y, alpha=1.0):
    """paste uint8 RGB src into dst (H,W,3) at top-left (x,y), clipped, with global alpha."""
    h, w = src.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(dst.shape[1], int(x) + w), min(dst.shape[0], int(y) + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)]
    if alpha >= 1:
        dst[y0:y1, x0:x1] = s
    else:
        dst[y0:y1, x0:x1] = (dst[y0:y1, x0:x1] * (1 - alpha) + s * alpha).astype(np.uint8)


# ------------------------------------------------------------------ audio
SR = 48000


def tone(freq, dur, kind="sine", vol=0.3, attack=0.005, decay=None):
    t = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * freq * t
    if kind == "sine":
        y = np.sin(ph)
    elif kind == "square":
        y = np.sign(np.sin(ph))
    elif kind == "saw":
        y = 2 * ((freq * t) % 1) - 1
    elif kind == "tri":
        y = 2 * np.abs(2 * ((freq * t) % 1) - 1) - 1
    else:
        raise ValueError(kind)
    env = np.minimum(1, t / max(attack, 1e-4))
    env *= np.exp(-t / decay) if decay else np.minimum(1, (dur - t) / 0.01)
    return vol * y * env


def pluck(freq, dur, vol=0.3, damp=0.996, seed=0):
    """Karplus-Strong plucked string."""
    rng = np.random.default_rng(seed)
    p = max(2, int(SR / freq))
    buf = rng.uniform(-1, 1, p)
    out = np.empty(int(dur * SR))
    for i in range(len(out)):
        out[i] = buf[i % p]
        buf[i % p] = damp * 0.5 * (buf[i % p] + buf[(i + 1) % p])
    return vol * out


def note(nm):
    """'A4' -> Hz."""
    names = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "G#": -1, "A": 0, "A#": 1, "B": 2}
    return 440.0 * 2 ** ((names[nm[:-1]] + 12 * (int(nm[-1]) - 4)) / 12)


class Track:
    """stereo mix buffer: add(mono_or_stereo, t_start, pan=-1..1)."""

    def __init__(self, dur):
        self.buf = np.zeros((int(dur * SR) + SR, 2))

    def add(self, y, t, pan=0.0):
        i = int(t * SR)
        if y.ndim == 1:
            y = np.stack([y * np.sqrt((1 - pan) / 2), y * np.sqrt((1 + pan) / 2)], 1) * np.sqrt(2)
        j = min(len(self.buf), i + len(y))
        if j > i:
            self.buf[i:j] += y[:j - i]

    def write(self, path, dur, peak=0.89):
        out = self.buf[:int(dur * SR)]
        out = out / max(1e-6, np.abs(out).max()) * peak
        wavfile.write(path, SR, (out * 32767).astype(np.int16))


# ------------------------------------------------------------------ video
def _render_one(args):
    fn, t, w, h = args
    f = fn(t)
    if f.shape[1] != w:
        import cv2
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(f, np.uint8).tobytes()


def encode(frame_fn, dur, out, wav=None, mode="h", workers=16, W=1920, H=1080):
    """frame_fn(t) -> uint8 (H, W, 3). mode h = 1080p60, l = 960x540 at 30 fps. Writes out (faststart, AAC)."""
    from multiprocessing import Pool
    w, h, fps = (W, H, 60) if mode == "h" else (W // 2, H // 2, 30)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-"]
    if wav:
        cmd += ["-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p"]
    if wav:
        cmd += ["-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "192k", "-shortest"]
    cmd += ["-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    nf = int(round(dur * fps))
    with Pool(workers) as pool:
        for k, buf in enumerate(pool.imap(_render_one, [(frame_fn, i / fps, w, h) for i in range(nf)], chunksize=2)):
            p.stdin.write(buf)
            if k % 240 == 0:
                print(f"frame {k}/{nf}", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", out)


def sheet(video, out, every=1.0, cols=5, width=384):
    """contact sheet of a rendered mp4, one frame per `every` seconds, timestamp on each."""
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ims = []
    for k in range(0, n, max(1, int(round(every * fps)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (width, int(width * f.shape[0] / f.shape[1])))
        cv2.putText(f, f"{k / fps:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        ims.append(f)
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    blank = np.zeros_like(ims[0])
    grid = np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows])
    cv2.imwrite(out, grid)
    return out


def cli(frame_fn, dur, name, build_audio=None, workers=16):
    """standard main: `python render_x.py l|h` or `python render_x.py still t1 t2 ...`."""
    d = os.path.dirname(os.path.abspath(sys.modules["__main__"].__file__))
    mode = sys.argv[1] if len(sys.argv) > 1 else "l"
    if mode == "still":
        os.makedirs(os.path.join(d, "scratch"), exist_ok=True)
        for s in sys.argv[2:]:
            Image.fromarray(frame_fn(float(s))).save(os.path.join(d, f"scratch/still_{name}_{float(s):05.2f}.png"))
        return
    res = "1080p60" if mode == "h" else "540p30"
    wav = None
    if build_audio:
        wav = os.path.join(d, f"media/final/{name}.wav")
        os.makedirs(os.path.dirname(wav), exist_ok=True)
        build_audio(wav)
    out = os.path.join(d, f"media/final/{name}_{res}.mp4")
    encode(frame_fn, dur, out, wav, mode, workers)
    os.makedirs(os.path.join(d, "scratch"), exist_ok=True)
    print("sheet", sheet(out, os.path.join(d, f"scratch/sheet_{name}_{res}.jpg")))


if __name__ == "__main__":
    for i in IDS:
        p = PROMPTS[i]
        print(i, SHORT[i], "grows", len(growth_steps(i)), "first", growth_steps(i)[0], f"{p['speedup']:.2f}x",
              f"ours {compute_frac(OURS[i]):.3f} (stored {p['compute']['ours']:.3f})", "front@40", frontier(i)[40])
    print("speed3", compute_frac(SPEED3), "speed2", compute_frac(SPEED2))
    print("climber step times sum", step_times(14).sum(), "full", step_times(14, FULL).sum())
    print("xt", xt(30).shape, "x0", x0(14, 45).shape)
