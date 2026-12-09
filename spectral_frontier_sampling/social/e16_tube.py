"""E16 video tube: the 3D space-time layer of clip E16_VideoTube (Spectral Tracing on autoregressive video).

One Self-Forcing 1080p video (MovieGen prompt 164, the `chunk` arm) as a tube of its 21 latent frames along time.
The video is made chunk by chunk (3 latent frames each, 4 denoising steps). Each frame slice shows its noisy x_t at
each step, drawn at its grid size (480p, 720p or 1080p, anchored at the bottom-left corner of the full frame), then
the clean frame. Above each slice stands its spectrum (a "fin"): height = log power of that latent frame's final
spectrum per frequency bin (0..68 of the 136 x 234 latent), colour = log10 SNR of x_t at that step,
(1 - sigma)^2 P / sigma^2, in the paper colours (RdBu_r centred at delta = 0.01). The fin ends at the Nyquist bin of
the current grid (30, 45 or 68), so it grows with the grid.

This module holds the shared timeline (the manim script imports it) and renders the layer to JPG frames:
    python e16_tube.py l      (854 x 480, 15 fps -> data/generated/e16/480p15/)
    python e16_tube.py h      (1920 x 1080, 60 fps -> data/generated/e16/1080p60/)
    python e16_tube.py still T (one frame at time T -> scratch/e16_still.jpg)
Data: data/generated/sf_tube/p0164/ from scratch/capture_sf_video.py (GPU job).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.environ.get("E16_SRC", os.path.join(ROOT, "data", "generated", "sf_tube", "p0164"))
OUTD = os.environ.get("E16_OUT", os.path.join(ROOT, "data", "generated", "e16"))
LUT = np.load(os.path.join(ROOT, "data", "rdbu_r_lut.npy"))
DELTA = 0.01
LD = np.log10(DELTA)
DONE_LSNR = 0.6                                 # fin colour of a finished frame (all signal; a mid red, not the darkest)
SIG = [1.0, 0.9375, 0.8333, 0.625]              # Self-Forcing's 4 step sigmas (t = 1000/750/500/250, shift 5)
NF, NB = 21, 7                                  # latent frames, chunks of 3
NYQ = {"low": 30, "mid": 45, "full": 68}        # Nyquist bin of each grid in full-grid bins (60x104, 90x156, 136x234)
SCALE = {"low": 104 / 234, "mid": 156 / 234, "full": 1.0}
RES = {"low": "480p", "mid": "720p", "full": "1080p"}

META = json.load(open(os.path.join(SRC, "meta.json"))) if os.path.exists(os.path.join(SRC, "meta.json")) else None
PLAN = META["plan"] if META else None


def grids(b):
    """grid name at each of the 4 steps of chunk b (from the run's plan: [K, K2, P])."""
    K, K2 = PLAN[b][0], PLAN[b][1]
    out = []
    for k in range(4):
        if K2 is None:
            out.append("low" if k < K else "full")
        else:
            out.append("low" if k < K else "mid" if k < K2 else "full")
    return out


# ------------------------------------------------------------------ timeline (seconds)
POSTER, FADE = 1.0, 0.5
T_GEN = POSTER + FADE
STEP_DUR = [0.55, 0.5] + [0.22] * 5             # per step, chunk 0, chunk 1, chunks 2..6
FIN_DUR = [0.45, 0.4] + [0.16] * 5              # clean frames shown before the next chunk starts
GROW = 0.16                                     # eased growth of a slice when its grid changes
CH_T0 = [T_GEN + sum(4 * STEP_DUR[i] + FIN_DUR[i] for i in range(b)) for b in range(NB)]
T_DONE = CH_T0[-1] + 4 * STEP_DUR[-1] + FIN_DUR[-1]
TOTAL = 15.0


def step_t(b, k):
    """start time of step k (0..3) of chunk b; k = 4 is the moment the clean frames appear."""
    return CH_T0[b] + k * STEP_DUR[b]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ camera
Hf, Wf = 1.0, 1872 / 1088                       # a frame slice, world units
DZ = float(os.environ.get("E16_DZ", "0.30"))                                        # spacing of latent frames along time (towards the camera)
FIN_GAP, FIN_H = 0.07, 0.5
YLO, YHI = -2.0, 3.3                            # log10 P range of the fins


def zpos(j):
    return j * DZ


TARGET = np.array([Wf * 0.5, 0.75, zpos(NF - 1) * 0.5])
EYE = TARGET + float(os.environ.get("E16_DIST", "1.5")) * np.array([float(v) for v in os.environ.get("E16_DIR", "6.0,3.4,8.6").split(",")])
BOX = (0.035, 0.60, 0.12, 0.88)                 # the tube fits in x 3.5..60%, y 13..86% of the output


def _basis():
    f = TARGET - EYE
    f /= np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


R_, U_, F_ = _basis()


def _raw(P):
    d = np.asarray(P, float) - EYE
    z = d @ F_
    return np.stack([(d @ R_) / z, -(d @ U_) / z], -1), z


def _fit():
    """focal and centre (in output-width units) so the tube, its fins and the time arrow fill BOX."""
    pts = [[x, y, zpos(j)] for j in (0, NF - 1) for x in (0, Wf) for y in (0, Hf + FIN_GAP + FIN_H)]
    pts += [[Wf + 0.12, 0, zpos(0) - 0.2], [Wf + 0.12, 0, zpos(NF - 1) + 0.6]]
    q, _ = _raw(pts)
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    aspect = 9 / 16
    f = min((BOX[1] - BOX[0]) / (x1 - x0), (BOX[3] - BOX[2]) * aspect / (y1 - y0))
    cx = (BOX[0] + BOX[1]) / 2 - f * (x0 + x1) / 2
    cy = (BOX[2] + BOX[3]) / 2 * aspect - f * (y0 + y1) / 2
    return f, cx, cy


FOCAL, CX, CY = _fit()


def project(P, W, H):
    """world points [..., 3] -> pixel coords [..., 2] and depth [...]."""
    q, z = _raw(P)
    return np.stack([(CX + FOCAL * q[..., 0]) * W, (CY + FOCAL * q[..., 1]) * W], -1), z


def anchors(W=1920, H=1080):
    """pixel anchors for the manim overlay: per chunk, a point under its front slice; the time arrow ends."""
    out = {"chunk": [], "time": []}
    for b in range(NB):
        j = 3 * b + 2
        p, _ = project([[0.0, -0.16, zpos(j)], [Wf, -0.16, zpos(j)]], W, H)
        out["chunk"].append(p.tolist())
    p, _ = project([[Wf + 0.12, 0.0, zpos(0) - 0.2], [Wf + 0.12, 0.0, zpos(NF - 1) + 0.6]], W, H)
    out["time"] = p.tolist()
    return out


# ------------------------------------------------------------------ data
_SPEC = None


def spec():
    global _SPEC
    if _SPEC is None:
        _SPEC = dict(np.load(os.path.join(SRC, "spectra.npz")))
    return _SPEC


def snr_rgb(v):
    v = np.clip(np.asarray(v, float), -4, 2)
    t = np.where(v < LD, 0.5 * (v + 4) / (LD + 4), 0.5 + 0.5 * (v - LD) / (2 - LD))
    return LUT[np.clip(np.round(t * 255), 0, 255).astype(int)]


def frame_file(j, b, k):
    """decoded frame of latent frame j: x_t of chunk b at step k (k < 4), or the finished video (k = 4)."""
    if k >= 4:
        return os.path.join(SRC, "final", f"{0 if j == 0 else 4 * j:03d}.jpg")
    jl = j - 3 * b
    f = (0, 4, 8)[jl] if b == 0 else 4 * jl + 3
    return os.path.join(SRC, "frames", f"b{b}_k{k}_xt_{f:02d}.jpg")


def state(t):
    """per latent frame: None (not made yet) or dict(img, scale, grid, sigma, alpha, read)."""
    out = [None] * NF
    if t < POSTER + FADE:  # poster: the finished video, then fade out
        a = 1.0 if t < POSTER else 1.0 - ease((t - POSTER) / FADE)
        for j in range(NF):
            out[j] = dict(img=frame_file(j, 0, 4), scale=1.0, grid="full", sigma=0.0, alpha=a, read=False)
        return out
    for b in range(NB):
        if t < CH_T0[b]:
            break
        g = grids(b)
        k = min(int((t - CH_T0[b]) / STEP_DUR[b]), 4)
        for jl in range(3):
            j = 3 * b + jl
            if k >= 4:
                out[j] = dict(img=frame_file(j, b, 4), scale=1.0, grid="full", sigma=0.0, alpha=1.0, read=False)
                continue
            s = SCALE[g[k]]
            if k > 0 and g[k] != g[k - 1]:  # ease the growth
                u = ease((t - step_t(b, k)) / GROW)
                s = SCALE[g[k - 1]] + u * (s - SCALE[g[k - 1]])
            out[j] = dict(img=frame_file(j, b, k), scale=s, grid=g[k], sigma=SIG[k], alpha=1.0, read=False)
        cur = b
    else:
        cur = None
    if t >= T_GEN and t < T_DONE:
        b = max(i for i in range(NB) if CH_T0[i] <= t)
        if b >= 1 and t < step_t(b, 4):
            for jl in range(3):
                out[3 * (b - 1) + jl]["read"] = True
    return out


# ------------------------------------------------------------------ render
_IMC = {}


def load_img(p, wpx):
    key = (p, wpx)
    if key not in _IMC:
        import cv2
        a = cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1]
        h = round(a.shape[0] * wpx / a.shape[1])
        _IMC[key] = cv2.resize(a, (wpx, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if len(_IMC) > 400:
            _IMC.pop(next(iter(_IMC)))
    return _IMC[key]


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


AMBER, WIRE, AXIS = hexrgb("#FFCA28"), hexrgb("#4A4A4A"), hexrgb("#8A8A8A")


def render(t, W=1920, H=1080, ss=2):
    import cv2
    Ws, Hs = W * ss, H * ss
    can = np.zeros((Hs, Ws, 3), np.float32)
    st = state(t)
    sp = spec()
    lw = max(1, int(round(1.2 * ss * W / 1920)))

    def line(p0, p1, color, w=lw):
        q, _ = project([p0, p1], Ws, Hs)
        cv2.line(can, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), color.tolist(), w)

    # the tube: wireframe of the full frame at the first and last positions, joined along time
    z0, z1 = zpos(0), zpos(NF - 1)
    for (x, y) in ((0, 0), (Wf, 0), (0, Hf), (Wf, Hf)):
        line([x, y, z0], [x, y, z1], WIRE)
    for z in (z0, z1):
        for a, bb in (((0, 0), (Wf, 0)), ((Wf, 0), (Wf, Hf)), ((Wf, Hf), (0, Hf)), ((0, Hf), (0, 0))):
            line([a[0], a[1], z], [bb[0], bb[1], z], WIRE)
    # time arrow on the floor, right of the tube
    za, zb = zpos(0) - 0.2, zpos(NF - 1) + 0.6
    line([Wf + 0.12, 0, za], [Wf + 0.12, 0, zb], AXIS, 2 * lw)
    q, _ = project([[Wf + 0.12, 0, zb], [Wf + 0.12, 0, zb - 0.25], [Wf + 0.04, 0, zb - 0.25], [Wf + 0.2, 0, zb - 0.25]], Ws, Hs)
    cv2.fillConvexPoly(can, np.round(q[[0, 2, 3]]).astype(np.int32), AXIS.tolist())

    for j in range(NF):  # back to front
        s = st[j]
        if s is None or s["alpha"] <= 0:
            continue
        z = zpos(j)
        a = s["alpha"]
        # fin: log power of the final spectrum, coloured by the SNR of x_t at this step
        P = sp["final"][j]
        nyq = NYQ[s["grid"]] if s["scale"] >= SCALE[s["grid"]] - 1e-6 else int(round(68 * s["scale"]))
        r = np.arange(1, nyq + 1)
        hgt = np.clip((np.log10(P[r]) - YLO) / (YHI - YLO), 0.02, 1.0) * FIN_H
        if s["sigma"] <= 0:
            c = snr_rgb(np.full(len(r), DONE_LSNR))
        elif s["sigma"] >= 1:
            c = snr_rgb(np.full(len(r), -4.0))
        else:
            c = snr_rgb(np.log10((1 - s["sigma"]) ** 2 * P[r] / s["sigma"] ** 2))
        y0 = Hf + FIN_GAP
        xs = r / 68 * Wf
        top = [np.array([xs[i], y0 + hgt[i], z]) for i in range(len(r))]
        for i in range(len(r) - 1):
            quad = np.array([[xs[i], y0, z], [xs[i + 1], y0, z], top[i + 1], top[i]])
            q, _ = project(quad, Ws, Hs)
            col = c[i] if a >= 1 else c[i] * a + can[int(np.clip(q[:, 1].mean(), 0, Hs - 1)), int(np.clip(q[:, 0].mean(), 0, Ws - 1))] * (1 - a)
            cv2.fillConvexPoly(can, np.round(q).astype(np.int32), col.tolist())
        q, _ = project(np.array(top), Ws, Hs)
        tc = AMBER if s["read"] else np.array([1, 1, 1], np.float32)
        cv2.polylines(can, [np.round(q).astype(np.int32)], False, (tc * a).tolist(), (3 if s["read"] else 1) * lw)
        # the frame slice at its grid size, anchored at the bottom-left corner
        w, h = Wf * s["scale"], Hf * s["scale"]
        quad = np.array([[0, h, z], [w, h, z], [w, 0, z], [0, 0, z]])
        q, _ = project(quad, Ws, Hs)
        wpx = int(np.clip(np.linalg.norm(q[1] - q[0]), 16, 1400))
        im = load_img(s["img"], wpx)
        src = np.array([[0, 0], [im.shape[1], 0], [im.shape[1], im.shape[0]], [0, im.shape[0]]], np.float32)
        M = cv2.getPerspectiveTransform(src, q.astype(np.float32))
        x0, y0b = np.floor(q.min(0)).astype(int)
        x1, y1b = np.ceil(q.max(0)).astype(int)
        x0, y0b, x1, y1b = max(x0, 0), max(y0b, 0), min(x1, Ws), min(y1b, Hs)
        if x1 <= x0 or y1b <= y0b:
            continue
        T = np.array([[1, 0, -x0], [0, 1, -y0b], [0, 0, 1]], np.float64) @ M
        sz = (x1 - x0, y1b - y0b)
        warped = cv2.warpPerspective(im, T, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpPerspective(np.ones(im.shape[:2], np.float32), T, sz, flags=cv2.INTER_LINEAR)[..., None] * a
        reg = can[y0b:y1b, x0:x1]
        reg[:] = reg * (1 - mask) + warped * mask
    out = cv2.resize(can, (W, H), interpolation=cv2.INTER_AREA) if ss > 1 else can
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def _work(args):
    import cv2
    i, t, W, H, ss, d = args
    p = os.path.join(d, f"{i:04d}.jpg")
    if not os.path.exists(p):
        cv2.imwrite(p + ".tmp.jpg", render(t, W, H, ss)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        os.replace(p + ".tmp.jpg", p)
    return i


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "l"
    if q == "still":
        import cv2
        t = float(sys.argv[2])
        cv2.imwrite(os.path.join(ROOT, "scratch", "e16_still.jpg"), render(t)[:, :, ::-1])
        return
    W, H, fps, ss, name = (854, 480, 15, 2, "480p15") if q == "l" else (1920, 1080, 60, 2, "1080p60")
    d = os.path.join(OUTD, name)
    os.makedirs(d, exist_ok=True)
    n = int(round(TOTAL * fps)) + 1
    from multiprocessing import Pool
    with Pool(min(48, os.cpu_count())) as pool:
        for _ in pool.imap_unordered(_work, [(i, i / fps, W, H, ss, d) for i in range(n)], chunksize=4):
            pass
    json.dump(dict(fps=fps, n=n, anchors=anchors(W, H), W=W, H=H), open(os.path.join(d, "layer.json"), "w"))
    print("wrote", n, "frames to", d)


if __name__ == "__main__":
    main()
