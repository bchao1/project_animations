"""Clip T (thread post 1): 10.5 s full-frame teaser, 1440x1080 (4:3, the photo's own shape), 60 fps.

0.0-5.0 s  slider: one generated photo; a divider sweeps right to left and reveals its normal map, a second divider
           reveals its depth map, a third reveals the refocused photo (focus 1.5 m, f/1.7).
5.0-10.5 s focus pull from NB3 depth: 1.5 m -> 40 m -> 4 m at f/1.7 (thin-lens layered blur, refocus.py).

Inputs (not in this public repo): /home/bchao/bulk/wd/nb3_optics/coc/f11_z4_s0{.png,.depth.png,.normals.png}.
Output: /home/bchao/bulk/wd/nb3_optics/anim/teaser_v1.mp4 and a QA sheet next to it.

  source ~/wavelet-diffusion/configs/rhoda/env.sh && $PY precompute_teaser.py [--fast]
"""
import argparse, os, subprocess, sys
from multiprocessing import get_context

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, "/home/bchao/wavelet-diffusion/experiments/nb3_optics")
from nb3_vision import decode_depth  # noqa: E402
from refocus import refocus  # noqa: E402

SRC = "/home/bchao/bulk/wd/nb3_optics/coc/f11_z4_s0"
OUT = "/home/bchao/bulk/wd/nb3_optics/anim"
FFMPEG = "/home/bchao/miniforge3/envs/anim/bin/ffmpeg"
FONT = os.path.expanduser("~/.claude/skills/project-animations/kit/fonts/cmunrm.ttf")
W, H, FPS, T = 1440, 1080, 60, 10.5
F_MM, SENSOR_W, N = 80.0, 43.8, 1.7          # the camera the prompt asked for (GFX100 II + 80 mm), at f/1.7


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def lerp_t(t, t0, t1, a, b):
    return a + (b - a) * ease((t - t0) / (t1 - t0))


def focus_at(t):
    """Focus distance (m) for t in the pull; log-space easing so near and far get equal screen time."""
    l15, l40, l4 = np.log(1.5), np.log(40.0), np.log(4.0)
    if t < 7.9:
        return float(np.exp(lerp_t(t, 5.4, 7.6, l15, l40)))
    return float(np.exp(lerp_t(t, 7.9, 9.6, l40, l4)))


def dividers(t):
    """x positions (px) of the three dividers; right of divider k shows layer k+1."""
    a = lerp_t(t, 0.0, 2.2, 0.62 * W, 0.0)
    b = W if t < 1.8 else lerp_t(t, 1.8, 3.6, W, 0.0)
    c = W if t < 3.4 else lerp_t(t, 3.4, 5.0, W, 0.0)
    return [a, b, c]


def load():
    img = cv2.resize(np.asarray(Image.open(SRC + ".png").convert("RGB")), (W, H), interpolation=cv2.INTER_AREA)
    nrm = cv2.resize(np.asarray(Image.open(SRC + ".normals.png").convert("RGB")), (W, H), interpolation=cv2.INTER_AREA)
    z, _, _ = decode_depth(np.asarray(Image.open(SRC + ".depth.png").convert("RGB")))
    bad = ~np.isfinite(z)
    if bad.any():                                   # off-path pixels take the nearest valid depth
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    z = cv2.resize(z.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    inv = 1.0 / z                                   # depth shown as inverse depth, near = bright
    lo, hi = np.percentile(inv, [1, 99.5])
    import matplotlib
    dep = (matplotlib.colormaps["magma"](np.clip((inv - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    return img, nrm, dep, z


_G = {}


def _init(lin, z):
    cv2.setNumThreads(1)
    _G["lin"], _G["z"] = lin, z


def render_focus(zf):
    out = np.clip(refocus(_G["lin"], _G["z"], F_MM, N, zf, SENSOR_W), 0, None) ** (1 / 2.2)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def label(draw, font, x, y, text):
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    pad = 12
    draw.rounded_rectangle([x, y, x + r - l + 2 * pad, y + b - t + 2 * pad], radius=10, fill=(0, 0, 0, 165))
    draw.text((x + pad - l, y + pad - t), text, font=font, fill=(255, 255, 255, 255))
    return r - l + 2 * pad


def fmt_focus(zf):
    return f"focus {zf:.1f} m" if zf < 10 else f"focus {zf:.0f} m"


def compose(t, img, nrm, dep, ref_at, font):
    layers = [img, nrm, dep, ref_at(t)]
    names = ["image", "normals", "depth", None]
    xs = dividers(t)
    frame = layers[0].copy()
    for k, x in enumerate(xs):
        xi = int(round(x))
        if xi < W:
            frame[:, xi:] = layers[k + 1][:, xi:]
    pil = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for k in range(4):                              # layer k shows on [xs[k-1], min(xs[k:])): label its top-left corner
        x0 = 0.0 if k == 0 else xs[k - 1]
        x1 = min([float(W)] + xs[k:])
        name = names[k] if names[k] else f"{fmt_focus(ref_zf(t))} · f/{N:g}"
        if x1 - x0 > 300:
            label(d, font, int(x0) + 20, 20, name)
    for x in xs:                                    # divider lines
        if 0 < x < W:
            d.rectangle([int(x) - 2, 0, int(x) + 1, H], fill=(255, 255, 255, 235))
    return np.asarray(Image.alpha_composite(pil, ov).convert("RGB"))


def ref_zf(t):
    return 1.5 if t < 5.4 else focus_at(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="every 6th frame at 10 fps, for a quick check")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    img, nrm, dep, z = load()
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    fps = 10 if a.fast else FPS
    ts = np.arange(int(round(T * fps))) / fps
    zfs = sorted({round(ref_zf(t), 4) for t in ts})
    print(f"{len(ts)} frames, {len(zfs)} focus renders", flush=True)
    # spawn, not fork: a fork after OpenCV starts its thread pool deadlocks the workers
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(lin, z)) as pool:
        ref = dict(zip(zfs, pool.map(render_focus, zfs)))
    font = ImageFont.truetype(FONT, 40)
    ref_at = lambda t: ref[round(ref_zf(t), 4)]
    path = os.path.join(OUT, "teaser_v1_fast.mp4" if a.fast else "teaser_v1.mp4")
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "slow",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    sheet = []
    for i, t in enumerate(ts):
        fr = compose(t, img, nrm, dep, ref_at, font)
        ff.stdin.write(fr.tobytes())
        if i % max(1, len(ts) // 12) == 0:
            sheet.append(cv2.resize(fr, (480, 360), interpolation=cv2.INTER_AREA))
    ff.stdin.close(); ff.wait()
    rows = [np.concatenate(sheet[r:r + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[r:r + 4])), 1)
            for r in range(0, len(sheet), 4)]
    Image.fromarray(np.concatenate(rows, 0)).save(path[:-4] + "_sheet.jpg", quality=85)
    print("wrote", path)


if __name__ == "__main__":
    main()
