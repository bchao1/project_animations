"""Build data/ for the token-efficient teaser from the slide assets and the SPEED / Spectral Tracing step captures.

Run with the anim env python:  python scratch/prep_assets.py
Writes (not in git):
  data/clips/fov/%04d.jpg + track.json   Foveated: cheetah video (ours), 1280x736, 15 fps, fovea circle centre per frame
  data/clips/lot/%04d.jpg                LoT: generated night-street video (ours), 1280x720, 15 fps
  data/clips/lot_grid/%04d.png           LoT: token-layout lines of the same video (from its layout-cue video)
  data/spd/<key>/x0_XX.jpg + meta.json   SPEED: FLUX.1-dev 1024 px, x0-hat at each of 50 steps, stage size per step
  data/st/<idx>/x0_XX.jpg + meta.json    Spectral Tracing: FLUX.2 klein 2048 px, x0-hat per step, latent side per step
"""
import glob
import json
import os
import shutil
import subprocess

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SLIDES = os.path.expanduser("~/slides/assets")
SPD_RACE = os.path.expanduser("~/bulk/spd_race/out")
ST_CAP = os.path.expanduser("~/project_animations/spectral_frontier_sampling/data/capture_v3")

SOURCES = {
    "fov": f"{SLIDES}/fov/s35_video_cheetah_ours.mp4",
    "lot": f"{SLIDES}/lot/web/base110_ours.mp4",
    "lot_cue": f"{SLIDES}/lot/web/base110_layout_cue.mp4",
}
SPD_KEYS = ["lighthouse", "canyon", "buddha"]          # FLUX.1-dev, SPEED-3, same seed and schedule
ST_KEYS = ["12", "35", "50"]                            # torii (grows early), astronaut dunes (stays small), mountain lake


def extract(video, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    if len(glob.glob(f"{out_dir}/*.jpg")) > 10:
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-q:v", "2", f"{out_dir}/%04d.jpg"], check=True)


def track_fovea(frame_dir):
    """Fit the white fovea circle in every frame (least squares on near-white ring pixels)."""
    centres = []
    for f in sorted(glob.glob(f"{frame_dir}/*.jpg")):
        a = np.asarray(Image.open(f).convert("RGB")).astype(np.int16)
        m = (a.min(2) > 238) & (np.abs(a[..., 0] - a[..., 2]) < 12)
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            centres.append(centres[-1] if centres else [a.shape[1] / 2, a.shape[0] / 2, 150])
            continue
        A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
        b = xs ** 2 + ys ** 2
        (cx, cy, c), *_ = np.linalg.lstsq(A.astype(float), b.astype(float), rcond=None)
        r = float(np.sqrt(max(c + cx ** 2 + cy ** 2, 1)))
        centres.append([float(cx), float(cy), r])
    c = np.array(centres)
    k = np.ones(5) / 5                                      # light smoothing, edge-padded
    for j in range(3):
        c[:, j] = np.convolve(np.pad(c[:, j], 2, mode="edge"), k, mode="valid")
    return c.tolist()


def lot_grid(cue_dir, out_dir):
    """Token-layout lines = the near-black 2 px borders in the layout-cue video."""
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(glob.glob(f"{cue_dir}/*.jpg")):
        a = np.asarray(Image.open(f).convert("L")).astype(np.float32)
        line = np.clip((70 - a) / 40, 0, 1)
        Image.fromarray((line * 255).astype(np.uint8)).save(f"{out_dir}/{os.path.basename(f)[:-4]}.png")


def main():
    extract(SOURCES["fov"], f"{DATA}/clips/fov")
    json.dump(track_fovea(f"{DATA}/clips/fov"), open(f"{DATA}/clips/fov/track.json", "w"))
    extract(SOURCES["lot"], f"{DATA}/clips/lot")
    tmp = f"{DATA}/clips/_lot_cue"
    extract(SOURCES["lot_cue"], tmp)
    lot_grid(tmp, f"{DATA}/clips/lot_grid")
    shutil.rmtree(tmp)

    res = json.load(open(f"{SPD_RACE}/results.json"))
    for k in SPD_KEYS:
        out = f"{DATA}/spd/{k}"
        os.makedirs(out, exist_ok=True)
        src = f"{SPD_RACE}/{k}_speed_haar"
        for i in range(1, 51):
            im = Image.open(f"{src}/x0_{i:02d}.jpg").convert("RGB")
            if im.width > 768:
                im = im.resize((768, 768), Image.LANCZOS)
            im.save(f"{out}/x0_{i:02d}.jpg", quality=93)
        Image.open(f"{src}/final.jpg").convert("RGB").resize((768, 768), Image.LANCZOS).save(f"{out}/final.jpg", quality=93)
        json.dump({"res_px": res["arms"][k]["speed_haar"]["res_px"], "full_px": 1024, "model": "FLUX.1-dev",
                   "prompt": res["prompts"][k]}, open(f"{out}/meta.json", "w"), indent=1)

    for k in ST_KEYS:
        out = f"{DATA}/st/{k}"
        os.makedirs(out, exist_ok=True)
        files = sorted(glob.glob(f"{ST_CAP}/{k}/x0_*_n*.png"))
        ns = []
        for i, f in enumerate(files):
            n = int(f.split("_n")[1].split(".")[0])
            ns.append(n)
            im = Image.open(f).convert("RGB")
            side = max(96, int(768 * n / 256))
            im.resize((side, side), Image.LANCZOS).save(f"{out}/x0_{i:02d}.jpg", quality=93)
        Image.open(f"{ST_CAP}/{k}/final.png").convert("RGB").resize((768, 768), Image.LANCZOS).save(
            f"{out}/final.jpg", quality=93)
        rule = json.load(open(f"{ST_CAP}/{k}/rule.json"))
        json.dump({"n": ns, "full_n": 256, "name": rule["name"], "model": "FLUX.2 klein, 2048 px"},
                  open(f"{out}/meta.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
