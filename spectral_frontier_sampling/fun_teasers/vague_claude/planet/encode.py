"""Frames + sound -> final mp4 (env anim). Soft vignette; cosine fade to black over the last 1.0 s (picture and sound).
Usage: python encode.py [FRAMES_DIR] [OUT_MP4]
"""
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402
import audio  # noqa: E402

FR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "media", "frames")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "media", "final", "ST_planet_c1_1080p60.mp4")


def load(f):
    im = np.asarray(Image.open(os.path.join(FR, f"f_{f:04d}.png")).convert("RGB"), np.float32)
    t = f / TL.FPS
    x = min(1.0, max(0.0, (t - TL.T_FADE0) / (TL.T_FADE1 - TL.T_FADE0)))
    k = 0.5 + 0.5 * np.cos(np.pi * x)
    return np.clip(im * k + 0.5, 0, 255).astype(np.uint8).tobytes()


def main():
    missing = [f for f in range(TL.NFRAMES) if not os.path.exists(os.path.join(FR, f"f_{f:04d}.png"))]
    if missing:
        sys.exit(f"missing {len(missing)} / {TL.NFRAMES} frames, first {missing[:5]}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wav = os.path.join(HERE, "media", "audio.wav")
    audio.build(wav)
    w, h = Image.open(os.path.join(FR, "f_0000.png")).size
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(TL.FPS),
           "-i", "-", "-i", wav, "-vf", "vignette=angle=PI/5:mode=forward,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-maxrate", "14M", "-bufsize", "28M", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(12) as pool:
        for buf in pool.imap(load, range(TL.NFRAMES), chunksize=4):
            p.stdin.write(buf)
    p.stdin.close()
    p.wait()
    subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size,bit_rate", "-of",
                    "default=nw=1", OUT])


if __name__ == "__main__":
    main()
