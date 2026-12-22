"""Render one style to mp4.

  python render.py styles/te_s01_slash_quad.py l        # 768x512, 30 fps preview
  python render.py styles/te_s01_slash_quad.py h        # 1536x1024, 60 fps final (exactly 480 frames)
  python render.py styles/te_s01_slash_quad.py still 2.5 out.png   # one frame at t = 2.5 s, full res
"""
import importlib.util
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import te_common as tc  # noqa: E402


def load_style(path, scale):
    spec = importlib.util.spec_from_file_location("style_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.STYLE(scale), mod


def main():
    path, mode = sys.argv[1], sys.argv[2]
    base = os.path.basename(path)[:-3]                      # te_sNN_name
    nn, name = base.split("_")[1], "_".join(base.split("_")[2:])
    if mode == "still":
        t = float(sys.argv[3])
        out = sys.argv[4]
        st, _ = load_style(path, 1.0)
        r = tc.R(1.0)
        st.frame(r, t)
        Image.fromarray(r.out()).save(out)
        return
    scale, fps, tag = (0.5, 30, "512p30") if mode == "l" else (1.0, 60, "1024p60")
    st, _ = load_style(path, scale)
    r = tc.R(scale)
    n = int(round(tc.DUR * fps))
    os.makedirs(f"{ROOT}/media/final", exist_ok=True)
    out = f"{ROOT}/media/final/TokenEfficient_{nn}_{name}_{tag}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{r.W}x{r.H}",
           "-r", str(fps), "-i", "-", "-frames:v", str(n), "-c:v", "libx264", "-preset", "slow",
           "-crf", "14" if mode == "h" else "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for k in range(n):
        st.frame(r, k / fps)
        p.stdin.write(r.out().tobytes())
    p.stdin.close()
    p.wait()
    print(f"{out}  {n} frames  {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
