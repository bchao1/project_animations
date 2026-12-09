"""Cosine fade to black over T_FADE0..T_FADE1: writes DST with symlinks to SRC frames, faded copies at the end.
Usage: python fade_frames.py SRC DST (env anim)"""
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline as TL  # noqa: E402

src, dst = map(os.path.abspath, sys.argv[1:3])
os.makedirs(dst, exist_ok=True)
for f in range(TL.NFRAMES):
    a, b = os.path.join(src, f"f_{f:04d}.png"), os.path.join(dst, f"f_{f:04d}.png")
    if os.path.lexists(b):
        os.remove(b)
    t = f / TL.FPS
    x = min(1.0, max(0.0, (t - TL.T_FADE0) / (TL.T_FADE1 - TL.T_FADE0)))
    if x <= 0:
        os.symlink(a, b)
        continue
    k = 0.5 + 0.5 * math.cos(math.pi * x)
    im = np.asarray(Image.open(a).convert("RGB"), float) / 255
    lin = im ** 2.2 * k                                  # fade in linear light
    Image.fromarray((np.clip(lin ** (1 / 2.2), 0, 1) * 255 + 0.5).astype(np.uint8)).save(b)
