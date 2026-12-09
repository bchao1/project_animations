"""Print textures for the darkroom teaser (env anim). Writes data/tex/*.png.

Each print is photo paper with a white border around the real x0-hat of prompt 12 (Kyoto torii) at one step.
g_<j>_<k>.png: print j at step k in grey (luminance; it reads under the red safelight). c_<j>.png: print j at its last
step in colour (for the warm light at the end; the last print shows the final image).
Image pixels = native x0-hat size (8 x latent side), capped at 1024. Usage: python make_textures.py
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from common import x0, final  # noqa: E402
import timeline as TL  # noqa: E402

IDX = 12
OUT = os.path.join(HERE, "data", "tex")
INSET = 0.88                     # image side / paper side
PAPER = np.array([236, 232, 222], float)


def on_paper(img):
    n = img.shape[0]
    side = int(round(n / INSET))
    out = np.ones((side, side, 3)) * PAPER
    o = (side - n) // 2
    out[o:o + n, o:o + n] = img
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def grey(img):
    a = img.astype(float) / 255
    L = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    L = np.clip((L - 0.02) / 0.9, 0, 1) ** 0.85                  # a little more contrast, like a fresh print
    tone = np.array([1.0, 0.985, 0.95])                          # warm fibre-paper tone
    return (L[..., None] * tone * 255)


def main():
    os.makedirs(OUT, exist_ok=True)
    for j in range(11):
        px = min(1024, 8 * TL.SIZES[j])
        for k in range(TL.K[j], TL.LAST[j] + 1):
            on_paper(grey(x0(IDX, k, px))).save(os.path.join(OUT, f"g_{j:02d}_{k:02d}.png"))
        last = final(IDX, px) if j == 10 else x0(IDX, TL.LAST[j], px)
        on_paper(last.astype(float)).save(os.path.join(OUT, f"c_{j:02d}.png"))
        on_paper(grey(last)).save(os.path.join(OUT, f"gl_{j:02d}.png"))
        print("print", j, px, flush=True)


if __name__ == "__main__":
    main()
