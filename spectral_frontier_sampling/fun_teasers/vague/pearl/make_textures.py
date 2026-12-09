"""Reflection textures for the pearl (env anim): python make_textures.py
Writes data/tex/r_00.png .. r_49.png (real x0-hat of the koi pond, cinematic 58, at each step) and r_final.png
(the final image), all 512 x 512. The scene maps them onto the pearl as a convex-mirror reflection.
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import x0, final  # noqa: E402

IDX, PX = 58, 512
OUT = os.path.join(HERE, "data", "tex")


def main():
    os.makedirs(OUT, exist_ok=True)
    for k in range(50):
        Image.fromarray(x0(IDX, k, PX)).save(os.path.join(OUT, f"r_{k:02d}.png"))
    Image.fromarray(final(IDX, PX)).save(os.path.join(OUT, "r_final.png"))
    print("wrote", len(os.listdir(OUT)), "textures to", OUT)


if __name__ == "__main__":
    main()
