"""Copy the three source images and the girl-and-corgi LoT layout into data/ (images are not in git).

Sources (all already used in the other project clips and the talk deck):
  corgi.png        SPEED running example     spectral_progressive_diffusion/data/corgi_clean.png
  camel.jpg        Foveated Diffusion image  ~/slides/assets/fov/dist_base_full_6061.jpg (full-resolution output)
  girl_corgi.jpg   LoT painted demo result   ~/slides/assets/lot/agent/corgi_result.jpg
  girl_corgi_map.png  its painted detail map, snapped to the 4 paint colours (UI tab on the left edge removed)
  corgi_layout.json   its real 64 x 64 LoT layout (1,546 tokens), from ~/slides/data/corgi.js

Run once: python prep_assets.py
"""
import json
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLIDES = os.environ.get("SLIDES", os.path.expanduser("~/slides"))
D = os.path.join(HERE, "data")

PALETTE = np.array([[0, 0, 0], [255, 255, 255], [255, 138, 0], [255, 212, 0]], float)


def main():
    os.makedirs(D, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "spectral_progressive_diffusion/data/corgi_clean.png"), os.path.join(D, "corgi.png"))
    shutil.copy(os.path.join(SLIDES, "assets/fov/dist_base_full_6061.jpg"), os.path.join(D, "camel.jpg"))
    shutil.copy(os.path.join(SLIDES, "assets/lot/agent/corgi_result.jpg"), os.path.join(D, "girl_corgi.jpg"))

    a = np.asarray(Image.open(os.path.join(SLIDES, "assets/lot/agent/corgi_paint_map.png")).convert("RGB"), float)
    k = np.argmin(((a[:, :, None, :] - PALETTE[None, None]) ** 2).sum(-1), axis=-1)
    k[:500, :30][k[:500, :30] != 0] = 0          # grey UI tab at the left edge (sky region): detail 0
    Image.fromarray(PALETTE[k].astype(np.uint8)).save(os.path.join(D, "girl_corgi_map.png"))

    s = open(os.path.join(SLIDES, "data/corgi.js")).read()
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    json.dump({"n": d["n"], "layout": d["layout"]}, open(os.path.join(D, "corgi_layout.json"), "w"))
    print("wrote", sorted(os.listdir(D)))


if __name__ == "__main__":
    main()
