"""Raster frame strip of a v2 scene: python scratch/qa_v2_frames.py <Scene> <out.png> t0 t1 ... (seconds).
Frames are the raw token raster at 1080p (no labels), each scaled to 400 px, timestamp in the corner."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manim import config, Group
S = sys.argv[1]
config.pixel_height = 1080
config.pixel_width = 1920 if S.startswith("T") else 960
import animation_defense_intro_v2 as A
cls = getattr(A, S)
sc = cls.__new__(cls); sc.root = Group(); sc.build()
ts = [float(x) for x in sys.argv[3:]]
W = int(os.environ.get("TILE", 400)); cols = int(os.environ.get("COLS", 6))
rows = (len(ts) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (W + 4), rows * (W + 4)), (60, 60, 60))
for k, t in enumerate(ts):
    sc.frame(t)
    im = Image.fromarray(sc.im.pixel_array[..., :3]).resize((W, W), Image.LANCZOS if W < sc.P else Image.NEAREST)
    x, y = (k % cols) * (W + 4) + 2, (k // cols) * (W + 4) + 2
    sheet.paste(im, (x, y)); ImageDraw.Draw(sheet).text((x + 4, y + 2), f"{t:.2f}s", fill=(255, 255, 0))
sheet.save(sys.argv[2]); print(sys.argv[2])
