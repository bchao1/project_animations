"""QA without manim rendering: compute every raster frame of a v2 scene at 1080p60, report the frame-difference
curve (mean abs diff per frame, 0..255), its spikes, and the seam (frame T vs frame 0).
Usage: python scratch/qa_v2_curve.py <Scene> <out dir>"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manim import config
S = sys.argv[1]
config.pixel_height = 1080
config.pixel_width = 1920 if S.startswith("T") else 960
config.frame_rate = 60
import animation_defense_intro_v2 as A
from manim import Group
cls = getattr(A, S)
sc = cls.__new__(cls)
sc.root = Group()
sc.build()
grab = (lambda t: sc.grid(t)[0]) if hasattr(sc, "grid") else None
frames = []
def ras(t):
    sc.frame(t)
    return sc.im.pixel_array[..., :3].astype(np.float32)
n = int(round(cls.T * 60))
prev = ras(0.0); f0 = prev
d = []
for k in range(1, n + 1):
    cur = ras(k / 60)
    d.append(np.abs(cur - prev).mean())
    prev = cur
d = np.array(d)
seam = np.abs(prev - f0).max()
os.makedirs(sys.argv[2], exist_ok=True)
np.save(os.path.join(sys.argv[2], f"{S}_diff.npy"), d)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(12, 3)); plt.plot(np.arange(1, n + 1) / 60, d); plt.xlabel("s"); plt.ylabel("mean |diff|")
plt.title(f"{S} v2 frame difference (seam max |T - 0| = {seam:.1f})"); plt.tight_layout()
plt.savefig(os.path.join(sys.argv[2], f"{S}_diff.png"), dpi=90)
med = np.median(d[d > 0.01]) if (d > 0.01).any() else 0
# spike: a frame whose diff is > 3x both neighbours and > 1.0
sp = [(round((i + 1) / 60, 3), round(float(d[i]), 2)) for i in range(1, n - 1)
      if d[i] > 1.0 and d[i] > 3 * max(d[i - 1], d[i + 1], 0.05)]
print(S, "frames", n, "max diff", round(float(d.max()), 2), "at", round((d.argmax() + 1) / 60, 3), "s; seam", seam, "; spikes", sp[:10])
