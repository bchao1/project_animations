"""Frame-difference curve of a rendered mp4 (full frame at quarter size) + loop seam (last frame -> first frame).
Usage: python scratch/qa_video_diff.py clip.mp4 out.png"""
import subprocess, sys
import numpy as np
v, out = sys.argv[1:3]
w, h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                                         "-of", "csv=p=0", v]).decode().split(","))
W, H = w // 2, h // 2
raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", v, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(np.int16)
d = np.abs(np.diff(F, axis=0)).mean((1, 2, 3))
seam = np.abs(F[0] - F[-1]).mean()
sp = [i + 1 for i in range(1, len(d) - 1) if d[i] > 0.5 and d[i] > 3 * max(d[i - 1], d[i + 1], 0.02)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(12, 3)); t = np.arange(1, len(F)) / 60
plt.plot(t, d); plt.axhline(seam, color="r", ls="--", lw=0.8); plt.xlabel("s"); plt.ylabel("mean |diff|")
plt.title(f"{v.split('/')[-1]}: {len(F)} frames, seam (last->first) {seam:.3f} (red), median step {np.median(d):.3f}")
plt.tight_layout(); plt.savefig(out, dpi=90)
print(v, len(F), "frames; max", round(float(d.max()), 2), "at frame", int(d.argmax()) + 1, "; seam", round(float(seam), 3),
      "; neighbour steps", round(float(d[0]), 3), round(float(d[-1]), 3), "; spikes", sp[:10])
