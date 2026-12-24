"""v1 vs v2 frame sheet from the two mp4s: python scratch/qa_v1v2.py v1.mp4 v2.mp4 out.png crop(w:h:x:y) t0 t1 ...
Row pairs: v1 on top, v2 below, timestamp in the corner. Frames grabbed by exact frame index (60 fps)."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
v1, v2, out, crop = sys.argv[1:5]
ts = [float(x) for x in sys.argv[5:]]
cw, ch, cx, cy = map(int, crop.split(":"))
H = 260; W = int(cw * H / ch)
def grab(v, t):
    n = int(round(t * 60))
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", v, "-vf", f"select=eq(n\\,{n}),crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}",
                                   "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(H, W, 3))
cols = min(len(ts), 8); groups = (len(ts) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (W + 4), groups * (2 * H + 14)), (60, 60, 60))
d = ImageDraw.Draw(sheet)
for k, t in enumerate(ts):
    x = (k % cols) * (W + 4) + 2; y = (k // cols) * (2 * H + 14) + 2
    sheet.paste(grab(v1, t), (x, y)); sheet.paste(grab(v2, t), (x, y + H + 4))
    d.text((x + 4, y + 2), f"v1 {t:.2f}s", fill=(255, 255, 0)); d.text((x + 4, y + H + 6), f"v2 {t:.2f}s", fill=(0, 255, 255))
sheet.save(out); print(out)
