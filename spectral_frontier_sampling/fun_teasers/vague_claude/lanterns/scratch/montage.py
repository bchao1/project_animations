"""python montage.py DIR OUT [cols]: tile the stills in DIR (sorted) into one labelled sheet."""
import os, sys
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fs = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.endswith(".tmp.png"))
ims = [Image.open(os.path.join(d, f)).convert("RGB") for f in fs]
w, h = ims[0].size
rows = (len(ims) + cols - 1) // cols
sh = Image.new("RGB", (cols * w, rows * h))
for k, (f, im) in enumerate(zip(fs, ims)):
    sh.paste(im.resize((w, h)), ((k % cols) * w, (k // cols) * h))
    ImageDraw.Draw(sh).text(((k % cols) * w + 6, (k // cols) * h + 4), f.split("_")[-1][:-4], fill=(255, 255, 255))
sh.save(out, quality=90)
