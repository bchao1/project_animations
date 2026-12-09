"""tile stills of a folder into one labelled jpg: python tile.py DIR OUT [cols]"""
import os, sys
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fs = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.endswith(".tmp.png"))
ims = [Image.open(os.path.join(d, f)).convert("RGB") for f in fs]
w, h = ims[0].size
rows = (len(ims) + cols - 1) // cols
S = Image.new("RGB", (cols * w, rows * h))
for i, (f, im) in enumerate(zip(fs, ims)):
    S.paste(im.resize((w, h)), ((i % cols) * w, (i // cols) * h))
    ImageDraw.Draw(S).text(((i % cols) * w + 6, (i // cols) * h + 4), f.split("_")[-1][:-4], fill=(255, 0, 0))
S.save(out, quality=90)
