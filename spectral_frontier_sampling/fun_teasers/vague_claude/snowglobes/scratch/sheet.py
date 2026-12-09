import sys, glob
from PIL import Image
fs = sorted(glob.glob(sys.argv[1] + "/still_*.png"))
ims = [Image.open(f) for f in fs]
w, h = ims[0].size
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rows = (len(ims) + cols - 1) // cols
S = Image.new("RGB", (w * cols, h * rows))
for i, im in enumerate(ims):
    S.paste(im.convert("RGB"), ((i % cols) * w, (i // cols) * h))
S.save(sys.argv[2], quality=90)
