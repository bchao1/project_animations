import sys, glob
from PIL import Image, ImageDraw
d, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 3
fs = sorted(glob.glob(d + "/still_*.png"))
ims = [Image.open(f).convert("RGB") for f in fs]
w, h = ims[0].size
W = Image.new("RGB", (w * cols, h * ((len(ims) + cols - 1) // cols)))
for i, (f, im) in enumerate(zip(fs, ims)):
    W.paste(im, ((i % cols) * w, (i // cols) * h))
    ImageDraw.Draw(W).text(((i % cols) * w + 5, (i // cols) * h + 5), f.split("_")[-1][:-4], fill=(255, 255, 255))
W.save(out)
