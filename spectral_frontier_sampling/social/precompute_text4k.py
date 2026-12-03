"""Cache for E9_Text4K (2026-11-19): 4K cinematic text prompts where full res misspells the asked string and ours is
right (OCR, experiments/klein_4k_cont/ocr_text.py; picks on the "Cinematic Text 4K Picks" page). Both arms as native 4096 px
JPEGs and one zoom window per arm: a square around that arm's OCR text box (the sign sits in a
different place in each image, so the zoom is in sync, not at one shared spot).

    /home/bchao/miniforge3/envs/anim/bin/python precompute_text4k.py
Writes data/text4k/<idx>_{fullres,ours}_4k.jpg (native 4096 px) and data/text4k/meta.json (windows in 4096 px
coordinates). v2 (2026-11-19): the windows follow the supp figure's rule (each arm its own square around its own text).
"""
import json
import os

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SRC = "/home/bchao/bulk/wd/klein_4k_cont/cinematic_text_v2/aesthetic_train_v2/4k"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "text4k")
PICKS = [0, 8, 18, 19, 29]       # Moonlite Dener, FRIDAY FIGHT, C A CAMP, REORDS, ARRIITINGY (full res reads)
ARMS = {"fullres": "fullres", "ours": "cont_mode_floor"}
os.makedirs(OUT, exist_ok=True)
ocr = json.load(open(f"{SRC}/ocr.json"))
times = {a: {} for a in ARMS}
meta = []
for i in PICKS:
    o = ocr[str(i)]
    win = {}
    for k, a in ARMS.items():
        # the supp figure's crop (fig_supp_4k_extrap.py rhoda_windows, Fig. S9): a square per arm that holds that arm's
        # whole OCR box plus 6 % per side, at least 512 px, centred on the box and kept inside the image
        b = o[a]["box"]
        side = min(4096, max(512, int(max(b[2] - b[0], b[3] - b[1]) * 1.12)))
        win[k] = [min(max((b[0] + b[2]) // 2 - side // 2, 0), 4096 - side), min(max((b[1] + b[3]) // 2 - side // 2, 0), 4096 - side), side]
        dst = f"{OUT}/{i}_{k}_4k.jpg"                     # native pixels, so the tight crops stay sharp
        if not os.path.exists(dst):
            Image.open(f"{SRC}/{a}/{i}.png").convert("RGB").save(dst, quality=93)
    t = {k: json.load(open(f"{SRC}/{a}/{i}.json"))["total_s"] for k, a in ARMS.items()}
    meta.append({"idx": i, "target": o["target"], "read": {k: o[a]["read"] for k, a in ARMS.items()}, "win": win, "total_s": t})
    print(i, o["target"], {k: w[2] for k, w in win.items()}, {k: round(v, 1) for k, v in t.items()})
json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
